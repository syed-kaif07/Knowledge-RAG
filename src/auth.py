# src/auth.py
# Local Admin Authentication, Signed HttpOnly Session Cookies, and Brute-Force Rate Limiting

import argparse
import base64
import getpass
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from fastapi import HTTPException, Request, Response
from src.config import (
    ADMIN_CREDENTIALS_FILE,
    ADMIN_USERNAME,
    ADMIN_PASSWORD,
    ADMIN_PASSWORD_HASH,
    ADMIN_SECRET,
)

SESSION_COOKIE_NAME = "rag_admin_session"
SESSION_TTL_SECONDS = 8 * 60 * 60  # 8 hours

MAX_FAILED_ATTEMPTS = 5
LOCKOUT_WINDOW_SECONDS = 300  # 5 minutes

# Ephemeral runtime fallback key if no secret is configured in local credentials or env
_RUNTIME_SECRET = secrets.token_urlsafe(32)

_rate_lock = threading.Lock()
_failed_attempts: dict[str, list[float]] = {}


def _load_admin_config() -> tuple[str, str, str, str]:
    """
    Loads admin credentials from local ADMIN_CREDENTIALS_FILE first,
    falling back to environment variables only if no local file is present.
    Returns (username, plain_password, password_hash, signing_secret).
    """
    if ADMIN_CREDENTIALS_FILE and os.path.exists(ADMIN_CREDENTIALS_FILE):
        try:
            with open(ADMIN_CREDENTIALS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                username = str(data.get("username") or "").strip()
                plain_pw = str(data.get("password") or "")
                pw_hash = str(data.get("password_hash") or "").strip()
                secret = str(data.get("secret") or "").strip()
                if username and (plain_pw or pw_hash):
                    return username, plain_pw, pw_hash, secret
        except Exception:
            pass

    return ADMIN_USERNAME, ADMIN_PASSWORD, ADMIN_PASSWORD_HASH, ADMIN_SECRET


def _get_signing_key() -> bytes:
    _, _, _, secret = _load_admin_config()
    key = (secret or _RUNTIME_SECRET).encode("utf-8")
    return hashlib.sha256(key).digest()


def hash_password(password: str, iterations: int = 200_000) -> str:
    """Generates a PBKDF2-SHA256 string suitable for local credential storage."""
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), iterations)
    return f"pbkdf2_sha256${iterations}${salt}${dk.hex()}"


def _verify_pbkdf2(password: str, encoded: str) -> bool:
    try:
        scheme, iter_str, salt, expected_hex = encoded.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), iterations)
        return hmac.compare_digest(dk.hex(), expected_hex)
    except Exception:
        return False


def save_local_admin_credentials(
    username: str,
    password: str,
    filepath: str = ADMIN_CREDENTIALS_FILE,
) -> str:
    """Hashes the password with PBKDF2-SHA256 and saves local admin credentials to JSON."""
    clean_user = (username or "").strip()
    if not clean_user:
        raise ValueError("Username cannot be empty.")
    if not password or len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")

    payload = {
        "username": clean_user,
        "password_hash": hash_password(password),
        "secret": secrets.token_urlsafe(32),
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return filepath


def is_admin_configured() -> bool:
    """Returns True only if non-empty admin credentials are configured."""
    username, plain_pw, pw_hash, _ = _load_admin_config()
    return bool(username and (plain_pw or pw_hash))


def verify_admin_credentials(username: str, password: str) -> bool:
    """Constant-time credential verification against local credential store."""
    cfg_user, cfg_plain_pw, cfg_pw_hash, _ = _load_admin_config()
    if not (cfg_user and (cfg_plain_pw or cfg_pw_hash)):
        return False
    if not username or not password:
        return False

    user_ok = hmac.compare_digest(username.strip().encode("utf-8"), cfg_user.encode("utf-8"))
    if cfg_pw_hash:
        pass_ok = _verify_pbkdf2(password, cfg_pw_hash)
    else:
        pass_ok = hmac.compare_digest(password.encode("utf-8"), cfg_plain_pw.encode("utf-8"))
    return bool(user_ok and pass_ok)


def _client_ip(request: Request) -> str:
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def check_login_rate_limit(request: Request):
    """Blocks excessive failed admin login attempts from the same IP."""
    ip = _client_ip(request)
    now = time.time()
    cutoff = now - LOCKOUT_WINDOW_SECONDS
    with _rate_lock:
        recent = [ts for ts in _failed_attempts.get(ip, []) if ts > cutoff]
        _failed_attempts[ip] = recent
        if len(recent) >= MAX_FAILED_ATTEMPTS:
            raise HTTPException(
                status_code=429,
                detail="Too many failed login attempts. Please wait a few minutes before trying again.",
            )


def record_failed_login(request: Request):
    ip = _client_ip(request)
    now = time.time()
    cutoff = now - LOCKOUT_WINDOW_SECONDS
    with _rate_lock:
        recent = [ts for ts in _failed_attempts.get(ip, []) if ts > cutoff]
        recent.append(now)
        _failed_attempts[ip] = recent


def clear_failed_logins(request: Request):
    ip = _client_ip(request)
    with _rate_lock:
        _failed_attempts.pop(ip, None)


def _b64_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64_decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode((text + padding).encode("ascii"))


def create_session_token(username: str, ttl_seconds: int = SESSION_TTL_SECONDS) -> str:
    """Builds an HMAC-SHA256 signed session token containing subject and expiry."""
    now = int(time.time())
    payload = {
        "sub": username,
        "iat": now,
        "exp": now + ttl_seconds,
        "nonce": secrets.token_hex(8),
    }
    payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_b64 = _b64_encode(payload_bytes)
    sig = hmac.new(_get_signing_key(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64_encode(sig)}"


def verify_session_token(token: str | None) -> str | None:
    """Validates signature, expiry, and configured username; returns username or None."""
    cfg_user, cfg_plain_pw, cfg_pw_hash, _ = _load_admin_config()
    if not token or "." not in token or not (cfg_user and (cfg_plain_pw or cfg_pw_hash)):
        return None
    try:
        payload_b64, sig_b64 = token.split(".", 1)
        expected_sig = hmac.new(_get_signing_key(), payload_b64.encode("ascii"), hashlib.sha256).digest()
        provided_sig = _b64_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            return None

        payload = json.loads(_b64_decode(payload_b64).decode("utf-8"))
        exp = int(payload.get("exp", 0))
        sub = str(payload.get("sub", ""))
        if exp < int(time.time()):
            return None
        if not hmac.compare_digest(sub.encode("utf-8"), cfg_user.encode("utf-8")):
            return None
        return sub
    except Exception:
        return None


def is_admin_authenticated(request: Request) -> str | None:
    """Returns authenticated admin username from HttpOnly cookie, or None."""
    token = request.cookies.get(SESSION_COOKIE_NAME)
    return verify_session_token(token)


def require_admin_api(request: Request) -> str:
    """FastAPI dependency protecting JSON admin APIs."""
    username = is_admin_authenticated(request)
    if not username:
        raise HTTPException(status_code=401, detail="Admin authentication required.")
    return username


def set_session_cookie(response: Response, request: Request, token: str):
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=(request.url.scheme == "https"),
        path="/",
    )


def clear_session_cookie(response: Response):
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")


def main():
    parser = argparse.ArgumentParser(description="Configure local Knowledge RAG admin credentials.")
    parser.add_argument("--username", help="Admin username")
    parser.add_argument("--password", help="Admin password (omit to enter interactively)")
    args = parser.parse_args()

    username = (args.username or input("Admin username: ")).strip()
    password = args.password or getpass.getpass("Admin password (min 6 chars): ")
    out_path = save_local_admin_credentials(username, password)
    print(f"Saved hashed admin credentials locally to {out_path}")


if __name__ == "__main__":
    main()
