# server.py
# FastAPI Web Server for Knowledge RAG

import os
import time
import chromadb
from fastapi import Depends, FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, RedirectResponse
from pydantic import BaseModel
from typing import Optional, List

from src.ingestion import ingest_pipeline, load_vectorstore, load_bm25, get_new_files, get_indexed_files
from src.markdown_ingestion import (
    ingest_llamaparse_pipeline,
    load_llamaparse_vectorstore,
    load_llamaparse_bm25,
    get_new_llamaparse_files,
    get_indexed_llamaparse_files
)
from src.retrieval import retrieve
from src.generation import generate_answer, get_sources
from src.config import (
    CHROMA_DIR, COLLECTION_NAME, BM25_PKL,
    CHROMA_DIR_LLAMAPARSE, COLLECTION_NAME_LLAMAPARSE, BM25_PKL_LLAMAPARSE,
    DOCS_DIR, COHERE_RELEVANCE_THRESHOLD
)
from src.guardrails import (
    check_input_guardrail,
    check_output_guardrail,
    FALLBACK_SENTENCE,
)
from src.eval_ragas import evaluate_query_ragas
from src.error_handler import setup_logging, log_api_error
from src.reviewer import scan_telemetry, scan_corpus_health, generate_daily_briefing
from src.auth import (
    is_admin_configured,
    verify_admin_credentials,
    check_login_rate_limit,
    record_failed_login,
    clear_failed_logins,
    create_session_token,
    is_admin_authenticated,
    require_admin_api,
    set_session_cookie,
    clear_session_cookie,
)

logger = setup_logging()

app = FastAPI(title="Knowledge RAG API", version="2.5.0")


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Logs internal tracebacks to logs/app.log and prevents raw system errors from reaching the UI."""
    err = log_api_error(f"Unhandled ({request.url.path})", exc)
    return JSONResponse(status_code=500, content={"error": err})

# In-memory store cache to prevent reloading per request
_stores = {
    "llamaparse": {"vs": None, "bm25": None},
    "pypdf": {"vs": None, "bm25": None},
}
_ragas_session_history = []
_chat_history = []
_session_latencies = []


def _record_chat_history(query: str, response_data: dict):
    """Retains the 10 most recent conversation queries and records session latencies."""
    _chat_history.append({
        "query": query,
        "response": response_data,
        "timestamp": int(time.time() * 1000)
    })
    if len(_chat_history) > 10:
        _chat_history.pop(0)

    latency_ms = response_data.get("latency_ms")
    if isinstance(latency_ms, (int, float)):
        _session_latencies.append(latency_ms)


def get_store(mode: str):
    """Lazily loads vectorstore and BM25 index for the chosen mode."""
    if mode not in _stores:
        mode = "llamaparse"

    cache = _stores[mode]
    if cache["vs"] is None:
        if mode == "llamaparse":
            if os.path.exists(CHROMA_DIR_LLAMAPARSE) and os.path.exists(BM25_PKL_LLAMAPARSE):
                cache["vs"] = load_llamaparse_vectorstore()
                cache["bm25"] = load_llamaparse_bm25()
        else:
            if os.path.exists(CHROMA_DIR) and os.path.exists(BM25_PKL):
                cache["vs"] = load_vectorstore()
                cache["bm25"] = load_bm25()
    return cache["vs"], cache["bm25"]


class QueryRequest(BaseModel):
    question: str
    mode: Optional[str] = "llamaparse"
    enable_eval: Optional[bool] = False


class AdminLoginRequest(BaseModel):
    username: str
    password: str


def _finalize_chat_response(query_text: str, res: dict):
    _record_chat_history(query_text, res)
    return res


@app.post("/api/chat")
def chat_endpoint(req: QueryRequest, request: Request):
    raw_question = (req.question or "").strip()
    if not raw_question:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    start = time.time()
    mode = req.mode or "llamaparse"

    # 1. Tier 1: Input Pre-Retrieval Firewall
    is_safe, processed_query, block_reason = check_input_guardrail(raw_question)
    if not is_safe:
        latency_ms = round((time.time() - start) * 1000)
        res = {
            "answer": processed_query,
            "status": "refusal",
            "grounded": False,
            "reason": block_reason,
            "provider": "guardrail",
            "sources": [],
            "evaluation": None,
            "mode": mode,
            "latency_ms": latency_ms
        }
        _record_chat_history(raw_question, res)
        return res

    vs, bm25 = None, None
    try:
        vs, bm25 = get_store(mode)
    except Exception as e:
        log_api_error("Vectorstore initialization", e)

    if vs is None or bm25 is None:
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "is_timeout": False,
                    "is_overloaded": False,
                    "stage": "Index Loading",
                    "details": f"No active index found for mode '{mode}'. Please run indexing first."
                }
            }
        )

    docs = None
    answer = None
    error_info = None

    # 2. Retrieval & Reranking
    try:
        docs = retrieve(processed_query, vs, bm25)
    except Exception as e:
        error_info = log_api_error("Retrieval (Embedding / Search)", e, query=processed_query)

    if error_info:
        return JSONResponse(status_code=500, content={"error": error_info})

    # 3. Tier 2: Relevance Score Gate
    top_score = None
    if docs:
        top_score = docs[0].metadata.get("relevance_score")

    if docs and top_score is not None:
        if top_score < COHERE_RELEVANCE_THRESHOLD:
            logger.info(
                "Tier 2 Relevance Gate triggered: top_score=%.4f < threshold=%.4f. Query: %r",
                top_score, COHERE_RELEVANCE_THRESHOLD, processed_query[:80]
            )
            latency_ms = round((time.time() - start) * 1000)
            res = {
                "answer": FALLBACK_SENTENCE,
                "status": "not_found",
                "grounded": False,
                "reason": "relevance_gate",
                "provider": "guardrail",
                "sources": [],
                "evaluation": None,
                "mode": mode,
                "latency_ms": latency_ms
            }
            _record_chat_history(processed_query, res)
            return res
    elif docs and top_score is None:
        logger.warning(
            "Relevance score missing from top retrieved document! Allowing query through to Tier 3 without gating."
        )

    # 4. LLM Generation
    provider = "nvidia"
    if docs:
        try:
            answer, provider = generate_answer(processed_query, docs, return_provider=True)
        except Exception as e:
            error_info = log_api_error("Answer Generation", e, query=processed_query)

    if error_info:
        return JSONResponse(status_code=500, content={"error": error_info})

    # 5. Tier 3: Output Guardrail & Verification
    guardrail_result = check_output_guardrail(answer, docs or [])
    final_answer = guardrail_result["answer"]
    status = guardrail_result["status"]
    grounded = guardrail_result["grounded"]
    reason = guardrail_result["reason"]
    sources = guardrail_result["sources"]

    latency_ms = round((time.time() - start) * 1000)

    # 6. Shielded RAGAS Evaluation: allowed only when requested by an authenticated admin
    ragas_scores = None
    is_admin_user = bool(is_admin_authenticated(request))
    if req.enable_eval and is_admin_user and status == "ok" and grounded and docs:
        try:
            context_texts = [d.page_content for d in docs]
            ragas_scores = evaluate_query_ragas(processed_query, final_answer, context_texts)
            if ragas_scores:
                _ragas_session_history.append({
                    "query": processed_query,
                    "latency_ms": latency_ms,
                    "provider": provider,
                    **ragas_scores
                })
        except Exception as eval_err:
            log_api_error("RAGAS Evaluation", eval_err, query=processed_query)

    res = {
        "answer": final_answer,
        "status": status,
        "grounded": grounded,
        "reason": reason,
        "provider": provider,
        "sources": sources,
        "evaluation": ragas_scores,
        "mode": mode,
        "latency_ms": latency_ms
    }
    _record_chat_history(processed_query, res)
    return res


@app.get("/api/chat/history")
def get_chat_history_endpoint():
    return {"history": _chat_history}


@app.delete("/api/chat/history")
def clear_chat_history_endpoint():
    global _chat_history
    _chat_history = []
    return {"status": "cleared"}


@app.get("/api/health")
def health_endpoint(mode: str = "llamaparse"):
    if mode == "llamaparse":
        index_ready = os.path.exists(CHROMA_DIR_LLAMAPARSE) and os.path.exists(BM25_PKL_LLAMAPARSE)
    else:
        index_ready = os.path.exists(CHROMA_DIR) and os.path.exists(BM25_PKL)
    return {"status": "ok", "mode": mode, "index_ready": index_ready}


@app.post("/api/admin/login")
def admin_login_endpoint(req: AdminLoginRequest, request: Request):
    if not is_admin_configured():
        raise HTTPException(
            status_code=503,
            detail="Admin credentials are not configured on the server.",
        )

    check_login_rate_limit(request)

    if not verify_admin_credentials(req.username, req.password):
        record_failed_login(request)
        logger.warning("[SECURITY_ALERT] Failed admin login attempt from %s", request.client.host if request.client else "unknown")
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    clear_failed_logins(request)
    token = create_session_token(req.username.strip())
    resp = JSONResponse(content={"authenticated": True, "username": req.username.strip()})
    set_session_cookie(resp, request, token)
    return resp


@app.post("/api/admin/logout")
def admin_logout_endpoint():
    resp = JSONResponse(content={"authenticated": False})
    clear_session_cookie(resp)
    return resp


@app.get("/api/admin/me")
def admin_me_endpoint(admin_user: str = Depends(require_admin_api)):
    return {"authenticated": True, "username": admin_user}


@app.get("/api/admin/status")
@app.get("/api/status")
def status_endpoint(mode: str = "llamaparse", admin_user: str = Depends(require_admin_api)):
    if mode == "llamaparse":
        index_ready = os.path.exists(CHROMA_DIR_LLAMAPARSE) and os.path.exists(BM25_PKL_LLAMAPARSE)
    else:
        index_ready = os.path.exists(CHROMA_DIR) and os.path.exists(BM25_PKL)
    corpus = scan_corpus_health()
    telemetry = scan_telemetry()
    return {
        "mode": mode,
        "index_ready": index_ready,
        "unindexed_pdfs": len(corpus["unindexed_pdfs"]),
        "unindexed_mds": len(corpus["unindexed_mds"]),
        "telemetry": telemetry
    }


@app.post("/api/index")
def index_endpoint(mode: str = "llamaparse", admin_user: str = Depends(require_admin_api)):
    try:
        if mode == "pypdf":
            new_files = get_new_files()
            if not new_files:
                return {"message": "All PDFs are already indexed.", "count": 0}
            vs, bm25, n = ingest_pipeline()
            _stores["pypdf"]["vs"] = vs
            _stores["pypdf"]["bm25"] = bm25
            return {"message": f"Successfully indexed {n} chunks from {len(new_files)} PDF(s).", "count": n}
        else:
            new_mds = get_new_llamaparse_files()
            if not new_mds:
                return {"message": "All parsed markdown documents are already indexed.", "count": 0}
            vs, bm25, n = ingest_llamaparse_pipeline()
            _stores["llamaparse"]["vs"] = vs
            _stores["llamaparse"]["bm25"] = bm25
            return {"message": f"Successfully indexed {n} chunks from {len(new_mds)} markdown file(s).", "count": n}
    except Exception as e:
        err = log_api_error(f"{mode} Indexing", e)
        return JSONResponse(status_code=500, content={"error": err})


@app.post("/api/upload")
async def upload_endpoint(files: List[UploadFile] = File(...), admin_user: str = Depends(require_admin_api)):
    os.makedirs(DOCS_DIR, exist_ok=True)
    saved = []
    for f in files:
        safe_name = os.path.basename(f.filename or "")
        if safe_name.endswith(".pdf"):
            dest = os.path.join(DOCS_DIR, safe_name)
            if not os.path.exists(dest):
                content = await f.read()
                with open(dest, "wb") as out:
                    out.write(content)
                saved.append(safe_name)
    return {"saved": saved, "count": len(saved)}


def _count_chroma_chunks(mode: str, chroma_dir: str, collection_name: str) -> int:
    """Returns indexed chunk count from cached store or local Chroma persistence without network calls."""
    cached_vs = _stores.get(mode, {}).get("vs")
    if cached_vs is not None and hasattr(cached_vs, "_collection"):
        try:
            return int(cached_vs._collection.count())
        except Exception:
            pass
    if os.path.exists(chroma_dir):
        try:
            client = chromadb.PersistentClient(path=chroma_dir)
            col = client.get_collection(collection_name)
            return int(col.count())
        except Exception:
            return 0
    return 0


def get_chunk_counts() -> dict:
    return {
        "llamaparse": _count_chroma_chunks("llamaparse", CHROMA_DIR_LLAMAPARSE, COLLECTION_NAME_LLAMAPARSE),
        "pypdf": _count_chroma_chunks("pypdf", CHROMA_DIR, COLLECTION_NAME),
    }


@app.get("/api/evaluation/history")
def eval_history_endpoint(admin_user: str = Depends(require_admin_api)):
    return {
        "history": _ragas_session_history,
        "latencies": _session_latencies,
        "chunk_counts": get_chunk_counts(),
    }


@app.delete("/api/admin/evaluation/history")
def clear_eval_history_endpoint(admin_user: str = Depends(require_admin_api)):
    global _ragas_session_history, _session_latencies
    _ragas_session_history = []
    _session_latencies = []
    return {"status": "cleared"}


@app.get("/api/reviewer/briefing")
def reviewer_briefing_endpoint(admin_user: str = Depends(require_admin_api)):
    return {
        "briefing": generate_daily_briefing(_ragas_session_history),
        "telemetry": scan_telemetry(),
        "corpus": scan_corpus_health()
    }


# Mount static frontend
os.makedirs("frontend", exist_ok=True)
app.mount("/static", StaticFiles(directory="frontend"), name="static")


@app.get("/")
def serve_index():
    return FileResponse("frontend/index.html")


@app.get("/admin/login")
def serve_admin_login(request: Request):
    if is_admin_authenticated(request):
        return RedirectResponse(url="/admin", status_code=302)
    if os.path.exists("frontend/admin_login.html"):
        return FileResponse("frontend/admin_login.html")
    return HTMLResponse("<html><body><h1>Admin Login</h1><p>Admin UI pending Phase 3.</p></body></html>")


@app.get("/admin")
def serve_admin_dashboard(request: Request):
    if not is_admin_authenticated(request):
        return RedirectResponse(url="/admin/login", status_code=302)
    if os.path.exists("frontend/admin.html"):
        return FileResponse("frontend/admin.html")
    return HTMLResponse("<html><body><h1>Admin Dashboard</h1><p>Admin UI pending Phase 3.</p></body></html>")
