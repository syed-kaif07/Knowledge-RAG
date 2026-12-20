# src/embeddings.py
# OpenRouter Embeddings Adapter for LangChain, ChromaDB, MongoDB Atlas, and RAGAS

import logging
import random
import time
import requests
from langchain_core.embeddings import Embeddings
from src.config import OPENROUTER_API_KEY, EMBED_MODEL

logger = logging.getLogger(__name__)

OPENROUTER_EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings"


class OpenRouterEmbeddings(Embeddings):
    """LangChain-compatible embedding client backed by OpenRouter's /v1/embeddings API."""

    def __init__(
        self,
        model: str = EMBED_MODEL,
        api_key: str | None = None,
        batch_size: int = 32,
        timeout: int = 60,
        max_retries: int = 4,
        site_url: str = "http://localhost:8000",
        site_name: str = "Knowledge RAG",
    ):
        self.model = model
        self.api_key = api_key if api_key is not None else OPENROUTER_API_KEY
        self.batch_size = batch_size
        self.timeout = timeout
        self.max_retries = max_retries
        self.site_url = site_url
        self.site_name = site_name
        self._session = requests.Session()

    def _request_embeddings(self, inputs: list[str]) -> list[list[float]]:
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY not found in environment or .env file.")

        sanitized = [t if (t and t.strip()) else " " for t in inputs]
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": self.site_url,
            "X-OpenRouter-Title": self.site_name,
        }
        payload = {
            "model": self.model,
            "input": sanitized,
            "encoding_format": "float",
        }

        for attempt in range(self.max_retries):
            try:
                resp = self._session.post(
                    OPENROUTER_EMBEDDINGS_URL,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )

                if resp.status_code in (401, 403):
                    raise ValueError(f"OpenRouter authentication failed ({resp.status_code}): {resp.text}")

                if resp.status_code in (429, 500, 502, 503, 504):
                    if attempt == self.max_retries - 1:
                        resp.raise_for_status()
                    backoff = min(1.5 * (2 ** attempt), 10.0) + random.uniform(0.1, 0.5)
                    logger.warning(
                        "OpenRouter embeddings transient HTTP %s. Retrying in %.2fs...",
                        resp.status_code, backoff
                    )
                    time.sleep(backoff)
                    continue

                resp.raise_for_status()
                body = resp.json()
                data = sorted(body.get("data", []), key=lambda item: item.get("index", 0))
                if len(data) != len(sanitized):
                    raise ValueError(
                        f"OpenRouter returned {len(data)} embeddings for {len(sanitized)} inputs."
                    )
                return [item["embedding"] for item in data]

            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
                if attempt == self.max_retries - 1:
                    raise e
                backoff = min(1.5 * (2 ** attempt), 10.0) + random.uniform(0.1, 0.5)
                logger.warning(
                    "OpenRouter embeddings attempt %d failed (%s). Retrying in %.2fs...",
                    attempt + 1, e, backoff
                )
                time.sleep(backoff)

        raise RuntimeError("OpenRouter embeddings failed after maximum retries.")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            all_embeddings.extend(self._request_embeddings(batch))
        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        return self._request_embeddings([text])[0]


_embeddings_instance = None


def get_embeddings() -> OpenRouterEmbeddings:
    """Returns a cached singleton OpenRouterEmbeddings client."""
    global _embeddings_instance
    if _embeddings_instance is None:
        _embeddings_instance = OpenRouterEmbeddings()
    return _embeddings_instance
