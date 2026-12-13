# src/retrieval.py
import hashlib
import logging
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from langchain_cohere import CohereRerank
from src.config import (
    COHERE_API_KEY, RETRIEVE_K, RERANK_TOP_N
)

logger = logging.getLogger(__name__)

# Module-level cached reranker singleton with thread safety
_reranker_instance = None
_reranker_lock = threading.Lock()
MAX_RERANK_CANDIDATES = 25

# Minimal standard English stopwords stripped before dense/sparse retrieval
# so grammatical filler does not overwhelm rare technical keywords in BM25 or embeddings.
_SEARCH_STOPWORDS = {
    "i", "me", "my", "we", "you", "your", "he", "she", "it", "its", "they", "them",
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "am", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "can", "could",
    "would", "should", "will", "just", "not", "no", "this", "that", "these", "those",
    "there", "here", "about", "into", "what", "which", "who",
    "don", "dont", "didn", "didnt", "ive", "im", "youre", "basically", "really",
}


def get_reranker():
    """Returns a thread-safe cached singleton CohereRerank client to reuse HTTP connections."""
    global _reranker_instance
    if _reranker_instance is None:
        with _reranker_lock:
            if _reranker_instance is None:
                _reranker_instance = CohereRerank(
                    cohere_api_key=COHERE_API_KEY,
                    model="rerank-english-v3.0",
                    top_n=RERANK_TOP_N,
                )
    return _reranker_instance


def _get_doc_key(doc) -> str:
    """
    Generates a reliable, unique key for a document chunk.
    Prefers explicit source + chunk_id metadata; falls back to SHA-256 of normalized text.
    """
    source = doc.metadata.get("source")
    chunk_id = doc.metadata.get("chunk_id")
    if source is not None and chunk_id is not None:
        return f"{source}:{chunk_id}"
    
    page = doc.metadata.get("page")
    if source is not None and page is not None:
        content_hash = hashlib.sha256(doc.page_content.strip().encode("utf-8")).hexdigest()[:16]
        return f"{source}:p{page}:{content_hash}"

    return hashlib.sha256(doc.page_content.strip().encode("utf-8")).hexdigest()


def build_hybrid_retriever(vectorstore, bm25_retriever):
    """
    Wraps vectorstore as a dense retriever with search depth k=RETRIEVE_K.
    Does NOT mutate shared state on bm25_retriever.
    """
    dense = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": RETRIEVE_K},
    )
    return dense, bm25_retriever


def reciprocal_rank_fusion(dense_docs, sparse_docs, k=60):
    """Merge dense + sparse results using RRF scoring with stable document identity."""
    scores = {}
    doc_map = {}

    for rank, doc in enumerate(dense_docs):
        key = _get_doc_key(doc)
        scores[key] = scores.get(key, 0) + 1 / (k + rank + 1)
        doc_map[key] = doc

    for rank, doc in enumerate(sparse_docs):
        key = _get_doc_key(doc)
        scores[key] = scores.get(key, 0) + 1 / (k + rank + 1)
        doc_map[key] = doc

    sorted_keys = sorted(scores, key=scores.get, reverse=True)
    return [doc_map[k] for k in sorted_keys]


def _fetch_dense_with_retry(dense, query: str, max_retries: int = 3):
    """
    Executes dense retrieval with exponential backoff retry for transient API errors (503, 429, timeouts).
    Falls back gracefully to an empty list so BM25 keyword search can still fulfill the query.
    """
    for attempt in range(max_retries):
        try:
            return dense.invoke(query)
        except Exception as e:
            err_str = str(e).lower()
            # Fast fail on non-retryable authentication or client config errors
            if any(fatal in err_str for fatal in ["401", "403", "unauthorized", "invalid_api_key"]):
                logger.error("Non-retryable dense retrieval error: %s", e)
                raise e

            if attempt == max_retries - 1:
                logger.warning(
                    "Dense retrieval failed after %d attempts (%s). Gracefully falling back to BM25 sparse results.",
                    max_retries, e
                )
                return []

            is_overload = any(k in err_str for k in ["503", "overload", "429", "rate limit"])
            base = 1.2 if is_overload else 0.7
            backoff = min(base * (1.8 ** attempt), 5.0) + random.uniform(0.1, 0.4)
            logger.warning(
                "Dense retrieval attempt %d failed (%s). Retrying in %.2fs...",
                attempt + 1, e, backoff
            )
            time.sleep(backoff)
    return []


def _fetch_sparse_safe(sparse, query: str):
    """Safe execution of local BM25 sparse search."""
    try:
        return sparse.invoke(query)
    except Exception as e:
        logger.warning("Sparse retrieval failed: %s", e)
        return []


def _extract_search_query(query: str) -> str:
    """
    Distills conversational questions into a focused technical search query
    by stripping contractions and grammatical filler while preserving domain terms.
    """
    cleaned = re.sub(r"(?i)\b(?:can|won)['’]t\b", "", query)
    cleaned = re.sub(r"(?i)n['’]t\b", "", cleaned)
    cleaned = re.sub(r"(?i)['’](?:s|ve|ll|re|d|m)\b", "", cleaned)
    tokens = re.findall(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*", cleaned)
    kept = [t for t in tokens if t.lower() not in _SEARCH_STOPWORDS and len(t) > 1]
    return " ".join(kept) if kept else query


def _find_title_intro_chunks(query: str, bm25_retriever, max_per_source: int = 3) -> list:
    """
    Detects when a query names a specific paper or title in the corpus and ensures
    that paper's introductory/abstract chunks are included in the rerank pool.
    """
    docs = getattr(bm25_retriever, "docs", None)
    if not docs:
        return []

    q_norm = re.sub(r"[^a-z0-9]+", " ", query.lower())
    q_tokens = {t for t in q_norm.split() if len(t) >= 3 and t not in _SEARCH_STOPWORDS}
    if not q_tokens:
        return []

    by_source = {}
    for doc in docs:
        src = doc.metadata.get("source", "")
        by_source.setdefault(src, []).append(doc)

    matched = []
    for src, src_docs in by_source.items():
        stem_norm = re.sub(r"[^a-z0-9]+", " ", src.rsplit(".", 1)[0].lower())
        stem_tokens = [t for t in stem_norm.split() if len(t) >= 3 and t not in _SEARCH_STOPWORDS]
        h1_texts = " ".join(str(d.metadata.get("Header 1") or "") for d in src_docs[:5])
        title_norm = stem_norm + " " + re.sub(r"[^a-z0-9]+", " ", h1_texts.lower())
        title_tokens = {t for t in title_norm.split() if len(t) >= 3 and t not in _SEARCH_STOPWORDS}

        overlap = q_tokens & title_tokens
        stem_exact_hit = any(t in q_tokens and len(t) >= 4 for t in stem_tokens)
        if len(overlap) >= 2 or stem_exact_hit:
            # Skip tiny header/preprint stubs and take early overview chunks
            substantive = [d for d in src_docs[:8] if len(d.page_content.strip()) > 120]
            matched.extend(substantive[:max_per_source])

    return matched


def retrieve(query, vectorstore, bm25_retriever, use_rerank=True):
    """
    Optimized hybrid retrieval pipeline:
    1. Distills conversational phrasing to a clean search query for dense + BM25 retrieval.
    2. Parallel execution of Dense (vector) with backoff retry and Sparse (BM25) search.
    3. Reciprocal Rank Fusion (RRF) merged with title-matched abstract/intro chunks.
    4. Reranking via thread-safe singleton Cohere client against original user query.
    5. Graceful fallback to RRF candidates on network or API failures.
    """
    dense, sparse = build_hybrid_retriever(vectorstore, bm25_retriever)
    search_query = _extract_search_query(query)

    # 1. Fetch dense and sparse results concurrently in background threads
    with ThreadPoolExecutor(max_workers=2) as executor:
        future_dense = executor.submit(_fetch_dense_with_retry, dense, search_query)
        future_sparse = executor.submit(_fetch_sparse_safe, sparse, search_query)
        dense_docs = future_dense.result()
        sparse_docs = future_sparse.result()

    # If both dense and sparse returned nothing, raise error so UI can display it
    if not dense_docs and not sparse_docs:
        raise RuntimeError("Both dense vector search and sparse BM25 search failed to retrieve any documents.")

    # 2. Merge with Reciprocal Rank Fusion and inject intro chunks for named papers
    merged = reciprocal_rank_fusion(dense_docs, sparse_docs)
    intro_docs = _find_title_intro_chunks(query, bm25_retriever)

    seen_keys = set()
    candidates = []
    for doc in intro_docs + merged:
        key = _get_doc_key(doc)
        if key not in seen_keys:
            seen_keys.add(key)
            candidates.append(doc)
        if len(candidates) >= MAX_RERANK_CANDIDATES:
            break

    # 3. Optional or fallback reranking
    if not use_rerank or not candidates:
        return candidates[:RERANK_TOP_N]

    try:
        reranker = get_reranker()
        reranked = reranker.compress_documents(candidates, query)
        # Explicitly enforce RERANK_TOP_N cap
        return reranked[:RERANK_TOP_N]
    except Exception as e:
        logger.warning("Cohere reranking failed (%s), falling back to top RRF results.", e)
        return candidates[:RERANK_TOP_N]

