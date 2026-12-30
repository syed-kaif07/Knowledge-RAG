# src/eval_ragas.py
# RAGAS 0.4.3 Online Evaluation Module

import asyncio
import logging
import math
import sys
import types
import warnings

# --- Ragas 0.4.3 / LangChain Community Compatibility Patch ---
# Ragas 0.4.3 attempts to import langchain_community.chat_models.vertexai,
# which was sunset in modern langchain-community versions.
if "langchain_community.chat_models.vertexai" not in sys.modules:
    vertex_patch = types.ModuleType("vertexai")
    vertex_patch.ChatVertexAI = None
    sys.modules["langchain_community.chat_models.vertexai"] = vertex_patch

# Suppress non-critical deprecation warnings during metric evaluations
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from datasets import Dataset
from ragas import evaluate
from ragas.llms.base import BaseRagasLLM
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    LLMContextPrecisionWithoutReference,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from src.config import NVIDIA_API_KEY, LLM_MODEL, GROQ_API_KEY, GROQ_LLM_MODEL
from src.embeddings import get_embeddings

logger = logging.getLogger(__name__)

JUDGE_MAX_TOKENS = 4096
PRIMARY_JUDGE_TIMEOUT_SEC = 20.0


class ResilientRagasLLM(BaseRagasLLM):
    """
    RAGAS judge wrapper that uses NVIDIA NIM with sufficient max_tokens for
    reasoning output and fails over automatically to Groq on timeouts, API
    errors, or incomplete generations (LLMDidNotFinishException).
    """

    def __init__(
        self,
        primary,
        fallback=None,
        primary_timeout: float = PRIMARY_JUDGE_TIMEOUT_SEC,
    ):
        super().__init__(run_config=RunConfig(timeout=45, max_retries=1, max_workers=4))
        self.primary = primary
        self.fallback = fallback
        self.primary_timeout = primary_timeout
        self._use_fallback = False

    def set_run_config(self, run_config: RunConfig):
        self.run_config = run_config
        if self.primary is not None:
            self.primary.set_run_config(RunConfig(timeout=int(self.primary_timeout), max_retries=0, max_workers=4))
        if self.fallback is not None:
            self.fallback.set_run_config(run_config)

    def generate_text(self, prompt, n=1, temperature=0.01, stop=None, callbacks=None):
        if self._use_fallback and self.fallback is not None:
            return self.fallback.generate_text(prompt, n=n, temperature=temperature, stop=stop, callbacks=callbacks)
        try:
            res = self.primary.generate_text(prompt, n=n, temperature=temperature, stop=stop, callbacks=callbacks)
            if not self.primary.is_finished(res):
                raise RuntimeError("Primary judge generation did not finish cleanly.")
            return res
        except Exception as e:
            if self.fallback is not None:
                logger.warning("RAGAS primary judge failed (%s: %s). Failing over to Groq judge.", type(e).__name__, e)
                self._use_fallback = True
                return self.fallback.generate_text(prompt, n=n, temperature=temperature, stop=stop, callbacks=callbacks)
            raise

    async def agenerate_text(self, prompt, n=1, temperature=0.01, stop=None, callbacks=None):
        if self._use_fallback and self.fallback is not None:
            return await self.fallback.agenerate_text(prompt, n=n, temperature=temperature, stop=stop, callbacks=callbacks)
        try:
            res = await asyncio.wait_for(
                self.primary.agenerate_text(prompt, n=n, temperature=temperature, stop=stop, callbacks=callbacks),
                timeout=self.primary_timeout,
            )
            if not self.primary.is_finished(res):
                raise RuntimeError("Primary judge generation did not finish cleanly.")
            return res
        except Exception as e:
            if self.fallback is not None:
                logger.warning("RAGAS primary judge failed (%s: %s). Failing over to Groq judge.", type(e).__name__, e)
                self._use_fallback = True
                return await self.fallback.agenerate_text(prompt, n=n, temperature=temperature, stop=stop, callbacks=callbacks)
            raise

    def is_finished(self, response) -> bool:
        active = self.fallback if (self._use_fallback and self.fallback is not None) else self.primary
        return active.is_finished(response)

    async def generate(self, prompt, n=1, temperature=0.01, stop=None, callbacks=None):
        if self._use_fallback and self.fallback is not None:
            return await self.fallback.generate(prompt, n=n, temperature=temperature, stop=stop, callbacks=callbacks)
        try:
            return await asyncio.wait_for(
                self.primary.generate(prompt, n=n, temperature=temperature, stop=stop, callbacks=callbacks),
                timeout=self.primary_timeout,
            )
        except Exception as e:
            if self.fallback is not None:
                logger.warning("RAGAS primary judge failed (%s: %s). Failing over to Groq judge.", type(e).__name__, e)
                self._use_fallback = True
                return await self.fallback.generate(prompt, n=n, temperature=temperature, stop=stop, callbacks=callbacks)
            raise


def get_evaluator_llm():
    """Deterministic resilient LLM judge (NVIDIA NIM primary with Groq failover)."""
    primary = LangchainLLMWrapper(
        ChatNVIDIA(
            model=LLM_MODEL,
            api_key=NVIDIA_API_KEY,
            temperature=0.0,
            max_tokens=JUDGE_MAX_TOKENS,
        ),
        bypass_n=True,
    )

    fallback = None
    if GROQ_API_KEY:
        try:
            from langchain_groq import ChatGroq
            fallback = LangchainLLMWrapper(
                ChatGroq(
                    model=GROQ_LLM_MODEL,
                    api_key=GROQ_API_KEY,
                    temperature=0.0,
                    max_tokens=JUDGE_MAX_TOKENS,
                ),
                bypass_n=True,
            )
        except Exception as e:
            logger.warning("Failed to initialize Groq RAGAS fallback judge: %s", e)

    return ResilientRagasLLM(primary=primary, fallback=fallback)


def get_evaluator_embeddings():
    """Embeddings provider for vector-based evaluation metrics like answer_relevancy."""
    return LangchainEmbeddingsWrapper(get_embeddings())


def _clean_metric_score(val) -> float:
    """
    Safely converts a Ragas metric score to a float clamped between 0.0 and 1.0.
    Handles NaN, None, inf, and conversion errors by returning 0.0 rather
    than erroneously converting NaN to 1.0 via min/max.
    """
    if val is None:
        return 0.0
    try:
        score = float(val)
        if math.isnan(score) or math.isinf(score):
            return 0.0
        return round(max(0.0, min(1.0, score)), 4)
    except (ValueError, TypeError):
        return 0.0


def evaluate_query_ragas(user_query: str, answer: str, contexts: list[str]) -> dict:
    """
    Evaluates a single RAG query response using Ragas 0.4.3 metrics:
    - Faithfulness (is the answer grounded in the context?)
    - Answer Relevancy (is the answer relevant to the query?)
    - Context Utilization (reference-free context precision score)

    Returns dict with keys: 'faithfulness', 'answer_relevancy', 'context_utilization'.
    """
    if not contexts:
        return {
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "context_utilization": 0.0,
        }

    try:
        dataset = Dataset.from_dict({
            "question": [user_query],
            "answer": [answer],
            "contexts": [contexts],
        })

        llm = get_evaluator_llm()
        embeddings = get_evaluator_embeddings()
        context_util_metric = LLMContextPrecisionWithoutReference()
        eval_run_config = RunConfig(timeout=45, max_retries=1, max_workers=4)

        eval_result = evaluate(
            dataset=dataset,
            metrics=[faithfulness, answer_relevancy, context_util_metric],
            llm=llm,
            embeddings=embeddings,
            run_config=eval_run_config,
            raise_exceptions=False,
        )

        scores = eval_result.to_pandas().iloc[0]

        result = {
            "faithfulness": _clean_metric_score(scores.get("faithfulness")),
            "answer_relevancy": _clean_metric_score(scores.get("answer_relevancy")),
            "context_utilization": _clean_metric_score(scores.get("llm_context_precision_without_reference")),
        }

        # Log if any individual metric fell back to NaN/None inside RAGAS
        raw_vals = {
            "faithfulness": scores.get("faithfulness"),
            "answer_relevancy": scores.get("answer_relevancy"),
            "context_utilization": scores.get("llm_context_precision_without_reference"),
        }
        failed = [k for k, v in raw_vals.items() if v is None or (isinstance(v, float) and math.isnan(v))]
        if failed:
            logger.warning("RAGAS metric(s) returned NaN/None and were clamped to 0.0: %s", failed)

        return result

    except Exception as e:
        logger.warning("RAGAS evaluation failed: %s", e, exc_info=True)
        return {
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "context_utilization": 0.0,
        }
