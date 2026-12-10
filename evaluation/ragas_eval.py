import math
import time
from typing import List, Dict, Any, Optional
from loguru import logger

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig

from configs.settings import get_settings, RAGASMetrics
from ingestion.embedder import get_embedding_model
from retrieval.naive_rag import get_llm

settings = get_settings()

_ragas_llm: Optional[LangchainLLMWrapper] = None
_ragas_embeddings: Optional[LangchainEmbeddingsWrapper] = None

def get_ragas_llm() -> LangchainLLMWrapper:
    """
    Cached RAGAS LLM wrapper backed by the active provider (Ollama or Groq).
    Uses temperature=0.0, higher token headroom, and low reasoning effort on
    GPT-OSS models so reasoning tokens do not truncate RAGAS JSON outputs.
    """
    global _ragas_llm

    if _ragas_llm is None:
        logger.info(
            f"Initializing RAGAS LLM | "
            f"provider={settings.llm_provider} "
            f"model={settings.active_llm_model}"
        )
        base_llm = get_llm(max_tokens=2048, temperature=0.0)
        if settings.llm_provider == "groq" and "gpt-oss" in settings.active_llm_model:
            extra = dict(getattr(base_llm, "model_kwargs", None) or {})
            extra["reasoning_effort"] = "low"
            base_llm.model_kwargs = extra
        _ragas_llm = LangchainLLMWrapper(base_llm)
        logger.success(f"RAGAS LLM ready: {settings.active_llm_model}")

    return _ragas_llm

def get_ragas_embeddings() -> LangchainEmbeddingsWrapper:
    """
    Cached RAGAS embeddings wrapper reusing the shared BGE singleton
    from ingestion/embedder.py to avoid loading a second ~1.3GB copy in RAM.
    """
    global _ragas_embeddings

    if _ragas_embeddings is None:
        logger.info(f"Wrapping shared BGE embeddings for RAGAS | model={settings.embedding_model}")
        _ragas_embeddings = LangchainEmbeddingsWrapper(get_embedding_model())
        logger.success(f"RAGAS embeddings ready: {settings.embedding_model}")

    return _ragas_embeddings

def get_ragas_metrics(has_ground_truth: bool = True) -> list:
    """
    Return configured RAGAS 0.1.x metric singletons with LLM and embeddings bound.
    Omits ground-truth-dependent metrics when no reference answers are present.
    """
    llm = get_ragas_llm()
    embeddings = get_ragas_embeddings()

    faithfulness.llm = llm
    answer_relevancy.llm = llm
    answer_relevancy.embeddings = embeddings
    if settings.llm_provider == "groq":

        answer_relevancy.strictness = 1
    context_precision.llm = llm
    context_recall.llm = llm

    if has_ground_truth:
        return [faithfulness, answer_relevancy, context_precision, context_recall]
    return [faithfulness, answer_relevancy]

def build_ragas_dataset(
    results: List[Dict[str, Any]],
) -> tuple[Optional[Dataset], bool]:
    """
    Convert pipeline result dicts into a HuggingFace Dataset for ragas 0.1.20.
    Uses singular 'ground_truth' (str) column required by ragas 0.1.x.
    Returns (dataset, has_ground_truth).
    """
    questions, answers, contexts_list, ground_truths = [], [], [], []
    skipped = 0

    for r in results:
        query = (r.get("query") or "").strip()
        answer = (r.get("answer") or "").strip()
        ctxs = r.get("contexts", [])

        if not query or not answer or not ctxs:
            skipped += 1
            continue

        questions.append(query)
        answers.append(answer)
        contexts_list.append(ctxs if isinstance(ctxs, list) else [str(ctxs)])
        ground_truths.append((r.get("ground_truth") or "").strip())

    if not questions:
        logger.warning(f"RAGAS: no valid results to evaluate (skipped {skipped} empty results)")
        return None, False

    if skipped > 0:
        logger.warning(f"RAGAS: skipped {skipped} incomplete results")

    has_ground_truth = any(bool(gt) for gt in ground_truths)

    data: Dict[str, Any] = {
        "question": questions,
        "answer": answers,
        "contexts": contexts_list,
    }
    if has_ground_truth:
        data["ground_truth"] = ground_truths

    dataset = Dataset.from_dict(data)
    logger.info(
        f"RAGAS dataset built | rows={len(questions)} "
        f"skipped={skipped} has_ground_truth={has_ground_truth}"
    )
    return dataset, has_ground_truth

def evaluate_single(
    query: str,
    answer: str,
    contexts: List[str],
    ground_truth: Optional[str] = None,
) -> Dict[str, float]:
    """Evaluate a single query-answer-context triple with RAGAS."""
    if not answer.strip() or not contexts:
        logger.warning("RAGAS single eval: empty answer or contexts")
        return _zero_scores()

    result = {
        "query": query,
        "answer": answer,
        "contexts": contexts,
        "ground_truth": ground_truth or "",
    }
    return evaluate_batch([result])

def evaluate_batch(
    results: List[Dict[str, Any]],
    metrics: Optional[list] = None,
) -> Dict[str, float]:
    """Evaluate a batch of RAG results with RAGAS and return averaged scores."""
    if not results:
        logger.warning("RAGAS batch eval: empty results list")
        return _zero_scores()

    dataset, has_ground_truth = build_ragas_dataset(results)
    if dataset is None:
        return _zero_scores()

    active_metrics = metrics or get_ragas_metrics(has_ground_truth=has_ground_truth)
    run_config = RunConfig(
        timeout=120,
        max_retries=3,
        max_wait=15,
        max_workers=1 if settings.llm_provider == "groq" else 4,
    )

    logger.info(
        f"Running RAGAS evaluation | "
        f"rows={len(dataset)} "
        f"metrics={[m.name for m in active_metrics]} "
        f"max_workers={run_config.max_workers}"
    )

    start = time.time()
    try:
        eval_result = evaluate(
            dataset=dataset,
            metrics=active_metrics,
            llm=get_ragas_llm(),
            embeddings=get_ragas_embeddings(),
            run_config=run_config,
            raise_exceptions=False,
        )
        elapsed = time.time() - start

        scores = _extract_scores(eval_result)
        logger.success(f"RAGAS complete | time={elapsed:.1f}s | scores={scores}")
        return scores

    except Exception as e:
        logger.error(f"RAGAS evaluation failed: {e}")
        return _zero_scores()

def evaluate_per_query(
    results: List[Dict[str, Any]],
    metrics: Optional[list] = None,
) -> List[Dict[str, Any]]:
    """Evaluate each result individually and attach ragas_scores."""
    scored_results = []

    for i, result in enumerate(results):
        logger.info(
            f"RAGAS per-query eval {i + 1}/{len(results)} | "
            f"query='{result.get('query', '')[:50]}...'"
        )
        try:
            scores = evaluate_single(
                query=result.get("query", ""),
                answer=result.get("answer", ""),
                contexts=result.get("contexts", []),
                ground_truth=result.get("ground_truth"),
            )
        except Exception as e:
            logger.warning(f"RAGAS per-query eval failed: {e}")
            scores = _zero_scores()

        result_copy = result.copy()
        result_copy["ragas_scores"] = scores
        scored_results.append(result_copy)

    return scored_results

def evaluate_strategies(
    strategy_results: Dict[str, List[Dict[str, Any]]],
    metrics: Optional[list] = None,
) -> Dict[str, Dict[str, float]]:
    """Evaluate multiple strategies and return scores per strategy."""
    strategy_scores = {}

    for strategy_name, results in strategy_results.items():
        logger.info(f"RAGAS evaluating strategy: {strategy_name} | n={len(results)}")
        try:
            strategy_scores[strategy_name] = evaluate_batch(results=results, metrics=metrics)
        except Exception as e:
            logger.error(f"RAGAS failed for strategy {strategy_name}: {e}")
            strategy_scores[strategy_name] = _zero_scores()

    logger.success(
        f"RAGAS strategy comparison complete | strategies={list(strategy_scores.keys())}"
    )
    return strategy_scores

def _extract_scores(eval_result) -> Dict[str, float]:
    """Extract float metric scores from a RAGAS 0.1.x Result object."""
    scores = {}
    metric_name_map = {
        "faithfulness": RAGASMetrics.FAITHFULNESS,
        "answer_relevancy": RAGASMetrics.ANSWER_RELEVANCY,
        "context_precision": RAGASMetrics.CONTEXT_PRECISION,
        "context_recall": RAGASMetrics.CONTEXT_RECALL,
    }

    for ragas_name, our_name in metric_name_map.items():
        try:
            val = eval_result[ragas_name]
            if hasattr(val, "mean"):
                v = float(val.mean())
            elif isinstance(val, (int, float)):
                v = float(val)
            else:
                v = 0.0
            scores[our_name] = round(v, 4) if not math.isnan(v) else 0.0
        except (KeyError, TypeError, ValueError):
            scores[our_name] = 0.0

    return scores

def _zero_scores() -> Dict[str, float]:
    """Return zeroed scores for all RAGAS metrics."""
    return {metric: 0.0 for metric in RAGASMetrics.ALL}

def get_metric_descriptions() -> Dict[str, str]:
    """Return human-readable descriptions of each RAGAS metric."""
    return {
        RAGASMetrics.FAITHFULNESS: (
            "Measures if the answer is factually grounded in the "
            "retrieved context. High = no hallucination. "
            "Range: 0.0 to 1.0"
        ),
        RAGASMetrics.ANSWER_RELEVANCY: (
            "Measures if the answer actually addresses the question. "
            "High = on-topic response. "
            "Range: 0.0 to 1.0"
        ),
        RAGASMetrics.CONTEXT_PRECISION: (
            "Measures what fraction of retrieved chunks are relevant. "
            "High = retriever returns useful context. "
            "Range: 0.0 to 1.0"
        ),
        RAGASMetrics.CONTEXT_RECALL: (
            "Measures if retrieved context covers the ground truth. "
            "Requires ground_truth. High = nothing important was missed. "
            "Range: 0.0 to 1.0"
        ),
    }
