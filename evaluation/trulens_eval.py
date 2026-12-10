import time
from typing import List, Dict, Any, Optional
from loguru import logger

from configs.settings import get_settings, TruLensMetrics
from retrieval.naive_rag import get_llm

settings = get_settings()

_provider = None

def _import_langchain_provider():
    """Support both trulens_eval 0.33.x and trulens 1.x/2.x package namespaces."""
    try:
        from trulens_eval.feedback.provider.langchain import Langchain
        return Langchain
    except ImportError:
        from trulens.providers.langchain import Langchain
        return Langchain

def _get_tru_session():
    """Return Tru / TruSession instance compatible with installed TruLens version."""
    try:
        from trulens_eval import Tru
        return Tru()
    except ImportError:
        from trulens.core import TruSession
        return TruSession()

def _parse_score(raw: Any) -> Optional[float]:
    """
    Normalize TruLens feedback outputs to a clamped [0.0, 1.0] float.
    Returns None if the judge output could not be parsed so callers can fall back.
    """
    val = raw[0] if isinstance(raw, tuple) else raw

    if val is None:
        return None

    if isinstance(val, dict):
        numeric = [float(v) for v in val.values() if isinstance(v, (int, float))]
        score = sum(numeric) / len(numeric) if numeric else None
    elif isinstance(val, (int, float)):
        score = float(val)
    else:
        return None

    if score is None:
        return None
    return round(max(0.0, min(1.0, score)), 4)

def get_provider():
    """
    TruLens LangChain provider singleton backed by the active LLM (Ollama or Groq).
    Uses higher max_tokens and low reasoning effort on GPT-OSS models so CoT
    groundedness explanations do not truncate before emitting final scores.
    """
    global _provider

    if _provider is None:
        try:
            LangchainProvider = _import_langchain_provider()

            logger.info(
                f"Initializing TruLens provider | "
                f"provider={settings.llm_provider} "
                f"model={settings.active_llm_model}"
            )
            base_llm = get_llm(max_tokens=2048, temperature=0.0)
            if settings.llm_provider == "groq" and "gpt-oss" in settings.active_llm_model:
                extra = dict(getattr(base_llm, "model_kwargs", None) or {})
                extra["reasoning_effort"] = "low"
                base_llm.model_kwargs = extra
            _provider = LangchainProvider(chain=base_llm)
            logger.success(f"TruLens provider ready: {settings.active_llm_model}")
        except Exception as e:
            logger.warning(
                f"TruLens provider init failed: {e}. "
                f"TruLens scores will return 0.0"
            )
            _provider = None

    return _provider

def score_groundedness(answer: str, contexts: List[str]) -> float:
    """Chain-of-thought groundedness scoring against retrieved context."""
    provider = get_provider()
    if provider is None or not answer.strip() or not contexts:
        return 0.0

    context_text = "\n\n".join(contexts)

    try:
        result = provider.groundedness_measure_with_cot_reasons(
            source=context_text,
            statement=answer,
        )
        parsed = _parse_score(result)
        if parsed is not None:
            return parsed
        logger.warning(f"Groundedness CoT returned unparsed output: {result}")
    except Exception as e:
        logger.warning(f"Groundedness CoT scoring failed: {e}")

    if hasattr(provider, "groundedness"):
        try:
            fallback = _parse_score(
                provider.groundedness(source=context_text, statement=answer)
            )
            if fallback is not None:
                return fallback
        except Exception as e:
            logger.warning(f"Groundedness fallback failed: {e}")

    return 0.0

def score_relevance(query: str, answer: str) -> float:
    """Score answer relevance to the query independent of context."""
    provider = get_provider()
    if provider is None or not query.strip() or not answer.strip():
        return 0.0

    try:
        result = provider.relevance(prompt=query, response=answer)
        parsed = _parse_score(result)
        return parsed if parsed is not None else 0.0
    except Exception as e:
        logger.warning(f"Relevance scoring failed: {e}")
        return 0.0

def score_coherence(answer: str) -> float:
    """Score standalone coherence and logical flow of the answer."""
    provider = get_provider()
    if provider is None or not answer.strip():
        return 0.0

    try:
        result = provider.coherence(text=answer)
        parsed = _parse_score(result)
        return parsed if parsed is not None else 0.0
    except Exception as e:
        logger.warning(f"Coherence scoring failed: {e}")
        return 0.0

def evaluate_single(
    query: str,
    answer: str,
    contexts: List[str],
) -> Dict[str, float]:
    """Score a single QA triple across all three TruLens metrics."""
    if not answer.strip() or not contexts:
        logger.warning("TruLens single eval: empty answer or contexts")
        return _zero_scores()

    logger.debug(f"TruLens scoring | query='{query[:50]}...' contexts={len(contexts)}")

    start = time.time()
    scores = {
        TruLensMetrics.GROUNDEDNESS: score_groundedness(answer=answer, contexts=contexts),
        TruLensMetrics.RELEVANCE: score_relevance(query=query, answer=answer),
        TruLensMetrics.COHERENCE: score_coherence(answer=answer),
    }
    elapsed = time.time() - start

    logger.debug(f"TruLens scored | time={elapsed:.1f}s | scores={scores}")
    return scores

def evaluate_batch(results: List[Dict[str, Any]]) -> Dict[str, float]:
    """Score a batch of results and return per-metric averages."""
    if not results:
        logger.warning("TruLens batch eval: empty results list")
        return _zero_scores()

    logger.info(f"TruLens batch evaluation | n={len(results)}")

    all_scores: Dict[str, List[float]] = {metric: [] for metric in TruLensMetrics.ALL}

    for i, result in enumerate(results):
        query = result.get("query", "")
        answer = result.get("answer", "")
        contexts = result.get("contexts", [])

        if not answer.strip() or not contexts:
            logger.warning(f"TruLens: skipping result {i + 1} (empty answer or contexts)")
            continue

        try:
            scores = evaluate_single(query=query, answer=answer, contexts=contexts)
            for metric, score in scores.items():
                all_scores[metric].append(score)
        except Exception as e:
            logger.warning(f"TruLens: result {i + 1} scoring failed: {e}")
            continue

    averaged = {
        metric: round(sum(vals) / len(vals), 4) if vals else 0.0
        for metric, vals in all_scores.items()
    }

    logger.success(f"TruLens batch complete | n={len(results)} | scores={averaged}")
    return averaged

def evaluate_per_query(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Attach per-query TruLens scores to each result dict."""
    scored_results = []

    for i, result in enumerate(results):
        logger.info(
            f"TruLens per-query eval {i + 1}/{len(results)} | "
            f"query='{result.get('query', '')[:50]}...'"
        )
        try:
            scores = evaluate_single(
                query=result.get("query", ""),
                answer=result.get("answer", ""),
                contexts=result.get("contexts", []),
            )
        except Exception as e:
            logger.warning(f"TruLens per-query eval failed: {e}")
            scores = _zero_scores()

        result_copy = result.copy()
        result_copy["trulens_scores"] = scores
        scored_results.append(result_copy)

    return scored_results

def evaluate_strategies(
    strategy_results: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Dict[str, float]]:
    """Evaluate multiple strategies and return averaged scores keyed by strategy name."""
    strategy_scores = {}

    for strategy_name, results in strategy_results.items():
        logger.info(f"TruLens evaluating strategy: {strategy_name} | n={len(results)}")
        try:
            strategy_scores[strategy_name] = evaluate_batch(results=results)
        except Exception as e:
            logger.error(f"TruLens failed for strategy {strategy_name}: {e}")
            strategy_scores[strategy_name] = _zero_scores()

    logger.success(
        f"TruLens strategy comparison complete | strategies={list(strategy_scores.keys())}"
    )
    return strategy_scores

def _zero_scores() -> Dict[str, float]:
    """Zeroed scores for all TruLens metrics — returned on eval failure."""
    return {metric: 0.0 for metric in TruLensMetrics.ALL}

def get_trulens_leaderboard():
    """Pull TruLens leaderboard from the session DB."""
    try:
        return _get_tru_session().get_leaderboard()
    except Exception as e:
        logger.warning(f"Could not fetch TruLens leaderboard: {e}")
        return None

def get_trulens_records():
    """Pull all TruLens records from the session DB."""
    try:
        return _get_tru_session().get_records_and_feedback(app_names=[])
    except Exception as e:
        logger.warning(f"Could not fetch TruLens records: {e}")
        return None

def reset_trulens_db() -> None:
    """Wipe the TruLens SQLite DB."""
    try:
        _get_tru_session().reset_database()
        logger.success("TruLens database reset")
    except Exception as e:
        logger.warning(f"TruLens reset failed: {e}")

def get_metric_descriptions() -> Dict[str, str]:
    """Human-readable metric descriptions for the dashboard tooltip panel."""
    return {
        TruLensMetrics.GROUNDEDNESS: (
            "Measures if each claim in the answer is supported "
            "by the retrieved context using chain-of-thought reasoning. "
            "Range: 0.0 to 1.0"
        ),
        TruLensMetrics.RELEVANCE: (
            "Measures if the answer directly addresses the question. "
            "Range: 0.0 to 1.0"
        ),
        TruLensMetrics.COHERENCE: (
            "Measures logical flow, clarity, and completeness "
            "of the answer as a standalone piece of text. "
            "Range: 0.0 to 1.0"
        ),
    }
