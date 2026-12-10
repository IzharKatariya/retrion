import time
from typing import List, Dict, Any, Optional, Tuple
from loguru import logger

from configs.settings import get_settings, CostConfig

GROQ_MODEL_RATES: Dict[str, Tuple[float, float]] = {
    "openai/gpt-oss-20b": (0.17 / 1_000_000, 0.36 / 1_000_000),
    "openai/gpt-oss-120b": (0.33 / 1_000_000, 0.71 / 1_000_000),
    "llama-3.3-70b-versatile": (0.59 / 1_000_000, 0.79 / 1_000_000),
    "llama-3.1-8b-instant": (0.05 / 1_000_000, 0.08 / 1_000_000),
}
DEFAULT_GROQ_RATE: Tuple[float, float] = (0.17 / 1_000_000, 0.36 / 1_000_000)

def get_active_pricing(
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve active LLM pricing based on configured provider and model."""
    current = get_settings()
    active_provider = (provider or getattr(current, "llm_provider", "ollama")).lower()

    if active_provider == "groq":
        active_model = model or getattr(current, "groq_model", "openai/gpt-oss-20b")
        in_rate, out_rate = GROQ_MODEL_RATES.get(active_model, DEFAULT_GROQ_RATE)
        return {
            "provider": "groq",
            "model": active_model,
            "input_rate": in_rate,
            "output_rate": out_rate,
            "embedding_rate": CostConfig.EMBEDDING_COST_PER_TOKEN,
            "is_local": False,
        }

    active_model = model or getattr(current, "ollama_model", "llama3.1")
    return {
        "provider": "ollama",
        "model": active_model,
        "input_rate": CostConfig.INPUT_COST_PER_TOKEN,
        "output_rate": CostConfig.OUTPUT_COST_PER_TOKEN,
        "embedding_rate": CostConfig.EMBEDDING_COST_PER_TOKEN,
        "is_local": True,
    }

def estimate_tokens_from_text(text: str) -> int:
    """~4 chars/token is accurate enough for relative benchmarking comparisons."""
    if not text:
        return 0
    return max(1, len(text) // 4)

def estimate_tokens_from_texts(texts: List[str]) -> int:
    return sum(estimate_tokens_from_text(t) for t in texts)

def count_context_tokens(contexts: List[str]) -> int:
    return estimate_tokens_from_texts(contexts)

def count_prompt_tokens(
    query: str,
    contexts: List[str],
    prompt_template_overhead: int = 80,
) -> int:
    """Estimate full prompt token count including template overhead."""
    return (
        estimate_tokens_from_text(query)
        + count_context_tokens(contexts)
        + prompt_template_overhead
    )

def calculate_cost(
    input_tokens: int,
    output_tokens: int,
    embedding_tokens: int = 0,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute per-query cost using active provider pricing (Ollama=$0, Groq=published rates)."""
    pricing = get_active_pricing(provider=provider, model=model)

    input_cost = input_tokens * pricing["input_rate"]
    output_cost = output_tokens * pricing["output_rate"]
    embedding_cost = embedding_tokens * pricing["embedding_rate"]
    total_cost = input_cost + output_cost + embedding_cost

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "embedding_tokens": embedding_tokens,
        "total_tokens": input_tokens + output_tokens,
        "input_cost_usd": round(input_cost, 6),
        "output_cost_usd": round(output_cost, 6),
        "embedding_cost_usd": round(embedding_cost, 6),
        "total_cost_usd": round(total_cost, 6),
        "currency": CostConfig.CURRENCY,
        "model": pricing["model"],
        "is_local": pricing["is_local"],
    }

def calculate_cost_for_result(
    result: Dict[str, Any],
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Pull token counts from a pipeline result dict and compute cost."""
    return calculate_cost(
        input_tokens=result.get("input_tokens", 0),
        output_tokens=result.get("output_tokens", 0),
        embedding_tokens=0,
        provider=provider,
        model=model,
    )

def track_latency(func):
    """Decorator that attaches latency_ms to the returned dict."""
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed_ms = (time.time() - start) * 1000
        if isinstance(result, dict):
            result["latency_ms"] = round(elapsed_ms, 2)
        return result
    return wrapper

class LatencyTimer:
    """Context manager for precise latency measurement."""

    def __init__(self):
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self.elapsed_ms: float = 0.0

    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, *args):
        self.end_time = time.time()
        self.elapsed_ms = round((self.end_time - self.start_time) * 1000, 2)

def summarize_costs(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate token, cost, and latency stats across a batch of results."""
    if not results:
        return _empty_summary()

    pricing = get_active_pricing()
    total_input_tokens = sum(r.get("input_tokens", 0) for r in results)
    total_output_tokens = sum(r.get("output_tokens", 0) for r in results)
    total_tokens = total_input_tokens + total_output_tokens
    total_cost = sum(
        r.get("cost_usd")
        if r.get("cost_usd") is not None
        else calculate_cost_for_result(r)["total_cost_usd"]
        for r in results
    )

    latencies = [r.get("latency_ms", 0.0) for r in results if r.get("latency_ms", 0.0) > 0]

    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    min_latency = round(min(latencies), 2) if latencies else 0.0
    max_latency = round(max(latencies), 2) if latencies else 0.0

    n = len(results)

    return {
        "num_queries": n,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_tokens": total_tokens,
        "avg_input_tokens": round(total_input_tokens / n, 1),
        "avg_output_tokens": round(total_output_tokens / n, 1),
        "avg_total_tokens": round(total_tokens / n, 1),
        "total_cost_usd": round(total_cost, 6),
        "avg_cost_usd": round(total_cost / n, 6),
        "avg_latency_ms": avg_latency,
        "min_latency_ms": min_latency,
        "max_latency_ms": max_latency,
        "is_local": pricing["is_local"],
        "currency": CostConfig.CURRENCY,
    }

def summarize_costs_by_strategy(
    strategy_results: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Dict[str, Any]]:
    """Compute cost and performance summaries per strategy in one pass."""
    summaries = {}
    for strategy_name, results in strategy_results.items():
        logger.info(f"Cost summary | strategy={strategy_name} n={len(results)}")
        summaries[strategy_name] = summarize_costs(results)
    return summaries

def compare_token_efficiency(
    strategy_summaries: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Rank strategies by average token consumption ascending."""
    rows = [
        {
            "strategy": name,
            "avg_total_tokens": summary.get("avg_total_tokens", 0),
            "avg_latency_ms": summary.get("avg_latency_ms", 0),
            "total_tokens": summary.get("total_tokens", 0),
            "num_queries": summary.get("num_queries", 0),
        }
        for name, summary in strategy_summaries.items()
    ]
    rows.sort(key=lambda x: x["avg_total_tokens"])
    return rows

def annotate_results_with_costs(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Attach cost_breakdown and cost_usd to each result dict (returns copies)."""
    annotated = []
    for result in results:
        result_copy = result.copy()
        result_copy["cost_breakdown"] = calculate_cost_for_result(result)
        result_copy["cost_usd"] = result_copy["cost_breakdown"]["total_cost_usd"]
        annotated.append(result_copy)
    return annotated

def calculate_hyde_cost(
    result: Dict[str, Any],
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Break HyDE's token cost into hypothetical generation vs. final answer generation."""
    current = get_settings()
    metadata = result.get("metadata", {})

    hyp_input = metadata.get("hyp_input_tokens", 0)
    hyp_output = metadata.get("hyp_output_tokens", 0)
    final_input = max(0, result.get("input_tokens", 0) - hyp_input)
    final_output = max(0, result.get("output_tokens", 0) - hyp_output)

    hyp_cost = calculate_cost(hyp_input, hyp_output, provider=provider, model=model)["total_cost_usd"]
    final_cost = calculate_cost(final_input, final_output, provider=provider, model=model)["total_cost_usd"]

    return {
        "hypothetical_generation": {
            "input_tokens": hyp_input,
            "output_tokens": hyp_output,
            "cost_usd": hyp_cost,
        },
        "final_answer_generation": {
            "input_tokens": final_input,
            "output_tokens": final_output,
            "cost_usd": final_cost,
        },
        "total_input_tokens": result.get("input_tokens", 0),
        "total_output_tokens": result.get("output_tokens", 0),
        "total_cost_usd": round(hyp_cost + final_cost, 6),
        "num_hypothetical_docs": metadata.get("num_hypothetical", current.hyde_num_hypothetical),
    }

def get_latency_breakdown(result: Dict[str, Any]) -> Dict[str, Any]:
    """Extract per-stage latency from a pipeline result into a flat dict."""
    strategy = result.get("strategy", "unknown")

    breakdown: Dict[str, Any] = {
        "total_ms": result.get("latency_ms", 0.0),
        "retrieval_ms": result.get("retrieval_latency_ms", 0.0),
        "generation_ms": result.get("generation_latency_ms", 0.0),
        "strategy": strategy,
    }

    if strategy == "hybrid_rag":
        sub = result.get("retrieval_latency_breakdown", {})
        breakdown.update({
            "bm25_ms": sub.get("bm25_ms", 0.0),
            "dense_ms": sub.get("dense_ms", 0.0),
            "rrf_ms": sub.get("rrf_ms", 0.0),
            "mmr_ms": sub.get("mmr_ms", 0.0),
        })

    elif strategy == "hyde_rag":
        meta = result.get("metadata", {})
        breakdown.update({
            "hyp_generation_ms": meta.get("hyp_generation_latency_ms", 0.0),
            "embed_ms": meta.get("embed_latency_ms", 0.0),
            "search_ms": meta.get("search_latency_ms", 0.0),
        })

    elif strategy == "cross_encoder_rag":
        meta = result.get("metadata", {})
        breakdown.update({
            "biencoder_ms": meta.get("biencoder_latency_ms", 0.0),
            "rerank_ms": meta.get("rerank_latency_ms", 0.0),
        })

    return breakdown

def get_latency_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute mean/min/max/p95 latency across a batch."""
    if not results:
        return {}

    def stats(vals: List[float]) -> Dict[str, float]:
        if not vals:
            return {"mean": 0.0, "min": 0.0, "max": 0.0, "p95": 0.0}
        sorted_vals = sorted(vals)
        p95_idx = min(len(sorted_vals) - 1, int(len(sorted_vals) * 0.95))
        return {
            "mean": round(sum(vals) / len(vals), 2),
            "min": round(min(vals), 2),
            "max": round(max(vals), 2),
            "p95": round(sorted_vals[p95_idx], 2),
        }

    return {
        "total": stats([r.get("latency_ms", 0.0) for r in results]),
        "retrieval": stats([r.get("retrieval_latency_ms", 0.0) for r in results]),
        "generation": stats([r.get("generation_latency_ms", 0.0) for r in results]),
        "num_queries": len(results),
    }

def _empty_summary() -> Dict[str, Any]:
    pricing = get_active_pricing()
    return {
        "num_queries": 0,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_tokens": 0,
        "avg_input_tokens": 0.0,
        "avg_output_tokens": 0.0,
        "avg_total_tokens": 0.0,
        "total_cost_usd": 0.0,
        "avg_cost_usd": 0.0,
        "avg_latency_ms": 0.0,
        "min_latency_ms": 0.0,
        "max_latency_ms": 0.0,
        "is_local": pricing["is_local"],
        "currency": CostConfig.CURRENCY,
    }

def format_tokens_human(tokens: int) -> str:
    """Format token counts for dashboard display (1234 -> '1.2K tokens')."""
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.1f}M tokens"
    elif tokens >= 1_000:
        return f"{tokens / 1_000:.1f}K tokens"
    return f"{tokens} tokens"

def format_latency_human(latency_ms: float) -> str:
    """Format latency for dashboard display (1500.0 -> '1.5s')."""
    if latency_ms >= 1000:
        return f"{latency_ms / 1000:.1f}s"
    return f"{latency_ms:.0f}ms"
