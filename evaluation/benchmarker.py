import uuid
import time
from typing import List, Dict, Any, Optional
from loguru import logger

from configs.settings import get_settings, StrategyName, ChunkerName
from retrieval import naive_rag, hybrid_rag, hyde_rag, cross_encoder_rag
from evaluation.ragas_eval import (
    evaluate_batch as ragas_evaluate_batch,
    evaluate_per_query as ragas_per_query,
)
from evaluation.trulens_eval import (
    evaluate_batch as trulens_evaluate_batch,
    evaluate_per_query as trulens_per_query,
)
from evaluation.cost_tracker import (
    annotate_results_with_costs,
    summarize_costs,
    summarize_costs_by_strategy,
    get_latency_summary,
)
from storage.results_store import (
    make_benchmark_run,
    make_query_result,
    save_run_metadata,
    append_query_result,
    complete_run,
    fail_run,
)

settings = get_settings()

STRATEGY_REGISTRY = {
    StrategyName.NAIVE: naive_rag,
    StrategyName.HYBRID: hybrid_rag,
    StrategyName.HYDE: hyde_rag,
    StrategyName.CROSS_ENCODER: cross_encoder_rag,
}

def get_strategy_module(strategy_name: str):
    """Resolve a strategy name to its pipeline module."""
    if strategy_name not in STRATEGY_REGISTRY:
        raise ValueError(
            f"Unknown strategy: '{strategy_name}'. "
            f"Available: {list(STRATEGY_REGISTRY.keys())}"
        )
    return STRATEGY_REGISTRY[strategy_name]

def run_strategy(
    strategy_name: str,
    chunker_name: str,
    queries: List[str],
    ground_truths: Optional[List[str]] = None,
    top_k: Optional[int] = None,
    run_id: Optional[str] = None,
    evaluate_ragas: bool = True,
    evaluate_trulens: bool = True,
    per_query_eval: bool = False,
) -> List[Dict[str, Any]]:
    """
    Run a single strategy against a query set and evaluate the results.

    per_query_eval=True gives per-result score granularity for the query
    inspector dashboard but is significantly slower — batch eval is the
    right default for large query sets.
    When run_id is provided, results are streamed to disk as they complete
    rather than held in memory until the full batch is done.
    """
    logger.info(
        f"Running strategy: {strategy_name} | "
        f"chunker: {chunker_name} | "
        f"queries: {len(queries)}"
    )

    pipeline = get_strategy_module(strategy_name)
    ground_truths = ground_truths or [None] * len(queries)

    logger.info(f"[{strategy_name}] Step 1/3: Running RAG pipeline...")
    start = time.time()

    raw_results = pipeline.run_batch(
        queries=queries,
        chunker_name=chunker_name,
        top_k=top_k,
        ground_truths=ground_truths,
        show_progress=True,
    )

    logger.success(
        f"[{strategy_name}] Pipeline complete | "
        f"time={time.time() - start:.1f}s | "
        f"results={len(raw_results)}"
    )

    results = annotate_results_with_costs(raw_results)

    if per_query_eval:
        logger.info(f"[{strategy_name}] Step 2/3: Per-query RAGAS evaluation...")
        if evaluate_ragas:
            results = ragas_per_query(results)

        logger.info(f"[{strategy_name}] Step 3/3: Per-query TruLens evaluation...")
        if evaluate_trulens:
            results = trulens_per_query(results)

    else:
        logger.info(f"[{strategy_name}] Step 2/3: Batch RAGAS evaluation...")
        if evaluate_ragas:
            ragas_scores = ragas_evaluate_batch(results)

            for r in results:
                r["ragas_scores"] = ragas_scores

        logger.info(f"[{strategy_name}] Step 3/3: Batch TruLens evaluation...")
        if evaluate_trulens:
            trulens_scores = trulens_evaluate_batch(results)
            for r in results:
                r["trulens_scores"] = trulens_scores

    if run_id:
        for result in results:
            query_result = make_query_result(
                query=result.get("query", ""),
                answer=result.get("answer", ""),
                contexts=result.get("contexts", []),
                ground_truth=result.get("ground_truth"),
                strategy=strategy_name,
                chunker=chunker_name,
                latency_ms=result.get("latency_ms", 0.0),
                input_tokens=result.get("input_tokens", 0),
                output_tokens=result.get("output_tokens", 0),
                ragas_scores=result.get("ragas_scores", {}),
                trulens_scores=result.get("trulens_scores", {}),
                cost_usd=result.get("cost_usd", 0.0),
                run_id=run_id,
            )
            append_query_result(query_result)

    logger.success(f"[{strategy_name}] Strategy complete | results={len(results)}")
    return results

def run_benchmark(
    queries: List[str],
    ground_truths: Optional[List[str]] = None,
    strategies: Optional[List[str]] = None,
    chunkers: Optional[List[str]] = None,
    top_k: Optional[int] = None,
    dataset_name: str = "custom",
    evaluate_ragas: bool = True,
    evaluate_trulens: bool = True,
    per_query_eval: bool = False,
) -> Dict[str, Any]:
    """
    Full benchmark across all strategy × chunker combinations.

    Each combination runs independently so a failure in one doesn't
    abort the others — partial results are still persisted and summarised.
    The run is marked failed only if the outer loop itself throws.
    """
    strategies = strategies or StrategyName.ALL
    chunkers = chunkers or ChunkerName.ALL
    ground_truths = ground_truths or [None] * len(queries)

    run_id = str(uuid.uuid4())[:8]
    total_combinations = len(strategies) * len(chunkers)

    logger.info(
        f"Starting benchmark run | "
        f"run_id={run_id} | "
        f"strategies={strategies} | "
        f"chunkers={chunkers} | "
        f"queries={len(queries)} | "
        f"combinations={total_combinations}"
    )

    run_meta = make_benchmark_run(
        run_id=run_id,
        strategies=strategies,
        chunkers=chunkers,
        dataset_name=dataset_name,
        num_queries=len(queries),
    )
    save_run_metadata(run_meta)

    all_results: Dict[str, Dict[str, List[Dict]]] = {}
    benchmark_start = time.time()
    combo_idx = 0

    try:
        for strategy_name in strategies:
            all_results[strategy_name] = {}

            for chunker_name in chunkers:
                combo_idx += 1
                logger.info(
                    f"Benchmark [{combo_idx}/{total_combinations}] | "
                    f"strategy={strategy_name} | "
                    f"chunker={chunker_name}"
                )

                try:
                    results = run_strategy(
                        strategy_name=strategy_name,
                        chunker_name=chunker_name,
                        queries=queries,
                        ground_truths=ground_truths,
                        top_k=top_k,
                        run_id=run_id,
                        evaluate_ragas=evaluate_ragas,
                        evaluate_trulens=evaluate_trulens,
                        per_query_eval=per_query_eval,
                    )
                    all_results[strategy_name][chunker_name] = results

                except Exception as e:
                    logger.error(f"Strategy {strategy_name}/{chunker_name} failed: {e}")
                    all_results[strategy_name][chunker_name] = []

        logger.info("Computing benchmark summaries...")
        summary = _compute_benchmark_summary(all_results=all_results, run_id=run_id)

        complete_run(run_id=run_id, summary=summary)

        total_time = time.time() - benchmark_start
        logger.success(f"Benchmark complete | run_id={run_id} | total_time={total_time:.1f}s")

        return {
            "run_id": run_id,
            "status": "completed",
            "total_time_s": round(total_time, 2),
            "num_queries": len(queries),
            "strategies": strategies,
            "chunkers": chunkers,
            "all_results": all_results,
            "summary": summary,
        }

    except Exception as e:
        logger.error(f"Benchmark run {run_id} failed: {e}")
        fail_run(run_id=run_id, error=str(e))

        return {
            "run_id": run_id,
            "status": "failed",
            "error": str(e),
            "all_results": all_results,
            "summary": {},
        }

def run_quick_benchmark(
    queries: List[str],
    strategy_name: str,
    chunker_name: str = ChunkerName.RECURSIVE,
    ground_truths: Optional[List[str]] = None,
    top_k: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Single strategy/chunker benchmark for fast iteration from the dashboard.
    Uses per_query_eval=True so the query inspector gets individual scores.
    """
    logger.info(
        f"Quick benchmark | "
        f"strategy={strategy_name} | "
        f"chunker={chunker_name} | "
        f"queries={len(queries)}"
    )

    run_id = str(uuid.uuid4())[:8]
    save_run_metadata(make_benchmark_run(
        run_id=run_id,
        strategies=[strategy_name],
        chunkers=[chunker_name],
        dataset_name="quick_benchmark",
        num_queries=len(queries),
    ))

    try:
        results = run_strategy(
            strategy_name=strategy_name,
            chunker_name=chunker_name,
            queries=queries,
            ground_truths=ground_truths,
            top_k=top_k,
            run_id=run_id,
            evaluate_ragas=True,
            evaluate_trulens=True,
            per_query_eval=True,
        )

        summary = summarize_costs(results)
        complete_run(run_id=run_id, summary=summary)

        return {
            "run_id": run_id,
            "status": "completed",
            "strategy": strategy_name,
            "chunker": chunker_name,
            "results": results,
            "summary": summary,
        }

    except Exception as e:
        logger.error(f"Quick benchmark failed: {e}")
        fail_run(run_id=run_id, error=str(e))
        return {"run_id": run_id, "status": "failed", "error": str(e)}

def build_comparison_table(
    all_results: Dict[str, Dict[str, List[Dict]]],
) -> List[Dict[str, Any]]:
    """
    Flatten the nested results dict into one row per (strategy, chunker) combo.
    This is what the dashboard results table binds to directly.
    """
    rows = []

    for strategy_name, chunker_map in all_results.items():
        for chunker_name, results in chunker_map.items():
            if not results:
                continue

            cost_summary = summarize_costs(results)
            latency_summary = get_latency_summary(results)
            ragas_scores = _average_scores(results, "ragas_scores")
            trulens_scores = _average_scores(results, "trulens_scores")

            rows.append({
                "strategy": strategy_name,
                "chunker": chunker_name,
                "num_queries": len(results),
                "faithfulness": ragas_scores.get("faithfulness", 0.0),
                "answer_relevancy": ragas_scores.get("answer_relevancy", 0.0),
                "context_precision": ragas_scores.get("context_precision", 0.0),
                "context_recall": ragas_scores.get("context_recall", 0.0),
                "groundedness": trulens_scores.get("groundedness", 0.0),
                "relevance": trulens_scores.get("relevance", 0.0),
                "coherence": trulens_scores.get("coherence", 0.0),
                "avg_latency_ms": cost_summary.get("avg_latency_ms", 0.0),
                "p95_latency_ms": latency_summary.get("total", {}).get("p95", 0.0),
                "avg_tokens": cost_summary.get("avg_total_tokens", 0.0),
                "total_cost_usd": cost_summary.get("total_cost_usd", 0.0),
            })

    return rows

def build_metric_comparison(
    all_results: Dict[str, Dict[str, List[Dict]]],
    metric: str,
    score_key: str,
) -> Dict[str, Any]:
    """
    Aggregate a single metric across all chunkers per strategy.
    Dashboard chart builders call this per-metric rather than consuming
    the full comparison table.
    """
    comparison = {}

    for strategy_name, chunker_map in all_results.items():
        strategy_scores = []
        for results in chunker_map.values():
            if not results:
                continue
            val = _average_scores(results, score_key).get(metric, 0.0)
            strategy_scores.append(val)

        if strategy_scores:
            comparison[strategy_name] = round(
                sum(strategy_scores) / len(strategy_scores), 4
            )

    return comparison

def get_sample_dataset() -> Dict[str, List[str]]:
    """
    Minimal evaluation dataset for smoke-testing a fresh deployment.
    Covers common ML/NLP concepts that any technical document set should handle.
    """
    queries = [
        "What are the main advantages of transformer architecture?",
        "How does attention mechanism work in neural networks?",
        "What is the difference between supervised and unsupervised learning?",
        "Explain the concept of gradient descent optimization.",
        "What are embeddings and how are they used in NLP?",
        "How does retrieval augmented generation improve LLM responses?",
        "What is the role of tokenization in language models?",
        "Explain the difference between precision and recall.",
        "What are the key components of a RAG pipeline?",
        "How does fine-tuning differ from in-context learning?",
    ]

    ground_truths = [
        "Transformer architecture advantages include parallelization, "
        "attention mechanism for long-range dependencies, and scalability.",
        "Attention mechanism computes weighted sum of values based on "
        "query-key similarity scores, allowing the model to focus on "
        "relevant parts of the input.",
        "Supervised learning uses labeled data to train models, while "
        "unsupervised learning finds patterns in unlabeled data.",
        "Gradient descent iteratively updates model parameters in the "
        "direction that minimizes the loss function.",
        "Embeddings are dense vector representations of tokens or documents "
        "that capture semantic meaning in a continuous vector space.",
        "RAG improves LLM responses by retrieving relevant external documents "
        "and using them as context, reducing hallucinations.",
        "Tokenization splits text into subword units called tokens that "
        "language models can process as numerical inputs.",
        "Precision measures the fraction of retrieved items that are relevant, "
        "recall measures the fraction of relevant items that are retrieved.",
        "A RAG pipeline consists of a document store, an embedding model, "
        "a retriever, and a language model for generation.",
        "Fine-tuning updates model weights on task-specific data, while "
        "in-context learning provides examples in the prompt without "
        "updating weights.",
    ]

    return {"queries": queries, "ground_truths": ground_truths}

def _compute_benchmark_summary(
    all_results: Dict[str, Dict[str, List[Dict]]],
    run_id: str,
) -> Dict[str, Any]:
    """
    Aggregate summary for a completed run: comparison table, best-per-metric,
    and cost breakdowns. Called once after all strategy/chunker combos finish.
    """
    flat_results = [
        r
        for chunker_map in all_results.values()
        for results in chunker_map.values()
        for r in results
    ]

    comparison_table = build_comparison_table(all_results)

    metrics_to_check = [
        ("faithfulness", "ragas_scores"),
        ("answer_relevancy", "ragas_scores"),
        ("context_precision", "ragas_scores"),
        ("context_recall", "ragas_scores"),
        ("groundedness", "trulens_scores"),
        ("relevance", "trulens_scores"),
        ("coherence", "trulens_scores"),
    ]

    best_per_metric = {}
    for metric, score_key in metrics_to_check:
        comparison = build_metric_comparison(all_results, metric, score_key)
        if comparison:
            best_strategy = max(comparison, key=comparison.get)
            best_per_metric[metric] = {
                "strategy": best_strategy,
                "score": comparison[best_strategy],
            }

    per_strategy_costs = summarize_costs_by_strategy({
        strategy: [
            r
            for chunker_results in chunker_map.values()
            for r in chunker_results
        ]
        for strategy, chunker_map in all_results.items()
    })

    return {
        "run_id": run_id,
        "total_results": len(flat_results),
        "comparison_table": comparison_table,
        "best_per_metric": best_per_metric,
        "overall_cost": summarize_costs(flat_results),
        "per_strategy_costs": per_strategy_costs,
    }

def _average_scores(
    results: List[Dict[str, Any]],
    score_key: str,
) -> Dict[str, float]:
    """
    Average a score sub-dict across all results in a batch.
    Missing keys are treated as 0.0 rather than excluded,
    so the output always has the same keys regardless of partial failures.
    """
    if not results:
        return {}

    all_keys: set = set()
    for r in results:
        all_keys.update(r.get(score_key, {}).keys())

    averaged = {}
    for key in all_keys:
        vals = [
            r.get(score_key, {}).get(key, 0.0)
            for r in results
            if r.get(score_key, {}).get(key) is not None
        ]
        averaged[key] = round(sum(vals) / len(vals), 4) if vals else 0.0

    return averaged
