import json
import uuid
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from loguru import logger

from configs.settings import get_settings, StrategyName, ChunkerName
from evaluation.stats import bootstrap_ci, paired_bootstrap_delta

settings = get_settings()

def make_query_result(
    query: str,
    answer: str,
    contexts: List[str],
    ground_truth: Optional[str],
    strategy: str,
    chunker: str,
    latency_ms: float,
    input_tokens: int,
    output_tokens: int,
    ragas_scores: Optional[Dict[str, float]] = None,
    trulens_scores: Optional[Dict[str, float]] = None,
    cost_usd: float = 0.0,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Canonical structure for a single evaluated query.
    Every storage, aggregation, and dashboard function downstream
    assumes this exact shape — don't add fields without updating those too.
    """
    return {
        "id": str(uuid.uuid4()),
        "run_id": run_id or str(uuid.uuid4()),
        "timestamp": datetime.utcnow().isoformat(),
        "query": query,
        "answer": answer,
        "contexts": contexts,
        "ground_truth": ground_truth,
        "strategy": strategy,
        "chunker": chunker,
        "latency_ms": round(latency_ms, 2),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "cost_usd": round(cost_usd, 6),
        "ragas_scores": ragas_scores or {},
        "trulens_scores": trulens_scores or {},
    }

def make_benchmark_run(
    run_id: str,
    strategies: List[str],
    chunkers: List[str],
    dataset_name: str,
    num_queries: int,
) -> Dict[str, Any]:
    """
    Metadata envelope for a benchmark run.
    Written at run start and updated in-place as status changes —
    the index always reflects the latest state.
    """
    return {
        "run_id": run_id,
        "timestamp": datetime.utcnow().isoformat(),
        "dataset_name": dataset_name,
        "strategies": strategies,
        "chunkers": chunkers,
        "num_queries": num_queries,
        "status": "running",
        "completed_at": None,
        "summary": {},
    }

def _results_dir() -> Path:
    path = Path(settings.results_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path

def _run_file(run_id: str) -> Path:
    return _results_dir() / f"run_{run_id}.json"

def _results_file(run_id: str) -> Path:

    return _results_dir() / f"results_{run_id}.jsonl"

def _index_file() -> Path:
    return _results_dir() / "index.json"

def save_run_metadata(run: Dict[str, Any]) -> None:
    """Persist run metadata and sync the index. Called at start and on status changes."""
    run_file = _run_file(run["run_id"])
    with open(run_file, "w", encoding="utf-8") as f:
        json.dump(run, f, indent=2)
    logger.debug(f"Run metadata saved: {run_file}")
    _update_index(run)

def load_run_metadata(run_id: str) -> Optional[Dict[str, Any]]:
    """Load a single run's metadata by ID."""
    run_file = _run_file(run_id)
    if not run_file.exists():
        logger.warning(f"Run not found: {run_id}")
        return None
    with open(run_file, "r", encoding="utf-8") as f:
        return json.load(f)

def complete_run(run_id: str, summary: Dict[str, Any]) -> None:
    """Stamp a run as completed and attach aggregated summary stats."""
    run = load_run_metadata(run_id)
    if run is None:
        logger.error(f"Cannot complete unknown run: {run_id}")
        return

    run["status"] = "completed"
    run["completed_at"] = datetime.utcnow().isoformat()
    run["summary"] = summary
    save_run_metadata(run)
    logger.success(f"Run {run_id} marked complete")

def fail_run(run_id: str, error: str) -> None:
    """Stamp a run as failed with the error message for dashboard display."""
    run = load_run_metadata(run_id)
    if run is None:
        return
    run["status"] = "failed"
    run["error"] = error
    run["completed_at"] = datetime.utcnow().isoformat()
    save_run_metadata(run)
    logger.error(f"Run {run_id} marked failed: {error}")

def append_query_result(result: Dict[str, Any]) -> None:
    """
    Stream a single result to disk without holding the full run in memory.
    JSONL lets us write incrementally and recover partial results if a run crashes.
    """
    run_id = result.get("run_id", "unknown")
    results_file = _results_file(run_id)

    with open(results_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")

    logger.debug(
        f"Result saved | run={run_id} "
        f"strategy={result.get('strategy')} "
        f"query={result.get('query', '')[:50]}..."
    )

def load_query_results(run_id: str) -> List[Dict[str, Any]]:
    """
    Read all results for a run from its JSONL file.
    Malformed lines are skipped with a warning — a single bad write
    shouldn't prevent the rest of the run from loading.
    """
    results_file = _results_file(run_id)

    if not results_file.exists():
        logger.warning(f"No results file for run: {run_id}")
        return []

    results = []
    with open(results_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    results.append(json.loads(line))
                except json.JSONDecodeError as e:
                    logger.warning(f"Skipping malformed result line: {e}")
                    continue

    logger.info(f"Loaded {len(results)} results for run {run_id}")
    return results

def load_all_results() -> List[Dict[str, Any]]:
    """
    Flatten results from all indexed runs into a single list.
    Used by the dashboard's historical comparison view.
    """
    index = load_index()
    all_results = []

    for run_meta in index:
        run_id = run_meta.get("run_id")
        if run_id:
            all_results.extend(load_query_results(run_id))

    logger.info(f"Loaded {len(all_results)} total results across all runs")
    return all_results

def _update_index(run: Dict[str, Any]) -> None:
    """
    Upsert a run into the index file and re-sort by timestamp descending.
    The index is the source of truth for the run list — individual run files
    are only read when their full metadata is needed.
    """
    index = load_index()

    existing_ids = {r["run_id"] for r in index}
    if run["run_id"] in existing_ids:
        index = [run if r["run_id"] == run["run_id"] else r for r in index]
    else:
        index.append(run)

    index.sort(key=lambda x: x.get("timestamp", ""), reverse=True)

    with open(_index_file(), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)

def load_index() -> List[Dict[str, Any]]:
    """Load the run index, returning an empty list if it doesn't exist yet."""
    index_file = _index_file()
    if not index_file.exists():
        return []
    try:
        with open(index_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        logger.warning(f"Could not load index: {e}")
        return []

def get_latest_run() -> Optional[Dict[str, Any]]:
    """Return the most recently completed run, or None if none exist."""
    index = load_index()
    completed = [r for r in index if r.get("status") == "completed"]
    return completed[0] if completed else None

def list_runs(limit: int = 20) -> List[Dict[str, Any]]:
    """Return the most recent runs for the dashboard run selector."""
    return load_index()[:limit]

def compute_run_summary(run_id: str) -> Dict[str, Any]:
    """
    Aggregate per-query results into mean metrics, 95% bootstrap confidence
    intervals, and paired significance deltas vs. naive_rag.
    """
    results = load_query_results(run_id)
    if not results:
        return {}

    groups: Dict[str, Dict[str, List[Dict]]] = {}
    for r in results:
        strategy = r.get("strategy", "unknown")
        chunker = r.get("chunker", "unknown")
        groups.setdefault(strategy, {}).setdefault(chunker, []).append(r)

    def _extract_sub(items: List[Dict], key: str, sub: str) -> List[float]:
        return [
            float(i.get(sub, {}).get(key))
            for i in items
            if i.get(sub, {}).get(key) is not None
        ]

    def _extract_top(items: List[Dict], key: str) -> List[float]:
        return [float(i.get(key)) for i in items if i.get(key) is not None]

    summary: Dict[str, Any] = {}
    for strategy, chunker_map in groups.items():
        summary[strategy] = {}
        for chunker, items in chunker_map.items():
            faith_vals = _extract_sub(items, "faithfulness", "ragas_scores")
            ans_rel_vals = _extract_sub(items, "answer_relevancy", "ragas_scores")
            ctx_prec_vals = _extract_sub(items, "context_precision", "ragas_scores")
            ctx_rec_vals = _extract_sub(items, "context_recall", "ragas_scores")
            ground_vals = _extract_sub(items, "groundedness", "trulens_scores")
            tru_rel_vals = _extract_sub(items, "relevance", "trulens_scores")
            coher_vals = _extract_sub(items, "coherence", "trulens_scores")
            lat_vals = _extract_top(items, "latency_ms")
            cost_vals = _extract_top(items, "cost_usd")

            def _mean(vals: List[float]) -> float:
                return round(sum(vals) / len(vals), 4) if vals else 0.0

            cis = {
                "faithfulness": bootstrap_ci(faith_vals),
                "answer_relevancy": bootstrap_ci(ans_rel_vals),
                "context_precision": bootstrap_ci(ctx_prec_vals),
                "context_recall": bootstrap_ci(ctx_rec_vals),
                "groundedness": bootstrap_ci(ground_vals),
                "relevance": bootstrap_ci(tru_rel_vals),
                "coherence": bootstrap_ci(coher_vals),
                "latency_ms": bootstrap_ci(lat_vals),
            }

            vs_naive: Dict[str, Any] = {}
            if strategy != StrategyName.NAIVE and StrategyName.NAIVE in groups:
                baseline_items = groups[StrategyName.NAIVE].get(chunker, [])
                if len(baseline_items) == len(items) and len(items) >= 2:
                    vs_naive = {
                        "faithfulness": paired_bootstrap_delta(
                            _extract_sub(baseline_items, "faithfulness", "ragas_scores"),
                            faith_vals,
                        ),
                        "groundedness": paired_bootstrap_delta(
                            _extract_sub(baseline_items, "groundedness", "trulens_scores"),
                            ground_vals,
                        ),
                    }

            summary[strategy][chunker] = {
                "avg_faithfulness": _mean(faith_vals),
                "avg_answer_relevancy": _mean(ans_rel_vals),
                "avg_context_precision": _mean(ctx_prec_vals),
                "avg_context_recall": _mean(ctx_rec_vals),
                "avg_groundedness": _mean(ground_vals),
                "avg_relevance": _mean(tru_rel_vals),
                "avg_coherence": _mean(coher_vals),
                "avg_latency_ms": _mean(lat_vals),
                "avg_cost_usd": _mean(cost_vals),
                "total_tokens": sum(i.get("total_tokens", 0) for i in items),
                "total_queries": len(items),
                "confidence_intervals": cis,
                "vs_naive": vs_naive,
            }

    return summary

def delete_run(run_id: str) -> bool:
    """
    Remove all artifacts for a run — metadata file, results file, and index entry.
    Non-atomic but acceptable for a local benchmarking tool.
    """
    try:
        for f in [_run_file(run_id), _results_file(run_id)]:
            if f.exists():
                f.unlink()
                logger.info(f"Deleted: {f}")

        index = load_index()
        index = [r for r in index if r.get("run_id") != run_id]
        with open(_index_file(), "w", encoding="utf-8") as f:
            json.dump(index, f, indent=2)

        logger.success(f"Run {run_id} deleted")
        return True

    except Exception as e:
        logger.error(f"Failed to delete run {run_id}: {e}")
        return False
