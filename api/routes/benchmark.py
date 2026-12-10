import time
import asyncio
import uuid
from typing import List, Optional
from loguru import logger

from fastapi import APIRouter, HTTPException, BackgroundTasks, Request, Response
from api.limiter import limiter
from fastapi.responses import JSONResponse

from api.schemas import (
    BenchmarkRequest,
    BenchmarkResponse,
    BenchmarkResultsResponse,
    RunListResponse,
    RunSummary,
    RunStatusEnum,
    SampleDatasetResponse,
)
from configs.settings import get_settings, StrategyName, ChunkerName
from evaluation.benchmarker import (
    run_benchmark,
    run_quick_benchmark,
    get_sample_dataset,
)
from storage.results_store import (
    load_run_metadata,
    load_query_results,
    list_runs,
    get_latest_run,
    delete_run,
    compute_run_summary,
)

settings = get_settings()
router = APIRouter(prefix="/benchmark", tags=["Benchmark"])

_active_runs: dict = {}

@router.post(
    "/run",
    response_model=BenchmarkResponse,
    summary="Run a full benchmark",
    description=(
        "Starts a benchmark run across selected RAG strategies "
        "and chunkers. Returns immediately with a run_id. "
        "Poll GET /benchmark/status/{run_id} for progress."
    ),
)
@limiter.limit("5/minute")
async def start_benchmark(request: Request, payload: BenchmarkRequest, background_tasks: BackgroundTasks):
    """Launch a benchmark as a background task and return immediately."""
    strategies = (
        [s.value for s in payload.strategies] if payload.strategies else StrategyName.ALL
    )
    chunkers = (
        [c.value for c in payload.chunkers] if payload.chunkers else ChunkerName.ALL
    )

    if payload.use_sample_dataset:
        sample = get_sample_dataset()
        queries = sample["queries"]
        ground_truths = sample["ground_truths"]
        logger.info("Using built-in sample dataset")
    else:
        queries = payload.queries
        ground_truths = payload.ground_truths

    total_combinations = len(strategies) * len(chunkers)
    preview_run_id = str(uuid.uuid4())[:8]
    _active_runs[preview_run_id] = "starting"

    logger.info(
        f"Benchmark request | "
        f"queries={len(queries)} | "
        f"strategies={strategies} | "
        f"chunkers={chunkers} | "
        f"combinations={total_combinations}"
    )

    background_tasks.add_task(
        _run_benchmark_background,
        preview_run_id=preview_run_id,
        queries=queries,
        ground_truths=ground_truths,
        strategies=strategies,
        chunkers=chunkers,
        top_k=payload.top_k,
        dataset_name=payload.dataset_name,
        evaluate_ragas=payload.evaluate_ragas,
        evaluate_trulens=payload.evaluate_trulens,
        per_query_eval=payload.per_query_eval,
    )

    return BenchmarkResponse(
        run_id=preview_run_id,
        status=RunStatusEnum.RUNNING,
        message=(
            f"Benchmark started with {len(queries)} queries across "
            f"{total_combinations} strategy/chunker combinations. "
            f"Poll GET /benchmark/status/{preview_run_id} for progress."
        ),
        num_queries=len(queries),
        strategies=strategies,
        chunkers=chunkers,
        total_combinations=total_combinations,
    )

async def _run_benchmark_background(
    preview_run_id: str,
    queries: List[str],
    ground_truths: Optional[List[str]],
    strategies: List[str],
    chunkers: List[str],
    top_k: Optional[int],
    dataset_name: str,
    evaluate_ragas: bool,
    evaluate_trulens: bool,
    per_query_eval: bool,
):
    """Background coroutine wrapping the synchronous benchmark runner."""
    _active_runs[preview_run_id] = "running"

    try:
        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: run_benchmark(
                queries=queries,
                ground_truths=ground_truths,
                strategies=strategies,
                chunkers=chunkers,
                top_k=top_k,
                dataset_name=dataset_name,
                evaluate_ragas=evaluate_ragas,
                evaluate_trulens=evaluate_trulens,
                per_query_eval=per_query_eval,
            ),
        )

        actual_run_id = result.get("run_id", preview_run_id)
        _active_runs[preview_run_id] = {
            "status": result.get("status", "completed"),
            "actual_run_id": actual_run_id,
        }
        logger.success(
            f"Background benchmark complete | "
            f"preview_id={preview_run_id} | "
            f"actual_id={actual_run_id}"
        )

    except Exception as e:
        logger.error(f"Background benchmark failed | preview_id={preview_run_id} | error={e}")
        _active_runs[preview_run_id] = {"status": "failed", "error": str(e)}

@router.post(
    "/run-sync",
    response_model=BenchmarkResponse,
    summary="Run a synchronous benchmark (blocking)",
    description=(
        "Runs the benchmark synchronously and returns full results "
        "when complete. Only use for small query sets (<=5 queries). "
        "For larger benchmarks use POST /benchmark/run."
    ),
)
@limiter.limit("5/minute")
async def run_benchmark_sync(request: Request, payload: BenchmarkRequest):
    """Blocking benchmark for small interactive tests."""
    strategies = (
        [s.value for s in payload.strategies] if payload.strategies else StrategyName.ALL
    )
    chunkers = (
        [c.value for c in payload.chunkers] if payload.chunkers else ChunkerName.ALL
    )

    if payload.use_sample_dataset:
        sample = get_sample_dataset()
        queries = sample["queries"]
        ground_truths = sample["ground_truths"]
    else:
        queries = payload.queries
        ground_truths = payload.ground_truths

    total_combinations = len(strategies) * len(chunkers)

    if len(queries) * total_combinations > 20:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Synchronous benchmark too large: "
                f"{len(queries)} queries × "
                f"{total_combinations} combinations = "
                f"{len(queries) * total_combinations} total runs. "
                f"Use POST /benchmark/run for large benchmarks."
            ),
        )

    start = time.time()
    logger.info(
        f"Sync benchmark | "
        f"queries={len(queries)} | "
        f"strategies={strategies} | "
        f"chunkers={chunkers}"
    )

    try:
        result = run_benchmark(
            queries=queries,
            ground_truths=ground_truths,
            strategies=strategies,
            chunkers=chunkers,
            top_k=payload.top_k,
            dataset_name=payload.dataset_name,
            evaluate_ragas=payload.evaluate_ragas,
            evaluate_trulens=payload.evaluate_trulens,
            per_query_eval=payload.per_query_eval,
        )

        elapsed = round(time.time() - start, 2)

        return BenchmarkResponse(
            run_id=result["run_id"],
            status=RunStatusEnum.COMPLETED,
            message=f"Benchmark complete in {elapsed}s.",
            num_queries=len(queries),
            strategies=strategies,
            chunkers=chunkers,
            total_combinations=total_combinations,
            elapsed_seconds=elapsed,
            summary=result.get("summary", {}),
        )

    except Exception as e:
        logger.error(f"Sync benchmark failed: {e}")
        raise HTTPException(status_code=500, detail=f"Benchmark failed: {str(e)}")

@router.get(
    "/status/{run_id}",
    summary="Poll benchmark run status",
    description="Check the status of a background benchmark run.",
)
async def get_benchmark_status(run_id: str):
    """Poll status for a background run."""
    if run_id in _active_runs:
        status_info = _active_runs[run_id]

        if isinstance(status_info, str):
            return JSONResponse(content={
                "run_id": run_id,
                "status": status_info,
                "message": f"Benchmark is {status_info}...",
            })

        if isinstance(status_info, dict):
            actual_run_id = status_info.get("actual_run_id", run_id)
            return JSONResponse(content={
                "run_id": run_id,
                "actual_run_id": actual_run_id,
                "status": status_info.get("status"),
                "error": status_info.get("error"),
                "message": (
                    f"Benchmark {status_info.get('status')}. "
                    f"Fetch results with actual_run_id: {actual_run_id}"
                ),
            })

    run_meta = load_run_metadata(run_id)
    if run_meta:
        return JSONResponse(content={
            "run_id": run_id,
            "status": run_meta.get("status"),
            "dataset_name": run_meta.get("dataset_name"),
            "num_queries": run_meta.get("num_queries"),
            "timestamp": run_meta.get("timestamp"),
            "completed_at": run_meta.get("completed_at"),
        })

    raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

@router.get(
    "/results/{run_id}",
    response_model=BenchmarkResultsResponse,
    summary="Get benchmark results",
    description="Fetch complete results for a finished benchmark run.",
)
async def get_benchmark_results(run_id: str):
    """Return full results including comparison table for a completed run."""
    run_meta = load_run_metadata(run_id)
    if not run_meta:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    if run_meta.get("status") == "running":
        raise HTTPException(
            status_code=202,
            detail=f"Run '{run_id}' is still running. Poll GET /benchmark/status/{run_id}.",
        )

    if run_meta.get("status") == "failed":
        raise HTTPException(
            status_code=500,
            detail=f"Run '{run_id}' failed: {run_meta.get('error', 'unknown error')}",
        )

    summary = run_meta.get("summary", {}) or compute_run_summary(run_id)

    return BenchmarkResultsResponse(
        run_id=run_id,
        status=RunStatusEnum(run_meta.get("status", "completed")),
        dataset_name=run_meta.get("dataset_name", "unknown"),
        num_queries=run_meta.get("num_queries", 0),
        strategies=run_meta.get("strategies", []),
        chunkers=run_meta.get("chunkers", []),
        timestamp=run_meta.get("timestamp", ""),
        completed_at=run_meta.get("completed_at"),
        summary=summary,
        comparison_table=summary.get("comparison_table", []),
    )

@router.get(
    "/results/{run_id}/queries",
    summary="Get per-query results",
    description=(
        "Fetch individual query results for a benchmark run. "
        "Optionally filter by strategy or chunker."
    ),
)
async def get_query_results(
    run_id: str,
    strategy: Optional[str] = None,
    chunker: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
):
    """Paginated per-query results for the query inspector dashboard page."""
    run_meta = load_run_metadata(run_id)
    if not run_meta:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    results = load_query_results(run_id)

    if strategy:
        results = [r for r in results if r.get("strategy") == strategy]
    if chunker:
        results = [r for r in results if r.get("chunker") == chunker]

    total = len(results)
    paginated = results[offset: offset + limit]

    return JSONResponse(content={
        "run_id": run_id,
        "total": total,
        "limit": limit,
        "offset": offset,
        "strategy_filter": strategy,
        "chunker_filter": chunker,
        "results": paginated,
    })

@router.get(
    "/runs",
    response_model=RunListResponse,
    summary="List all benchmark runs",
    description="Returns a paginated list of all benchmark runs.",
)
async def list_benchmark_runs(limit: int = 20):
    """List recent runs for the dashboard run selector."""
    runs = list_runs(limit=limit)

    run_summaries = []
    for run in runs:
        try:
            run_summaries.append(RunSummary(
                run_id=run["run_id"],
                status=RunStatusEnum(run.get("status", "completed")),
                dataset_name=run.get("dataset_name", "unknown"),
                num_queries=run.get("num_queries", 0),
                strategies=run.get("strategies", []),
                chunkers=run.get("chunkers", []),
                timestamp=run.get("timestamp", ""),
                completed_at=run.get("completed_at"),
            ))
        except Exception as e:
            logger.warning(f"Skipping malformed run entry: {e}")
            continue

    return RunListResponse(runs=run_summaries, total=len(run_summaries))

@router.get(
    "/latest",
    summary="Get the latest completed benchmark run",
    description="Returns metadata for the most recent completed run.",
)
async def get_latest_benchmark():
    """Shortcut for the dashboard to auto-load the most recent run."""
    latest = get_latest_run()
    if not latest:
        return Response(status_code=204)
    return JSONResponse(content=latest)

@router.delete(
    "/runs/{run_id}",
    summary="Delete a benchmark run",
    description="Permanently delete a benchmark run and its results.",
)
async def delete_benchmark_run(run_id: str):
    """Delete all artifacts for a run and remove it from the active runs dict."""
    run_meta = load_run_metadata(run_id)
    if not run_meta:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    if not delete_run(run_id):
        raise HTTPException(status_code=500, detail=f"Failed to delete run '{run_id}'.")

    _active_runs.pop(run_id, None)

    return JSONResponse(content={"status": "success", "message": f"Run '{run_id}' deleted."})

@router.get(
    "/sample-dataset",
    response_model=SampleDatasetResponse,
    summary="Get sample evaluation dataset",
    description=(
        "Returns the built-in sample dataset of 10 ML/RAG "
        "questions with ground truth answers."
    ),
)
async def get_sample_evaluation_dataset():
    """Return the built-in sample dataset for smoke-testing without custom documents."""
    sample = get_sample_dataset()
    return SampleDatasetResponse(
        queries=sample["queries"],
        ground_truths=sample["ground_truths"],
        num_queries=len(sample["queries"]),
        description=(
            "Built-in sample dataset with 10 ML/RAG questions "
            "and reference answers. Best used with ML/AI documents "
            "in the raw data directory."
        ),
    )

@router.post(
    "/quick",
    summary="Run a quick single-strategy benchmark",
    description=(
        "Runs a quick benchmark for one strategy + chunker combo. "
        "Returns full per-query results synchronously."
    ),
)
@limiter.limit("10/minute")
async def quick_benchmark(
    request: Request,
    queries: List[str],
    strategy: str = StrategyName.NAIVE,
    chunker: str = ChunkerName.RECURSIVE,
    ground_truths: Optional[List[str]] = None,
    top_k: Optional[int] = None,
):
    """Single strategy/chunker benchmark for rapid dashboard iteration."""
    if strategy not in StrategyName.ALL:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown strategy: '{strategy}'. Available: {StrategyName.ALL}",
        )
    if chunker not in ChunkerName.ALL:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown chunker: '{chunker}'. Available: {ChunkerName.ALL}",
        )
    if not queries:
        raise HTTPException(status_code=422, detail="At least one query is required.")

    try:
        result = run_quick_benchmark(
            queries=queries,
            strategy_name=strategy,
            chunker_name=chunker,
            ground_truths=ground_truths,
            top_k=top_k,
        )

        return JSONResponse(content={
            "run_id": result["run_id"],
            "status": result["status"],
            "strategy": strategy,
            "chunker": chunker,
            "num_queries": len(queries),
            "summary": result.get("summary", {}),
            "results": [
                {
                    "query": r.get("query"),
                    "answer": r.get("answer"),
                    "latency_ms": r.get("latency_ms"),
                    "ragas_scores": r.get("ragas_scores", {}),
                    "trulens_scores": r.get("trulens_scores", {}),
                }
                for r in result.get("results", [])
            ],
        })

    except Exception as e:
        logger.error(f"Quick benchmark failed: {e}")
        raise HTTPException(status_code=500, detail=f"Quick benchmark failed: {str(e)}")
