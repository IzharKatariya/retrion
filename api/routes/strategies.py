from typing import Optional
from loguru import logger

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from api.schemas import StrategyInfoResponse
from configs.settings import get_settings, StrategyName, ChunkerName
from evaluation.cost_tracker import calculate_cost_for_result
from retrieval import naive_rag, hybrid_rag, hyde_rag, cross_encoder_rag
from storage.chroma_store import get_all_collections_info

settings = get_settings()
router = APIRouter(prefix="/strategies", tags=["Strategies"])

STRATEGY_MODULES = {
    StrategyName.NAIVE: naive_rag,
    StrategyName.HYBRID: hybrid_rag,
    StrategyName.HYDE: hyde_rag,
    StrategyName.CROSS_ENCODER: cross_encoder_rag,
}

@router.get(
    "/",
    response_model=StrategyInfoResponse,
    summary="List all RAG strategies",
    description=(
        "Returns metadata for all four RAG strategies "
        "including description, retrieval method, "
        "strengths, and weaknesses."
    ),
)
def list_strategies():
    """Return pipeline info for all registered strategies."""
    strategies_info = []

    for strategy_name, module in STRATEGY_MODULES.items():
        try:
            strategies_info.append(module.get_pipeline_info())
        except Exception as e:
            logger.warning(f"Could not get info for {strategy_name}: {e}")
            strategies_info.append({
                "name": strategy_name,
                "strategy_id": strategy_name,
                "description": "Info unavailable",
                "error": str(e),
            })

    return StrategyInfoResponse(strategies=strategies_info, total=len(strategies_info))

@router.get(
    "/{strategy_id}",
    summary="Get info for a single strategy",
    description="Returns detailed metadata for one RAG strategy.",
)
def get_strategy_info(strategy_id: str):
    if strategy_id not in STRATEGY_MODULES:
        raise HTTPException(
            status_code=404,
            detail=f"Strategy '{strategy_id}' not found. Available: {list(STRATEGY_MODULES.keys())}",
        )

    try:
        return JSONResponse(content=STRATEGY_MODULES[strategy_id].get_pipeline_info())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not load strategy info: {str(e)}")

@router.post(
    "/{strategy_id}/query",
    summary="Run a single query through a strategy",
    description=(
        "Runs one query through the specified RAG strategy "
        "and returns the answer with metadata. "
        "Optionally runs RAGAS + TruLens evaluation."
    ),
)
def run_single_query(
    strategy_id: str,
    query: str,
    chunker: str = ChunkerName.RECURSIVE,
    top_k: Optional[int] = None,
    ground_truth: Optional[str] = None,
    evaluate: bool = False,
):
    """
    Single-query endpoint (sync def so FastAPI runs it in the threadpool
    and concurrent requests do not block the asyncio event loop).
    """
    if strategy_id not in STRATEGY_MODULES:
        raise HTTPException(
            status_code=404,
            detail=f"Strategy '{strategy_id}' not found. Available: {list(STRATEGY_MODULES.keys())}",
        )
    if chunker not in ChunkerName.ALL:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown chunker: '{chunker}'. Available: {ChunkerName.ALL}",
        )
    if not query.strip():
        raise HTTPException(status_code=422, detail="Query cannot be empty.")

    logger.info(
        f"Single query | "
        f"strategy={strategy_id} | "
        f"chunker={chunker} | "
        f"query='{query[:60]}...'"
    )

    try:
        result = STRATEGY_MODULES[strategy_id].run(
            query=query,
            chunker_name=chunker,
            top_k=top_k,
            ground_truth=ground_truth,
        )
    except Exception as e:
        logger.error(f"Query failed | strategy={strategy_id} | error={e}")
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")

    ragas_scores = None
    trulens_scores = None

    if evaluate and result.get("answer") and result.get("contexts"):
        try:
            from evaluation.ragas_eval import evaluate_single as ragas_single
            ragas_scores = ragas_single(
                query=query,
                answer=result["answer"],
                contexts=result["contexts"],
                ground_truth=ground_truth,
            )
        except Exception as e:
            logger.warning(f"RAGAS evaluation failed: {e}")

        try:
            from evaluation.trulens_eval import evaluate_single as trulens_single
            trulens_scores = trulens_single(
                query=query,
                answer=result["answer"],
                contexts=result["contexts"],
            )
        except Exception as e:
            logger.warning(f"TruLens evaluation failed: {e}")

    cost_usd = result.get("cost_usd", 0.0)
    if not cost_usd:
        cost_usd = calculate_cost_for_result(result)["total_cost_usd"]

    return JSONResponse(content={
        "query": query,
        "answer": result.get("answer", ""),
        "strategy": strategy_id,
        "chunker": chunker,
        "contexts": result.get("contexts", []),
        "num_contexts": len(result.get("contexts", [])),
        "latency_ms": result.get("latency_ms", 0.0),
        "retrieval_latency_ms": result.get("retrieval_latency_ms", 0.0),
        "generation_latency_ms": result.get("generation_latency_ms", 0.0),
        "input_tokens": result.get("input_tokens", 0),
        "output_tokens": result.get("output_tokens", 0),
        "total_tokens": result.get("total_tokens", 0),
        "cost_usd": cost_usd,
        "ragas_scores": ragas_scores,
        "trulens_scores": trulens_scores,
        "metadata": result.get("metadata", {}),
    })

@router.post(
    "/compare",
    summary="Compare all strategies on a single query",
    description=(
        "Runs the same query through all selected strategies "
        "side by side. Returns answers and latencies for comparison."
    ),
)
def compare_strategies(
    query: str,
    strategies: Optional[list] = None,
    chunker: str = ChunkerName.RECURSIVE,
    top_k: Optional[int] = None,
    ground_truth: Optional[str] = None,
):
    """Run one query through selected strategies side by side."""
    if not query.strip():
        raise HTTPException(status_code=422, detail="Query cannot be empty.")

    strategies_to_run = strategies or StrategyName.ALL

    invalid = [s for s in strategies_to_run if s not in STRATEGY_MODULES]
    if invalid:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown strategies: {invalid}. Available: {list(STRATEGY_MODULES.keys())}",
        )
    if chunker not in ChunkerName.ALL:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown chunker: '{chunker}'. Available: {ChunkerName.ALL}",
        )

    logger.info(
        f"Strategy comparison | "
        f"strategies={strategies_to_run} | "
        f"chunker={chunker} | "
        f"query='{query[:60]}...'"
    )

    comparison_results = {}

    for strategy_id in strategies_to_run:
        try:
            result = STRATEGY_MODULES[strategy_id].run(
                query=query,
                chunker_name=chunker,
                top_k=top_k,
                ground_truth=ground_truth,
            )
            cost_usd = result.get("cost_usd") or calculate_cost_for_result(result)["total_cost_usd"]
            comparison_results[strategy_id] = {
                "answer": result.get("answer", ""),
                "latency_ms": result.get("latency_ms", 0.0),
                "retrieval_latency_ms": result.get("retrieval_latency_ms", 0.0),
                "generation_latency_ms": result.get("generation_latency_ms", 0.0),
                "num_contexts": len(result.get("contexts", [])),
                "input_tokens": result.get("input_tokens", 0),
                "output_tokens": result.get("output_tokens", 0),
                "total_tokens": result.get("total_tokens", 0),
                "cost_usd": cost_usd,
                "status": "success",
            }
            logger.info(f"Compare | {strategy_id} | latency={result.get('latency_ms', 0):.0f}ms")

        except Exception as e:
            logger.error(f"Compare | {strategy_id} failed: {e}")
            comparison_results[strategy_id] = {
                "answer": "",
                "error": str(e),
                "status": "failed",
                "latency_ms": 0.0,
            }

    successful = {k: v for k, v in comparison_results.items() if v.get("status") == "success"}
    fastest = (
        min(successful, key=lambda k: successful[k].get("latency_ms", float("inf")))
        if successful else None
    )

    return JSONResponse(content={
        "query": query,
        "chunker": chunker,
        "ground_truth": ground_truth,
        "results": comparison_results,
        "summary": {
            "strategies_run": len(strategies_to_run),
            "strategies_succeeded": len(successful),
            "fastest_strategy": fastest,
            "fastest_latency_ms": successful[fastest].get("latency_ms") if fastest else None,
        },
    })

@router.get(
    "/chunkers/list",
    summary="List all chunking strategies",
    description=(
        "Returns all available chunking strategies "
        "with their descriptions and collection status."
    ),
)
def list_chunkers():
    """Return chunker metadata with live collection status from ChromaDB."""
    collection_info = get_all_collections_info()
    collection_map = {c["name"]: c for c in collection_info}

    def _collection_status(collection_name: str) -> dict:
        return collection_map.get(collection_name, {})

    chunkers = [
        {
            "name": ChunkerName.FIXED,
            "description": (
                "Fixed-size character chunking with overlap. "
                "Splits on paragraph breaks first, then at "
                "chunk_size characters. Fastest chunker."
            ),
            "chunk_size": settings.fixed_chunk_size,
            "chunk_overlap": settings.fixed_chunk_overlap,
            "collection": settings.chroma_collection_fixed,
            "collection_status": _collection_status(settings.chroma_collection_fixed).get("status", "unknown"),
            "vector_count": _collection_status(settings.chroma_collection_fixed).get("count", 0),
        },
        {
            "name": ChunkerName.SEMANTIC,
            "description": (
                "Semantic chunking using BGE embeddings. "
                "Groups sentences by semantic similarity. "
                "Splits where similarity drops below threshold. "
                "Produces most coherent chunks."
            ),
            "buffer_size": settings.semantic_buffer_size,
            "breakpoint_threshold": settings.semantic_breakpoint_threshold,
            "collection": settings.chroma_collection_semantic,
            "collection_status": _collection_status(settings.chroma_collection_semantic).get("status", "unknown"),
            "vector_count": _collection_status(settings.chroma_collection_semantic).get("count", 0),
        },
        {
            "name": ChunkerName.RECURSIVE,
            "description": (
                "Recursive character splitting. "
                "Tries paragraph -> sentence -> word -> character "
                "separators in order. Preserves natural "
                "text boundaries better than fixed chunking."
            ),
            "chunk_size": settings.recursive_chunk_size,
            "chunk_overlap": settings.recursive_chunk_overlap,
            "collection": settings.chroma_collection_recursive,
            "collection_status": _collection_status(settings.chroma_collection_recursive).get("status", "unknown"),
            "vector_count": _collection_status(settings.chroma_collection_recursive).get("count", 0),
        },
    ]

    return JSONResponse(content={
        "chunkers": chunkers,
        "total": len(chunkers),
        "default": ChunkerName.RECURSIVE,
    })

@router.get(
    "/metrics/descriptions",
    summary="Get metric descriptions",
    description="Returns human-readable descriptions for all RAGAS and TruLens metrics.",
)
def get_metric_descriptions():
    """Return metric descriptions for dashboard tooltip and legend components."""
    from evaluation.ragas_eval import get_metric_descriptions as ragas_descriptions
    from evaluation.trulens_eval import get_metric_descriptions as trulens_descriptions

    return JSONResponse(content={
        "ragas": ragas_descriptions(),
        "trulens": trulens_descriptions(),
    })
