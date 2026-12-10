from pydantic import BaseModel, Field, validator
from typing import List, Dict, Any, Optional
from enum import Enum

class StrategyEnum(str, Enum):
    NAIVE = "naive_rag"
    HYBRID = "hybrid_rag"
    HYDE = "hyde_rag"
    CROSS_ENCODER = "cross_encoder_rag"

class ChunkerEnum(str, Enum):
    FIXED = "fixed"
    SEMANTIC = "semantic"
    RECURSIVE = "recursive"

class RunStatusEnum(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"

class IngestRequest(BaseModel):
    chunkers: Optional[List[ChunkerEnum]] = Field(
        default=None,
        description="Chunking strategies to run. Defaults to all three.",
    )
    force_recreate: bool = Field(
        default=False,
        description="Wipe and rebuild ChromaDB collections before ingesting.",
    )
    batch_size: int = Field(
        default=64,
        ge=1,
        le=256,
        description="Embedding batch size per chunker.",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "chunkers": ["fixed", "recursive"],
                "force_recreate": False,
                "batch_size": 64,
            }
        }

class IngestResponse(BaseModel):
    status: str
    message: str
    files_loaded: int
    chunks_per_chunker: Dict[str, int]
    collection_stats: List[Dict[str, Any]]
    elapsed_seconds: float

class BenchmarkRequest(BaseModel):
    queries: List[str] = Field(
        default=[],
        max_items=100,
        description="Evaluation queries. Leave empty when use_sample_dataset=True.",
    )
    ground_truths: Optional[List[str]] = Field(
        default=None,
        description="Reference answers for context_recall. Must match query count if provided.",
    )
    strategies: Optional[List[StrategyEnum]] = Field(
        default=None,
        description="RAG strategies to benchmark. Defaults to all four.",
    )
    chunkers: Optional[List[ChunkerEnum]] = Field(
        default=None,
        description="Chunking strategies to use. Defaults to all three.",
    )
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=20,
        description="Chunks to retrieve per query.",
    )
    dataset_name: str = Field(
        default="custom",
        description="Label for this benchmark run.",
    )
    evaluate_ragas: bool = Field(
        default=True,
        description="Run RAGAS evaluation after pipeline.",
    )
    evaluate_trulens: bool = Field(
        default=True,
        description="Run TruLens evaluation after pipeline.",
    )
    per_query_eval: bool = Field(
        default=False,
        description="Evaluate each query individually instead of batch. Slower but gives per-query scores.",
    )
    use_sample_dataset: bool = Field(
        default=False,
        description="Use the built-in 10-question ML dataset instead of custom queries.",
    )

    @validator("ground_truths")
    def ground_truths_match_queries(cls, v, values):
        if v is not None and "queries" in values:
            queries = values["queries"]
            use_sample = values.get("use_sample_dataset", False)
            if not use_sample and queries and len(v) != len(queries):
                raise ValueError(
                    f"ground_truths length ({len(v)}) must match "
                    f"queries length ({len(queries)})"
                )
        return v

    class Config:
        json_schema_extra = {
            "example": {
                "queries": [
                    "What is retrieval augmented generation?",
                    "How does BM25 work?",
                ],
                "ground_truths": [
                    "RAG combines retrieval and generation.",
                    "BM25 is a ranking function based on term frequency.",
                ],
                "strategies": ["naive_rag", "hybrid_rag"],
                "chunkers": ["recursive"],
                "top_k": 5,
                "dataset_name": "my_benchmark",
                "evaluate_ragas": True,
                "evaluate_trulens": True,
                "per_query_eval": False,
                "use_sample_dataset": False,
            }
        }

class BenchmarkResponse(BaseModel):
    run_id: str
    status: RunStatusEnum
    message: str
    num_queries: int
    strategies: List[str]
    chunkers: List[str]
    total_combinations: int
    elapsed_seconds: Optional[float] = None
    summary: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

class BenchmarkResultsResponse(BaseModel):
    run_id: str
    status: RunStatusEnum
    dataset_name: str
    num_queries: int
    strategies: List[str]
    chunkers: List[str]
    timestamp: str
    completed_at: Optional[str] = None
    summary: Dict[str, Any]
    comparison_table: List[Dict[str, Any]]

class QueryRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The question to answer.",
    )
    strategy: StrategyEnum = Field(
        default=StrategyEnum.NAIVE,
        description="RAG strategy to use.",
    )
    chunker: ChunkerEnum = Field(
        default=ChunkerEnum.RECURSIVE,
        description="Which chunker's collection to retrieve from.",
    )
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=20,
        description="Number of chunks to retrieve.",
    )
    ground_truth: Optional[str] = Field(
        default=None,
        description="Reference answer for evaluation scoring.",
    )
    evaluate: bool = Field(
        default=False,
        description="Run RAGAS and TruLens on this query. Adds latency.",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "query": "What is RAG?",
                "strategy": "hybrid_rag",
                "chunker": "recursive",
                "top_k": 5,
                "ground_truth": None,
                "evaluate": False,
            }
        }

class QueryResponse(BaseModel):
    query: str
    answer: str
    strategy: str
    chunker: str
    contexts: List[str]
    num_contexts: int
    latency_ms: float
    retrieval_latency_ms: float
    generation_latency_ms: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_usd: float
    ragas_scores: Optional[Dict[str, float]] = None
    trulens_scores: Optional[Dict[str, float]] = None
    metadata: Optional[Dict[str, Any]] = None

class StrategyInfoResponse(BaseModel):
    strategies: List[Dict[str, Any]]
    total: int

class CollectionStatsResponse(BaseModel):
    collections: List[Dict[str, Any]]
    total_vectors: int
    all_ready: bool

class RunSummary(BaseModel):
    run_id: str
    status: RunStatusEnum
    dataset_name: str
    num_queries: int
    strategies: List[str]
    chunkers: List[str]
    timestamp: str
    completed_at: Optional[str] = None

class RunListResponse(BaseModel):
    runs: List[RunSummary]
    total: int

class HealthResponse(BaseModel):
    status: str
    version: str
    ollama_connected: bool
    chroma_connected: bool
    collections_ready: bool
    message: str

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    status_code: int

class SampleDatasetResponse(BaseModel):
    queries: List[str]
    ground_truths: List[str]
    num_queries: int
    description: str

class ChunkStatsResponse(BaseModel):
    chunker: str
    total_chunks: int
    avg_chunk_length: float
    min_chunk_length: int
    max_chunk_length: int
    std_chunk_length: float
    collection: str
    status: str
