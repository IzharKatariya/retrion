from pydantic_settings import BaseSettings
from pydantic import Field
from typing import List
from pathlib import Path
from functools import lru_cache

class Settings(BaseSettings):

    llm_provider: str = Field(default="ollama")

    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="llama3.1")

    groq_api_key: str = Field(default="")
    groq_model: str = Field(default="openai/gpt-oss-20b")

    llm_temperature: float = Field(default=0.0)
    llm_max_tokens: int = Field(default=1024)

    chroma_host: str = Field(default="localhost")
    chroma_port: int = Field(default=8000)
    chroma_collection_name: str = Field(default="rag-benchmark")

    embedding_model: str = Field(default="BAAI/bge-large-en-v1.5")
    cross_encoder_model: str = Field(default="cross-encoder/ms-marco-MiniLM-L-6-v2")

    fixed_chunk_size: int = Field(default=512)
    fixed_chunk_overlap: int = Field(default=50)
    semantic_buffer_size: int = Field(default=1)
    semantic_breakpoint_threshold: float = Field(default=95.0)
    recursive_chunk_size: int = Field(default=512)
    recursive_chunk_overlap: int = Field(default=50)

    top_k: int = Field(default=5)
    bm25_weight: float = Field(default=0.4)
    dense_weight: float = Field(default=0.6)
    mmr_lambda: float = Field(default=0.5)
    hyde_num_hypothetical: int = Field(default=3)

    ragas_llm_model: str = Field(default="llama3.1")
    trulens_database_url: str = Field(default="sqlite:///./storage/trulens.db")

    mlflow_tracking_uri: str = Field(default="http://localhost:5000")

    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8080)
    api_base_url: str = Field(default="")
    cors_origins: str = Field(default="http://localhost:5173,http://127.0.0.1:5173")

    results_dir: Path = Field(default=Path("./storage/results"))
    raw_data_dir: Path = Field(default=Path("./data/raw"))
    processed_data_dir: Path = Field(default=Path("./data/processed"))

    @property
    def is_local_llm(self) -> bool:
        return self.llm_provider.lower() == "ollama"

    @property
    def active_llm_model(self) -> str:
        if self.llm_provider.lower() == "groq":
            return self.groq_model
        return self.ollama_model

    @property
    def effective_api_base_url(self) -> str:
        if self.api_base_url.strip():
            return self.api_base_url.rstrip("/")
        return f"http://localhost:{self.api_port}"

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def chroma_collection_fixed(self) -> str:
        return f"{self.chroma_collection_name}-fixed"

    @property
    def chroma_collection_semantic(self) -> str:
        return f"{self.chroma_collection_name}-semantic"

    @property
    def chroma_collection_recursive(self) -> str:
        return f"{self.chroma_collection_name}-recursive"

    def ensure_dirs(self) -> None:
        for path in [self.results_dir, self.raw_data_dir, self.processed_data_dir, Path("./storage")]:
            path.mkdir(parents=True, exist_ok=True)

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
        "extra": "ignore",
    }

@lru_cache()
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings

class StrategyName:
    NAIVE = "naive_rag"
    HYBRID = "hybrid_rag"
    HYDE = "hyde_rag"
    CROSS_ENCODER = "cross_encoder_rag"

    ALL: List[str] = [NAIVE, HYBRID, HYDE, CROSS_ENCODER]

class ChunkerName:
    FIXED = "fixed"
    SEMANTIC = "semantic"
    RECURSIVE = "recursive"

    ALL: List[str] = [FIXED, SEMANTIC, RECURSIVE]

class CostConfig:
    INPUT_COST_PER_TOKEN: float = 0.0
    OUTPUT_COST_PER_TOKEN: float = 0.0
    EMBEDDING_COST_PER_TOKEN: float = 0.0
    CURRENCY: str = "USD"

class RAGASMetrics:
    FAITHFULNESS = "faithfulness"
    ANSWER_RELEVANCY = "answer_relevancy"
    CONTEXT_PRECISION = "context_precision"
    CONTEXT_RECALL = "context_recall"

    ALL: List[str] = [FAITHFULNESS, ANSWER_RELEVANCY, CONTEXT_PRECISION, CONTEXT_RECALL]

class TruLensMetrics:
    GROUNDEDNESS = "groundedness"
    RELEVANCE = "relevance"
    COHERENCE = "coherence"

    ALL: List[str] = [GROUNDEDNESS, RELEVANCE, COHERENCE]
