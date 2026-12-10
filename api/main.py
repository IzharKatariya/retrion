import time
import httpx
from contextlib import asynccontextmanager
from loguru import logger

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from configs.settings import get_settings
from api.routes import ingest, benchmark, strategies
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from api.limiter import limiter

settings = get_settings()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup: verify external dependencies before accepting traffic.
    Non-fatal warnings rather than hard crashes — the API can still serve
    config and health endpoints even if the LLM backend isn't ready yet.
    """
    logger.info("RETRION API starting up...")
    logger.info(f"LLM Provider : {settings.llm_provider}")
    logger.info(f"LLM Model    : {settings.active_llm_model}")
    if settings.is_local_llm:
        logger.info(f"Ollama URL   : {settings.ollama_base_url}")
    logger.info("ChromaDB     : ./storage/chroma_db")
    logger.info(f"Results Dir  : {settings.results_dir}")

    settings.ensure_dirs()

    llm_ok = await _check_llm()
    if not llm_ok:
        if settings.is_local_llm:
            logger.warning(
                "Ollama is not reachable at startup. "
                "Ensure Ollama is running: 'ollama serve'"
            )
        else:
            logger.warning("GROQ_API_KEY is not configured — Groq LLM calls will fail.")
    else:
        logger.success(f"LLM backend ready: {settings.llm_provider} ({settings.active_llm_model})")

    chroma_ok = _check_chroma()
    if not chroma_ok:
        logger.warning("ChromaDB could not be initialized at startup.")
    else:
        logger.success("ChromaDB initialized at ./storage/chroma_db")

    logger.info("RETRION API ready to accept requests")

    yield

    logger.info("RETRION API shutting down...")

app = FastAPI(
    title="RETRION — RAG Pipeline Benchmarking API",
    description=(
        "API for benchmarking and comparing RAG strategies.\n\n"
        "## Strategies\n"
        "- **Naive RAG** — Dense vector retrieval only\n"
        "- **Hybrid RAG** — BM25 + Dense + RRF + MMR\n"
        "- **HyDE RAG** — Hypothetical Document Embeddings\n"
        "- **Cross-Encoder RAG** — Bi-encoder + Cross-encoder rerank\n\n"
        "## Chunkers\n"
        "- **Fixed** — Character-level fixed-size chunks\n"
        "- **Semantic** — BGE-embedding-based semantic chunks\n"
        "- **Recursive** — Recursive character splitting\n\n"
        "## Evaluation\n"
        "- **RAGAS** — Faithfulness, Answer Relevancy, "
        "Context Precision, Context Recall\n"
        "- **TruLens** — Groundedness, Relevance, Coherence\n\n"
        "## Stack\n"
        "Supports local Ollama or cloud Groq inference, BGE-large embeddings, "
        "ChromaDB, and ms-marco cross-encoder."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    """Log every request with method, path, and wall-clock time."""
    start = time.time()
    response = await call_next(request)
    elapsed_ms = round((time.time() - start) * 1000, 2)
    logger.info(
        f"{request.method} {request.url.path} "
        f"→ {response.status_code} "
        f"[{elapsed_ms}ms]"
    )
    return response

@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    """Normalise HTTP exceptions into a consistent JSON error envelope."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "status_code": exc.status_code,
            "path": str(request.url.path),
        },
    )

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Surface Pydantic validation failures with field-level context."""
    errors = [
        {
            "field": " → ".join(str(loc) for loc in error["loc"]),
            "message": error["msg"],
            "type": error["type"],
        }
        for error in exc.errors()
    ]

    return JSONResponse(
        status_code=422,
        content={
            "error": "Validation failed",
            "detail": errors,
            "status_code": 422,
            "path": str(request.url.path),
        },
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Catch-all for unhandled exceptions."""
    logger.error(
        f"Unhandled exception | "
        f"{request.method} {request.url.path} | "
        f"{type(exc).__name__}: {exc}"
    )
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc),
            "type": type(exc).__name__,
            "status_code": 500,
            "path": str(request.url.path),
        },
    )

app.include_router(ingest.router)
app.include_router(benchmark.router)
app.include_router(strategies.router)

@app.get("/", tags=["Root"])
async def root():
    return {
        "name": "RETRION — RAG Pipeline Benchmarking API",
        "version": "1.0.0",
        "status": "running",
        "llm_provider": settings.llm_provider,
        "llm_model": settings.active_llm_model,
        "docs": "/docs",
        "redoc": "/redoc",
        "endpoints": {
            "ingest": "/ingest",
            "benchmark": "/benchmark",
            "strategies": "/strategies",
            "health": "/health",
        },
    }

@app.get("/health", tags=["Root"])
async def health_check():
    """
    Component health check for the dashboard and container orchestrators.
    Returns 200 when active LLM backend + ChromaDB are ready, 503 otherwise.
    """
    llm_connected = await _check_llm()
    chroma_connected = _check_chroma()

    collections_ready = False
    try:
        from storage.chroma_store import get_all_collections_info
        collections = get_all_collections_info()
        collections_ready = any(c.get("count", 0) > 0 for c in collections)
    except Exception:
        pass

    all_healthy = llm_connected and chroma_connected

    messages = []
    if not llm_connected:
        if settings.is_local_llm:
            messages.append("Ollama not reachable — run 'ollama serve'")
        else:
            messages.append("GROQ_API_KEY not configured")
    if not chroma_connected:
        messages.append("ChromaDB init failed")
    if not collections_ready:
        messages.append("No data in ChromaDB — run POST /ingest first")

    return JSONResponse(
        status_code=200 if all_healthy else 503,
        content={
            "status": "healthy" if all_healthy else "degraded",
            "version": "1.0.0",
            "llm_provider": settings.llm_provider,
            "llm_connected": llm_connected,
            "llm_model": settings.active_llm_model,
            "ollama_connected": llm_connected,
            "ollama_model": settings.active_llm_model,
            "chroma_connected": chroma_connected,
            "collections_ready": collections_ready,
            "message": (
                "All systems operational"
                if all_healthy and collections_ready
                else " | ".join(messages)
            ),
        },
    )

@app.get("/config", tags=["Root"])
async def get_config():
    """Return current non-sensitive configuration for dashboard display and debugging."""
    return JSONResponse(content={
        "llm": {
            "provider": settings.llm_provider,
            "model": settings.active_llm_model,
            "base_url": settings.ollama_base_url if settings.is_local_llm else "https://api.groq.com",
            "temperature": settings.llm_temperature,
            "max_tokens": settings.llm_max_tokens,
        },
        "embedding": {
            "model": settings.embedding_model,
            "cross_encoder": settings.cross_encoder_model,
        },
        "chunking": {
            "fixed": {
                "chunk_size": settings.fixed_chunk_size,
                "chunk_overlap": settings.fixed_chunk_overlap,
            },
            "semantic": {
                "buffer_size": settings.semantic_buffer_size,
                "breakpoint_threshold": settings.semantic_breakpoint_threshold,
            },
            "recursive": {
                "chunk_size": settings.recursive_chunk_size,
                "chunk_overlap": settings.recursive_chunk_overlap,
            },
        },
        "retrieval": {
            "top_k": settings.top_k,
            "bm25_weight": settings.bm25_weight,
            "dense_weight": settings.dense_weight,
            "mmr_lambda": settings.mmr_lambda,
            "hyde_num_hypothetical": settings.hyde_num_hypothetical,
        },
        "storage": {
            "results_dir": str(settings.results_dir),
            "raw_data_dir": str(settings.raw_data_dir),
            "chroma_path": "./storage/chroma_db",
        },
        "api": {
            "host": settings.api_host,
            "port": settings.api_port,
        },
    })

async def _check_llm() -> bool:
    """Verify the active LLM backend is reachable/configured."""
    if settings.llm_provider.lower() == "groq":
        return bool(settings.groq_api_key.strip())
    return await _check_ollama()

async def _check_ollama() -> bool:
    """Probe Ollama's /api/tags endpoint with a 5-second timeout."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{settings.ollama_base_url}/api/tags")
            return response.status_code == 200
    except Exception:
        return False

def _check_chroma() -> bool:
    """Probe ChromaDB by attempting to get the client singleton."""
    try:
        from storage.chroma_store import get_chroma_client
        return get_chroma_client() is not None
    except Exception:
        return False

if __name__ == "__main__":
    import uvicorn

    logger.info(f"Starting RETRION API on {settings.api_host}:{settings.api_port}")
    uvicorn.run(
        "api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
        log_level="info",
    )
