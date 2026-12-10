import time
from pathlib import Path
from typing import List
from loguru import logger

from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from api.schemas import (
    IngestRequest,
    IngestResponse,
    CollectionStatsResponse,
    ChunkStatsResponse,
)
from configs.settings import get_settings, ChunkerName
from ingestion.loader import (
    load_from_raw_dir,
    load_single_file_langchain,
    get_document_stats,
)
from ingestion.chunkers import chunk_all_strategies
from ingestion.embedder import embed_all_chunkers
from retrieval.hybrid_rag import clear_bm25_cache
from storage.chroma_store import (
    get_all_collections_info,
    reset_all_collections,
)

settings = get_settings()
router = APIRouter(prefix="/ingest", tags=["Ingestion"])

@router.post(
    "/",
    response_model=IngestResponse,
    summary="Ingest documents from raw data directory",
    description=(
        "Loads all documents from the configured raw data directory, "
        "applies all selected chunking strategies, embeds chunks, "
        "and stores them in ChromaDB collections."
    ),
)
def ingest_documents(request: IngestRequest):
    """Full ingestion pipeline: load -> chunk -> embed -> store -> clear BM25 cache."""
    start = time.time()

    chunkers_to_run = (
        [c.value for c in request.chunkers] if request.chunkers else ChunkerName.ALL
    )

    logger.info(
        f"Ingest request | "
        f"chunkers={chunkers_to_run} | "
        f"force_recreate={request.force_recreate}"
    )

    try:
        docs = load_from_raw_dir(show_progress=False)
    except Exception as e:
        logger.error(f"Document loading failed: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load documents: {str(e)}")

    if not docs:
        raise HTTPException(
            status_code=422,
            detail=(
                f"No supported documents found in {settings.raw_data_dir}. "
                f"Upload PDF, TXT, DOCX, or MD files first."
            ),
        )

    doc_stats = get_document_stats(docs)
    logger.info(
        f"Loaded {doc_stats['total_docs']} pages "
        f"from {doc_stats['num_unique_sources']} files"
    )

    try:
        all_chunks = chunk_all_strategies(docs)
    except Exception as e:
        logger.error(f"Chunking failed: {e}")
        raise HTTPException(status_code=500, detail=f"Chunking failed: {str(e)}")

    filtered_chunks = {k: v for k, v in all_chunks.items() if k in chunkers_to_run}
    chunks_per_chunker = {k: len(v) for k, v in filtered_chunks.items()}

    logger.info(f"Chunks per chunker: {chunks_per_chunker}")

    try:
        vectorstores = embed_all_chunkers(
            chunked_docs=filtered_chunks,
            batch_size=request.batch_size,
            force_recreate=request.force_recreate,
        )
    except Exception as e:
        logger.error(f"Embedding failed: {e}")
        raise HTTPException(status_code=500, detail=f"Embedding and storage failed: {str(e)}")

    clear_bm25_cache()
    collection_stats = get_all_collections_info()
    elapsed = round(time.time() - start, 2)

    logger.success(
        f"Ingestion complete | "
        f"files={doc_stats['num_unique_sources']} | "
        f"chunks={sum(chunks_per_chunker.values())} | "
        f"time={elapsed}s"
    )

    return IngestResponse(
        status="success",
        message=(
            f"Successfully ingested {doc_stats['num_unique_sources']} "
            f"file(s) with {sum(chunks_per_chunker.values())} total chunks "
            f"across {len(vectorstores)} collection(s)."
        ),
        files_loaded=doc_stats["num_unique_sources"],
        chunks_per_chunker=chunks_per_chunker,
        collection_stats=collection_stats,
        elapsed_seconds=elapsed,
    )

@router.post(
    "/upload",
    response_model=IngestResponse,
    summary="Upload and ingest files directly",
    description=(
        "Upload files directly to the API for ingestion. "
        "Files are saved to the raw data directory then processed."
    ),
)
async def upload_and_ingest(
    files: List[UploadFile] = File(..., description="Files to upload (PDF, TXT, DOCX, MD)"),
    force_recreate: bool = Form(default=False),
    batch_size: int = Form(default=64),
):
    """Save uploaded files to raw data dir, run ingestion off the event loop, and clear BM25 cache."""
    start = time.time()

    if not files:
        raise HTTPException(status_code=422, detail="No files provided.")

    supported_extensions = {".pdf", ".txt", ".docx", ".md"}
    invalid_files = [
        f.filename for f in files
        if not f.filename or Path(f.filename).suffix.lower() not in supported_extensions
    ]
    if invalid_files:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported file types: {invalid_files}. Supported: {supported_extensions}",
        )

    raw_dir = Path(settings.raw_data_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []
    for uploaded_file in files:
        safe_name = Path(uploaded_file.filename).name
        file_path = raw_dir / safe_name
        try:
            content = await uploaded_file.read()
            with open(file_path, "wb") as f:
                f.write(content)
            saved_paths.append(file_path)
            logger.info(f"Saved uploaded file: {safe_name} ({len(content)} bytes)")
        except Exception as e:
            logger.error(f"Failed to save {safe_name}: {e}")
            raise HTTPException(
                status_code=500,
                detail=f"Failed to save file {safe_name}: {str(e)}",
            )

    def _process_saved_files():
        docs = []
        for fp in saved_paths:
            try:
                docs.extend(load_single_file_langchain(fp))
            except Exception as e:
                logger.warning(f"Could not load {fp.name}: {e}")
        return docs

    all_docs = await run_in_threadpool(_process_saved_files)
    if not all_docs:
        raise HTTPException(status_code=422, detail="Uploaded files could not be loaded.")

    try:
        all_chunks = await run_in_threadpool(chunk_all_strategies, all_docs)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chunking failed: {str(e)}")

    chunks_per_chunker = {k: len(v) for k, v in all_chunks.items()}

    try:
        await run_in_threadpool(
            embed_all_chunkers,
            chunked_docs=all_chunks,
            batch_size=batch_size,
            force_recreate=force_recreate,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding failed: {str(e)}")

    clear_bm25_cache()
    collection_stats = await run_in_threadpool(get_all_collections_info)
    elapsed = round(time.time() - start, 2)

    logger.success(
        f"Upload + ingest complete | "
        f"files={len(saved_paths)} | "
        f"chunks={sum(chunks_per_chunker.values())} | "
        f"time={elapsed}s"
    )

    return IngestResponse(
        status="success",
        message=(
            f"Successfully uploaded and ingested "
            f"{len(saved_paths)} file(s) with "
            f"{sum(chunks_per_chunker.values())} total chunks."
        ),
        files_loaded=len(saved_paths),
        chunks_per_chunker=chunks_per_chunker,
        collection_stats=collection_stats,
        elapsed_seconds=elapsed,
    )

@router.get(
    "/status",
    response_model=CollectionStatsResponse,
    summary="Get ChromaDB collection status",
    description="Returns the status of all three ChromaDB collections.",
)
def get_ingest_status():
    """Check vector counts across all collections."""
    try:
        collections = get_all_collections_info()
        total_vectors = sum(c.get("count", 0) for c in collections)
        all_ready = all(c.get("count", 0) > 0 for c in collections)

        return CollectionStatsResponse(
            collections=collections,
            total_vectors=total_vectors,
            all_ready=all_ready,
        )
    except Exception as e:
        logger.error(f"Status check failed: {e}")
        raise HTTPException(
            status_code=500, detail=f"Could not fetch collection status: {str(e)}"
        )

@router.get(
    "/chunk-stats/{chunker_name}",
    response_model=ChunkStatsResponse,
    summary="Get chunk statistics for a chunker",
    description="Returns statistics about chunk sizes for a specific chunking strategy.",
)
def get_chunk_statistics(chunker_name: str):
    """Pull chunk length distribution from a live ChromaDB collection."""
    if chunker_name not in ChunkerName.ALL:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown chunker: '{chunker_name}'. Available: {ChunkerName.ALL}",
        )

    try:
        import numpy as np
        from storage.chroma_store import get_vectorstore_for_chunker

        vs = get_vectorstore_for_chunker(chunker_name)
        texts = vs._collection.get(include=["documents"]).get("documents", [])

        if not texts:
            return ChunkStatsResponse(
                chunker=chunker_name,
                total_chunks=0,
                avg_chunk_length=0.0,
                min_chunk_length=0,
                max_chunk_length=0,
                std_chunk_length=0.0,
                collection=f"rag-benchmark-{chunker_name}",
                status="empty",
            )

        lengths = [len(t) for t in texts]

        return ChunkStatsResponse(
            chunker=chunker_name,
            total_chunks=len(texts),
            avg_chunk_length=round(float(np.mean(lengths)), 2),
            min_chunk_length=int(np.min(lengths)),
            max_chunk_length=int(np.max(lengths)),
            std_chunk_length=round(float(np.std(lengths)), 2),
            collection=f"rag-benchmark-{chunker_name}",
            status="ready",
        )

    except Exception as e:
        logger.error(f"Chunk stats failed for {chunker_name}: {e}")
        raise HTTPException(
            status_code=500, detail=f"Could not fetch chunk stats: {str(e)}"
        )

@router.delete(
    "/reset",
    summary="Reset all ChromaDB collections",
    description=(
        "Deletes all ChromaDB collections and resets the ingestion state. "
        "Use before re-ingesting with different documents."
    ),
)
def reset_collections():
    """Wipe all ChromaDB collections and clear cached BM25 indices."""
    try:
        reset_all_collections()
        clear_bm25_cache()
        logger.warning("All ChromaDB collections and BM25 caches reset via API")
        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "message": (
                    "All ChromaDB collections deleted and BM25 cache cleared. "
                    "Run POST /ingest to re-ingest documents."
                ),
            },
        )
    except Exception as e:
        logger.error(f"Reset failed: {e}")
        raise HTTPException(status_code=500, detail=f"Reset failed: {str(e)}")

@router.get(
    "/files",
    summary="List files in raw data directory",
    description="Returns a list of all files available for ingestion.",
)
def list_raw_files():
    """List all ingestable files currently sitting in the raw data directory."""
    raw_dir = Path(settings.raw_data_dir)
    supported = {".pdf", ".txt", ".docx", ".md"}

    if not raw_dir.exists():
        return JSONResponse(content={
            "files": [],
            "total": 0,
            "directory": str(raw_dir),
            "message": "Raw data directory does not exist.",
        })

    files = []
    for ext in supported:
        for f in raw_dir.rglob(f"*{ext}"):
            files.append({
                "name": f.name,
                "path": str(f),
                "size_bytes": f.stat().st_size,
                "extension": f.suffix.lower(),
            })

    files.sort(key=lambda x: x["name"])

    return JSONResponse(content={
        "files": files,
        "total": len(files),
        "directory": str(raw_dir),
    })
