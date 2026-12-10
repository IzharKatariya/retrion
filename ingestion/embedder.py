import time
from typing import List, Dict, Optional
from loguru import logger
from tqdm import tqdm

from langchain.schema import Document as LangChainDocument
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from configs.settings import get_settings, ChunkerName

settings = get_settings()

_embedding_model: Optional[HuggingFaceEmbeddings] = None

def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Module-level singleton for the BGE embedding model.
    Shared by ingestion, retrieval, and RAGAS evaluation to avoid loading
    multiple ~1.3GB copies of BGE-large into RAM.
    """
    global _embedding_model

    if _embedding_model is None:
        logger.info(f"Loading embedding model: {settings.embedding_model}")
        _embedding_model = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={
                "normalize_embeddings": True,
                "batch_size": 32,
            },
        )
        logger.success(f"Embedding model loaded: {settings.embedding_model}")

    return _embedding_model

def get_collection_name(chunker_name: str) -> str:
    """Resolve a chunker name to its dedicated ChromaDB collection."""
    mapping = {
        ChunkerName.FIXED: settings.chroma_collection_fixed,
        ChunkerName.SEMANTIC: settings.chroma_collection_semantic,
        ChunkerName.RECURSIVE: settings.chroma_collection_recursive,
    }
    if chunker_name not in mapping:
        raise ValueError(
            f"Unknown chunker: '{chunker_name}'. "
            f"Available: {list(mapping.keys())}"
        )
    return mapping[chunker_name]

def get_chroma_vectorstore(
    collection_name: str,
    embedding_model: Optional[HuggingFaceEmbeddings] = None,
) -> Chroma:
    """
    Open or create a persistent ChromaDB collection using the shared
    PersistentClient singleton so reset/ingest never conflict on file locks.
    """
    from storage.chroma_store import get_chroma_client

    embed_model = embedding_model or get_embedding_model()

    return Chroma(
        client=get_chroma_client(),
        collection_name=collection_name,
        embedding_function=embed_model,
    )

def embed_and_store(
    chunks: List[LangChainDocument],
    chunker_name: str,
    batch_size: int = 64,
    force_recreate: bool = False,
) -> Chroma:
    """
    Embed chunks and upsert into the chunker's ChromaDB collection.
    Uses cosine space to match normalized BGE embeddings.
    """
    from storage.chroma_store import create_collection, get_chroma_client

    if not chunks:
        raise ValueError("No chunks provided to embed_and_store")

    collection_name = get_collection_name(chunker_name)
    embed_model = get_embedding_model()

    logger.info(
        f"Embedding {len(chunks)} chunks → "
        f"collection='{collection_name}' "
        f"batch_size={batch_size}"
    )

    create_collection(
        collection_name=collection_name,
        distance_metric="cosine",
        recreate=force_recreate,
    )

    vectorstore = Chroma(
        client=get_chroma_client(),
        collection_name=collection_name,
        embedding_function=embed_model,
    )

    start_time = time.time()
    total_batches = (len(chunks) + batch_size - 1) // batch_size

    for batch_idx in tqdm(
        range(0, len(chunks), batch_size),
        total=total_batches,
        desc=f"Embedding [{chunker_name}]",
    ):
        batch = chunks[batch_idx: batch_idx + batch_size]
        try:
            vectorstore.add_documents(batch)
        except Exception as e:
            logger.error(f"Batch {batch_idx // batch_size} failed: {e}")
            raise

    elapsed = time.time() - start_time
    logger.success(
        f"Embedded {len(chunks)} chunks into '{collection_name}' "
        f"in {elapsed:.2f}s"
    )

    return vectorstore

def embed_all_chunkers(
    chunked_docs: Dict[str, List[LangChainDocument]],
    batch_size: int = 64,
    force_recreate: bool = False,
) -> Dict[str, Chroma]:
    """Embed and persist all chunker variants in one pass."""
    logger.info(f"Embedding all chunker variants: {list(chunked_docs.keys())}")
    vectorstores = {}

    for chunker_name, chunks in chunked_docs.items():
        if not chunks:
            logger.warning(f"Skipping {chunker_name} — no chunks")
            continue
        try:
            vs = embed_and_store(
                chunks=chunks,
                chunker_name=chunker_name,
                batch_size=batch_size,
                force_recreate=force_recreate,
            )
            vectorstores[chunker_name] = vs
        except Exception as e:
            logger.error(f"Failed to embed {chunker_name}: {e}")
            continue

    logger.success(
        f"Finished embedding {len(vectorstores)}/{len(chunked_docs)} "
        f"chunker variants"
    )
    return vectorstores

def load_vectorstore(chunker_name: str) -> Chroma:
    """Rehydrate a previously persisted ChromaDB collection from disk."""
    collection_name = get_collection_name(chunker_name)
    logger.info(f"Loading vectorstore: '{collection_name}'")

    vectorstore = get_chroma_vectorstore(collection_name)

    count = vectorstore._collection.count()
    if count == 0:
        logger.warning(
            f"Collection '{collection_name}' is empty. "
            f"Run embed_and_store() first."
        )
    else:
        logger.success(f"Loaded '{collection_name}' with {count} vectors")

    return vectorstore

def load_all_vectorstores() -> Dict[str, Chroma]:
    """Load all persisted chunker collections, skipping any that are empty."""
    vectorstores = {}

    for chunker_name in ChunkerName.ALL:
        try:
            vs = load_vectorstore(chunker_name)
            count = vs._collection.count()
            if count > 0:
                vectorstores[chunker_name] = vs
            else:
                logger.warning(f"Skipping empty collection for chunker: {chunker_name}")
        except Exception as e:
            logger.warning(f"Could not load vectorstore for {chunker_name}: {e}")
            continue

    return vectorstores

def embed_query(query: str) -> List[float]:
    """Embed a single query string."""
    return get_embedding_model().embed_query(query)

def embed_texts(texts: List[str]) -> List[List[float]]:
    """Batch embed arbitrary strings."""
    return get_embedding_model().embed_documents(texts)

def get_collection_stats(chunker_name: str) -> Dict:
    """Probe a collection's vector count."""
    try:
        collection_name = get_collection_name(chunker_name)
        vs = get_chroma_vectorstore(collection_name)
        count = vs._collection.count()

        return {
            "chunker": chunker_name,
            "collection": collection_name,
            "vector_count": count,
            "status": "ready" if count > 0 else "empty",
        }
    except Exception as e:
        return {
            "chunker": chunker_name,
            "collection": "unknown",
            "vector_count": 0,
            "status": f"error: {str(e)}",
        }

def get_all_collection_stats() -> List[Dict]:
    """Return collection stats for all chunker variants in one call."""
    return [get_collection_stats(name) for name in ChunkerName.ALL]
