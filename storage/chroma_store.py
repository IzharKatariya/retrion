import time
from typing import List, Dict, Optional, Any, Tuple
from loguru import logger

import chromadb
from langchain.schema import Document as LangChainDocument
from langchain_community.vectorstores import Chroma

from configs.settings import get_settings, ChunkerName
from ingestion.embedder import get_embedding_model, get_collection_name

settings = get_settings()

_chroma_client: Optional[chromadb.PersistentClient] = None

def get_chroma_client() -> chromadb.PersistentClient:
    """
    Persistent ChromaDB client singleton.
    A single client instance is shared across all collections to avoid
    file-lock contention when multiple retrievers run concurrently.
    """
    global _chroma_client

    if _chroma_client is None:
        logger.info("Initializing ChromaDB persistent client...")
        _chroma_client = chromadb.PersistentClient(path="./storage/chroma_db")
        logger.success("ChromaDB client ready at ./storage/chroma_db")

    return _chroma_client

def create_collection(
    collection_name: str,
    distance_metric: str = "cosine",
    recreate: bool = False,
) -> chromadb.Collection:
    """
    Get or create a ChromaDB collection with the specified distance metric.
    Cosine is the right default for normalized BGE embeddings.
    """
    client = get_chroma_client()

    if recreate:
        try:
            client.delete_collection(collection_name)
            logger.info(f"Deleted existing collection: {collection_name}")
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": distance_metric},
    )

    logger.info(
        f"Collection '{collection_name}' ready "
        f"| metric={distance_metric} "
        f"| count={collection.count()}"
    )
    return collection

def delete_collection(collection_name: str) -> bool:
    """Delete a named collection. Returns False instead of raising if it doesn't exist."""
    client = get_chroma_client()
    try:
        client.delete_collection(collection_name)
        logger.info(f"Deleted collection: {collection_name}")
        return True
    except Exception as e:
        logger.warning(f"Could not delete '{collection_name}': {e}")
        return False

def list_collections() -> List[str]:
    """List all collection names present in the ChromaDB instance."""
    client = get_chroma_client()
    collections = client.list_collections()
    names = [col.name for col in collections]
    logger.info(f"Collections in ChromaDB: {names}")
    return names

def collection_exists(collection_name: str) -> bool:
    """True if the collection exists and contains at least one vector."""
    try:
        col = get_chroma_client().get_collection(collection_name)
        return col.count() > 0
    except Exception:
        return False

def reset_all_collections() -> None:
    """
    Wipe all three benchmark collections.
    Used before a full re-ingestion run to avoid stale vectors
    mixing with freshly embedded chunks.
    """
    logger.warning("Resetting all RAG benchmark collections...")
    for name in [
        settings.chroma_collection_fixed,
        settings.chroma_collection_semantic,
        settings.chroma_collection_recursive,
    ]:
        delete_collection(name)
    logger.success("All collections reset")

def get_langchain_vectorstore(collection_name: str) -> Chroma:
    """
    Wrap a ChromaDB collection in LangChain's Chroma interface.
    Passing the existing client avoids opening a second connection
    to the same persistent directory.
    """
    embed_model = get_embedding_model()

    vectorstore = Chroma(
        client=get_chroma_client(),
        collection_name=collection_name,
        embedding_function=embed_model,
    )

    count = vectorstore._collection.count()
    logger.info(f"LangChain vectorstore ready: '{collection_name}' | {count} vectors")
    return vectorstore

def get_vectorstore_for_chunker(chunker_name: str) -> Chroma:
    """Convenience wrapper — resolve chunker name to collection and return vectorstore."""
    return get_langchain_vectorstore(get_collection_name(chunker_name))

def similarity_search(
    query: str,
    collection_name: str,
    top_k: Optional[int] = None,
    filter_metadata: Optional[Dict[str, Any]] = None,
) -> List[LangChainDocument]:
    """Dense vector similarity search. The naive RAG baseline calls this directly."""
    top_k = top_k or settings.top_k
    vectorstore = get_langchain_vectorstore(collection_name)

    start = time.time()
    try:
        results = vectorstore.similarity_search(
            query=query,
            k=top_k,
            filter=filter_metadata,
        )
        logger.debug(
            f"Similarity search | collection={collection_name} "
            f"| k={top_k} | time={time.time() - start:.3f}s | hits={len(results)}"
        )
        return results
    except Exception as e:
        logger.error(f"Similarity search failed: {e}")
        raise

def similarity_search_with_scores(
    query: str,
    collection_name: str,
    top_k: Optional[int] = None,
    filter_metadata: Optional[Dict[str, Any]] = None,
) -> List[Tuple[LangChainDocument, float]]:
    """Similarity search returning (document, relevance_score) pairs."""
    top_k = top_k or settings.top_k
    vectorstore = get_langchain_vectorstore(collection_name)

    start = time.time()
    try:
        results = vectorstore.similarity_search_with_relevance_scores(
            query=query,
            k=top_k,
            filter=filter_metadata,
        )
        logger.debug(
            f"Scored search | collection={collection_name} "
            f"| k={top_k} | time={time.time() - start:.3f}s"
        )
        return results
    except Exception as e:
        logger.error(f"Scored similarity search failed: {e}")
        raise

def mmr_search(
    query: str,
    collection_name: str,
    top_k: Optional[int] = None,
    fetch_k: Optional[int] = None,
    lambda_mult: Optional[float] = None,
) -> List[LangChainDocument]:
    """
    MMR search for diversity-aware retrieval.
    fetch_k defaults to 4× top_k — gives MMR enough candidates to
    meaningfully diversify without over-fetching.
    """
    top_k = top_k or settings.top_k
    fetch_k = fetch_k or (top_k * 4)
    lambda_mult = lambda_mult or settings.mmr_lambda

    vectorstore = get_langchain_vectorstore(collection_name)

    start = time.time()
    try:
        results = vectorstore.max_marginal_relevance_search(
            query=query,
            k=top_k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
        )
        logger.debug(
            f"MMR search | collection={collection_name} "
            f"| k={top_k} fetch_k={fetch_k} λ={lambda_mult} "
            f"| time={time.time() - start:.3f}s"
        )
        return results
    except Exception as e:
        logger.error(f"MMR search failed: {e}")
        raise

def search_by_vector(
    query_vector: List[float],
    collection_name: str,
    top_k: Optional[int] = None,
) -> List[LangChainDocument]:
    """
    Search using a pre-computed embedding vector.
    HyDE calls this after averaging its hypothetical document embeddings
    rather than re-embedding the original query string.
    """
    top_k = top_k or settings.top_k

    vectorstore = Chroma(
        client=get_chroma_client(),
        collection_name=collection_name,
        embedding_function=get_embedding_model(),
    )

    start = time.time()
    try:
        results = vectorstore.similarity_search_by_vector(
            embedding=query_vector,
            k=top_k,
        )
        logger.debug(
            f"Vector search | collection={collection_name} "
            f"| k={top_k} | time={time.time() - start:.3f}s"
        )
        return results
    except Exception as e:
        logger.error(f"Vector search failed: {e}")
        raise

def get_collection_info(collection_name: str) -> Dict[str, Any]:
    """Probe a single collection for dashboard status display."""
    try:
        col = get_chroma_client().get_collection(collection_name)
        count = col.count()
        return {
            "name": collection_name,
            "count": count,
            "status": "ready" if count > 0 else "empty",
            "metadata": col.metadata or {},
        }
    except Exception as e:
        return {
            "name": collection_name,
            "count": 0,
            "status": f"error: {str(e)}",
            "metadata": {},
        }

def get_all_collections_info() -> List[Dict[str, Any]]:
    """Return collection info for all three benchmark collections in one call."""
    return [
        get_collection_info(name)
        for name in [
            settings.chroma_collection_fixed,
            settings.chroma_collection_semantic,
            settings.chroma_collection_recursive,
        ]
    ]
