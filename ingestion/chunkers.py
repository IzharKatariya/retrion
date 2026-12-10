from typing import List, Dict, Any, Optional
from loguru import logger
import nltk
import numpy as np
from tqdm import tqdm

from langchain.schema import Document as LangChainDocument
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
)
from llama_index.core import Document as LlamaDocument
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from configs.settings import get_settings, ChunkerName

settings = get_settings()

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    logger.info("Downloading NLTK punkt tokenizer...")
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)

def _build_chunk_metadata(
    base_metadata: Dict[str, Any],
    chunk_index: int,
    total_chunks: int,
    chunker_name: str,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> Dict[str, Any]:
    """Attach chunking provenance to metadata so retrieval results are traceable."""
    meta = base_metadata.copy()
    meta.update({
        "chunk_index": chunk_index,
        "total_chunks": total_chunks,
        "chunker": chunker_name,
    })
    if chunk_size is not None:
        meta["chunk_size"] = chunk_size
    if chunk_overlap is not None:
        meta["chunk_overlap"] = chunk_overlap
    return meta

def fixed_chunker(
    docs: List[LangChainDocument],
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> List[LangChainDocument]:
    """
    Character-level fixed-size chunking — the fastest strategy and the
    baseline every other chunker is benchmarked against.
    """
    chunk_size = chunk_size or settings.fixed_chunk_size
    chunk_overlap = chunk_overlap or settings.fixed_chunk_overlap

    logger.info(
        f"Fixed chunker | size={chunk_size} overlap={chunk_overlap} "
        f"| docs={len(docs)}"
    )

    splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separator="\n\n",
        length_function=len,
    )

    all_chunks = []
    for doc in tqdm(docs, desc="Fixed chunking"):
        try:
            chunks = splitter.split_documents([doc])
            total = len(chunks)
            for i, chunk in enumerate(chunks):
                chunk.metadata = _build_chunk_metadata(
                    base_metadata=doc.metadata,
                    chunk_index=i,
                    total_chunks=total,
                    chunker_name=ChunkerName.FIXED,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            all_chunks.extend(chunks)
        except Exception as e:
            logger.warning(f"Fixed chunker failed on doc: {e}")
            continue

    logger.success(f"Fixed chunker produced {len(all_chunks)} chunks from {len(docs)} docs")
    return all_chunks

def recursive_chunker(
    docs: List[LangChainDocument],
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> List[LangChainDocument]:
    """
    Recursive splitting on a hierarchy of separators — respects paragraph
    and sentence boundaries before falling back to character-level splits.
    Better recall than fixed chunking on structured documents.
    """
    chunk_size = chunk_size or settings.recursive_chunk_size
    chunk_overlap = chunk_overlap or settings.recursive_chunk_overlap

    logger.info(
        f"Recursive chunker | size={chunk_size} overlap={chunk_overlap} "
        f"| docs={len(docs)}"
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "! ", "? ", ", ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    all_chunks = []
    for doc in tqdm(docs, desc="Recursive chunking"):
        try:
            chunks = splitter.split_documents([doc])
            total = len(chunks)
            for i, chunk in enumerate(chunks):
                chunk.metadata = _build_chunk_metadata(
                    base_metadata=doc.metadata,
                    chunk_index=i,
                    total_chunks=total,
                    chunker_name=ChunkerName.RECURSIVE,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            all_chunks.extend(chunks)
        except Exception as e:
            logger.warning(f"Recursive chunker failed on doc: {e}")
            continue

    logger.success(f"Recursive chunker produced {len(all_chunks)} chunks from {len(docs)} docs")
    return all_chunks

def semantic_chunker(
    docs: List[LangChainDocument],
    buffer_size: Optional[int] = None,
    breakpoint_threshold_percentile: Optional[float] = None,
    embedding_model: Optional[str] = None,
) -> List[LangChainDocument]:
    """
    Embedding-based semantic chunking via LlamaIndex SemanticSplitterNodeParser.
    Splits where sentence-to-sentence similarity drops below a percentile threshold.
    Produces the most coherent chunks but is significantly slower than fixed/recursive —
    factor that into benchmark wall-clock comparisons.
    """
    buffer_size = buffer_size or settings.semantic_buffer_size
    breakpoint_threshold_percentile = (
        breakpoint_threshold_percentile or settings.semantic_breakpoint_threshold
    )
    embedding_model = embedding_model or settings.embedding_model

    logger.info(
        f"Semantic chunker | buffer={buffer_size} "
        f"threshold={breakpoint_threshold_percentile} "
        f"embed={embedding_model} | docs={len(docs)}"
    )

    logger.info("Loading embedding model for semantic chunking...")
    embed_model = HuggingFaceEmbedding(
        model_name=embedding_model,
        trust_remote_code=True,
    )

    splitter = SemanticSplitterNodeParser(
        buffer_size=buffer_size,
        breakpoint_percentile_threshold=int(breakpoint_threshold_percentile),
        embed_model=embed_model,
    )

    all_chunks = []
    for doc in tqdm(docs, desc="Semantic chunking"):
        try:
            llama_doc = LlamaDocument(
                text=doc.page_content,
                metadata=doc.metadata,
            )
            nodes = splitter.get_nodes_from_documents([llama_doc])
            total = len(nodes)

            for i, node in enumerate(nodes):
                chunk = LangChainDocument(
                    page_content=node.get_content(),
                    metadata=_build_chunk_metadata(
                        base_metadata=doc.metadata,
                        chunk_index=i,
                        total_chunks=total,
                        chunker_name=ChunkerName.SEMANTIC,
                    ),
                )
                all_chunks.append(chunk)

        except Exception as e:
            logger.warning(f"Semantic chunker failed on doc: {e}")
            continue

    logger.success(f"Semantic chunker produced {len(all_chunks)} chunks from {len(docs)} docs")
    return all_chunks

CHUNKER_REGISTRY = {
    ChunkerName.FIXED: fixed_chunker,
    ChunkerName.RECURSIVE: recursive_chunker,
    ChunkerName.SEMANTIC: semantic_chunker,
}

def chunk_documents(
    docs: List[LangChainDocument],
    chunker_name: str,
    **kwargs,
) -> List[LangChainDocument]:
    """
    Single dispatch point for all chunking strategies.
    kwargs are forwarded as-is so callers can override defaults per-run.
    """
    if chunker_name not in CHUNKER_REGISTRY:
        raise ValueError(
            f"Unknown chunker: '{chunker_name}'. "
            f"Available: {list(CHUNKER_REGISTRY.keys())}"
        )

    return CHUNKER_REGISTRY[chunker_name](docs, **kwargs)

def chunk_all_strategies(
    docs: List[LangChainDocument],
) -> Dict[str, List[LangChainDocument]]:
    """
    Run all chunking strategies over the same document set in one shot.
    Pre-building all variants at ingestion time means retrieval strategies
    don't pay the chunking cost at query time.
    """
    logger.info("Running all chunking strategies...")
    results = {}

    for name in ChunkerName.ALL:
        logger.info(f"Running chunker: {name}")
        try:
            chunks = chunk_documents(docs, chunker_name=name)
            results[name] = chunks
            logger.success(f"{name}: {len(chunks)} chunks")
        except Exception as e:
            logger.error(f"Chunker {name} failed: {e}")
            results[name] = []

    return results

def get_chunk_stats(chunks: List[LangChainDocument]) -> Dict[str, Any]:
    """Compute length distribution stats over a chunk list for dashboard display."""
    if not chunks:
        return {
            "total_chunks": 0,
            "avg_chunk_length": 0,
            "min_chunk_length": 0,
            "max_chunk_length": 0,
            "std_chunk_length": 0,
        }

    lengths = [len(c.page_content) for c in chunks]

    return {
        "total_chunks": len(chunks),
        "avg_chunk_length": round(float(np.mean(lengths)), 2),
        "min_chunk_length": int(np.min(lengths)),
        "max_chunk_length": int(np.max(lengths)),
        "std_chunk_length": round(float(np.std(lengths)), 2),
        "chunker": chunks[0].metadata.get("chunker", "unknown"),
    }
