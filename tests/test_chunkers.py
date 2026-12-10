import pytest
from langchain_core.documents import Document

from ingestion.chunkers import (
    chunk_documents,
    fixed_chunker,
    get_chunk_stats,
    recursive_chunker,
)

@pytest.fixture
def sample_docs():
    paragraph = (
        "Retrieval-Augmented Generation combines dense vector retrieval with "
        "large language model generation to reduce hallucinations and ground "
        "answers in domain-specific corpora. Hybrid search merges BM25 lexical "
        "matching with semantic embeddings via Reciprocal Rank Fusion. "
    )
    long_text = "\n\n".join(f"Section {i}: {paragraph * 3}" for i in range(1, 8))
    return [Document(page_content=long_text, metadata={"source": "rag_guide.txt"})]

def test_fixed_chunker_splits_long_document(sample_docs):
    chunks = fixed_chunker(sample_docs)
    assert len(chunks) > 1
    assert all(chunk.page_content.strip() for chunk in chunks)
    assert all(chunk.metadata.get("source") == "rag_guide.txt" for chunk in chunks)

def test_recursive_chunker_splits_long_document(sample_docs):
    chunks = recursive_chunker(sample_docs)
    assert len(chunks) > 1
    assert all(chunk.page_content.strip() for chunk in chunks)
    assert all(chunk.metadata.get("source") == "rag_guide.txt" for chunk in chunks)

def test_chunk_documents_dispatcher(sample_docs):
    fixed = chunk_documents(sample_docs, "fixed")
    recursive = chunk_documents(sample_docs, "recursive")
    assert len(fixed) > 0
    assert len(recursive) > 0

def test_chunk_documents_rejects_unknown_strategy(sample_docs):
    with pytest.raises(ValueError):
        chunk_documents(sample_docs, "nonexistent_chunker")

def test_get_chunk_stats_returns_valid_summary(sample_docs):
    chunks = recursive_chunker(sample_docs)
    stats = get_chunk_stats(chunks)
    assert isinstance(stats, dict)
    assert stats.get("total_chunks", stats.get("count", 0)) == len(chunks)

def test_get_chunk_stats_empty_list():
    stats = get_chunk_stats([])
    assert isinstance(stats, dict)
