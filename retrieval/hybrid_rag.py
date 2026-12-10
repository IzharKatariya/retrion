import time
from typing import List, Dict, Any, Optional, Tuple
from loguru import logger
import numpy as np

from langchain.schema import Document as LangChainDocument
from langchain.prompts import PromptTemplate
from rank_bm25 import BM25Okapi
import nltk

from configs.settings import get_settings, ChunkerName
from storage.chroma_store import (
    similarity_search_with_scores,
    mmr_search,
    get_vectorstore_for_chunker,
)
from ingestion.embedder import get_collection_name, embed_texts
from retrieval.naive_rag import invoke_llm

settings = get_settings()

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)

HYBRID_RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a precise and factual assistant.
Use ONLY the provided context to answer the question.
The context has been carefully selected using both keyword
and semantic search for maximum relevance.
If the answer is not in the context, say
"I don't have enough information to answer this question."

Context:
{context}

Question: {question}

Answer:""",
)

_bm25_cache: Dict[str, Tuple[BM25Okapi, List[LangChainDocument]]] = {}

def clear_bm25_cache(chunker_name: Optional[str] = None) -> None:
    """Invalidate cached BM25 indices after ingestion or collection reset."""
    if chunker_name:
        _bm25_cache.pop(chunker_name, None)
        logger.info(f"Cleared BM25 cache for chunker: {chunker_name}")
    else:
        _bm25_cache.clear()
        logger.info("Cleared all BM25 caches")

def _tokenize(text: str) -> List[str]:
    return nltk.word_tokenize(text.lower())

def build_bm25_index(
    chunker_name: str,
    force_rebuild: bool = False,
) -> Tuple[BM25Okapi, List[LangChainDocument]]:
    """Build and cache an in-memory BM25 index over a ChromaDB collection."""
    if chunker_name in _bm25_cache and not force_rebuild:
        logger.debug(f"BM25 cache hit: {chunker_name}")
        return _bm25_cache[chunker_name]

    logger.info(f"Building BM25 index for chunker: {chunker_name}")
    start = time.time()

    vectorstore = get_vectorstore_for_chunker(chunker_name)
    raw = vectorstore._collection.get(include=["documents", "metadatas"])
    texts = raw.get("documents", [])
    metadatas = raw.get("metadatas", [])

    if not texts:
        raise ValueError(
            f"Collection for chunker '{chunker_name}' is empty. "
            f"Run ingestion first."
        )

    all_docs = [
        LangChainDocument(page_content=text, metadata=meta or {})
        for text, meta in zip(texts, metadatas)
    ]

    tokenized_corpus = [_tokenize(doc.page_content) for doc in all_docs]
    bm25 = BM25Okapi(tokenized_corpus)

    logger.success(
        f"BM25 index built | chunker={chunker_name} "
        f"| docs={len(all_docs)} | time={time.time() - start:.2f}s"
    )

    _bm25_cache[chunker_name] = (bm25, all_docs)
    return bm25, all_docs

def bm25_retrieve(
    query: str,
    chunker_name: str,
    top_k: int,
) -> List[Tuple[LangChainDocument, float]]:
    """BM25 keyword retrieval with max-normalized scores."""
    bm25, all_docs = build_bm25_index(chunker_name)
    tokenized_query = _tokenize(query)
    scores = bm25.get_scores(tokenized_query)

    max_score = scores.max()
    normalized_scores = scores / max_score if max_score > 0 else scores

    top_indices = np.argsort(normalized_scores)[::-1][:top_k]
    results = [
        (all_docs[i], float(normalized_scores[i]))
        for i in top_indices
        if normalized_scores[i] > 0
    ]

    logger.debug(f"BM25 | chunker={chunker_name} k={top_k} hits={len(results)}")
    return results

def dense_retrieve(
    query: str,
    chunker_name: str,
    top_k: int,
) -> List[Tuple[LangChainDocument, float]]:
    """Dense retrieval with relevance scores for RRF fusion."""
    results = similarity_search_with_scores(
        query=query,
        collection_name=get_collection_name(chunker_name),
        top_k=top_k,
    )
    logger.debug(f"Dense | chunker={chunker_name} k={top_k} hits={len(results)}")
    return results

def reciprocal_rank_fusion(
    bm25_results: List[Tuple[LangChainDocument, float]],
    dense_results: List[Tuple[LangChainDocument, float]],
    bm25_weight: Optional[float] = None,
    dense_weight: Optional[float] = None,
    k: int = 60,
) -> List[Tuple[LangChainDocument, float]]:
    """Merge BM25 and dense result lists via Reciprocal Rank Fusion."""
    bm25_weight = bm25_weight if bm25_weight is not None else settings.bm25_weight
    dense_weight = dense_weight if dense_weight is not None else settings.dense_weight

    fused: Dict[str, Tuple[LangChainDocument, float]] = {}

    def _doc_key(doc: LangChainDocument) -> str:
        return str(hash(doc.page_content[:200]))

    for rank, (doc, _) in enumerate(bm25_results):
        key = _doc_key(doc)
        rrf_score = bm25_weight / (k + rank + 1)
        fused[key] = (fused[key][0], fused[key][1] + rrf_score) if key in fused else (doc, rrf_score)

    for rank, (doc, _) in enumerate(dense_results):
        key = _doc_key(doc)
        rrf_score = dense_weight / (k + rank + 1)
        fused[key] = (fused[key][0], fused[key][1] + rrf_score) if key in fused else (doc, rrf_score)

    merged = sorted(fused.values(), key=lambda x: x[1], reverse=True)

    logger.debug(
        f"RRF fusion | bm25={len(bm25_results)} "
        f"dense={len(dense_results)} "
        f"fused={len(merged)}"
    )
    return merged

def mmr_rerank(
    query: str,
    chunker_name: str,
    top_k: Optional[int] = None,
    fetch_k: Optional[int] = None,
    fused_results: Optional[List[Tuple[LangChainDocument, float]]] = None,
) -> List[LangChainDocument]:
    """
    MMR diversity reranking over the RRF-fused candidate pool.
    Uses normalized RRF scores for relevance (preserving BM25 + dense fusion)
    and BGE cosine similarity between candidates to penalize redundant chunks.
    Falls back to Chroma's native dense MMR only if called without fused_results.
    """
    top_k = top_k or settings.top_k
    fetch_k = fetch_k or (top_k * 4)

    if fused_results is None:
        return mmr_search(
            query=query,
            collection_name=get_collection_name(chunker_name),
            top_k=top_k,
            fetch_k=fetch_k,
            lambda_mult=settings.mmr_lambda,
        )

    candidates = fused_results[:fetch_k]
    if len(candidates) <= top_k:
        return [doc for doc, _ in candidates]

    docs = [doc for doc, _ in candidates]
    raw_scores = np.array([score for _, score in candidates], dtype=np.float32)
    max_score = float(raw_scores.max())
    rel_scores = raw_scores / max_score if max_score > 0 else raw_scores

    embeddings = np.array(embed_texts([d.page_content for d in docs]), dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.where(norms > 0, norms, 1.0)

    sim_matrix = embeddings @ embeddings.T
    lambda_mult = settings.mmr_lambda

    selected_indices: List[int] = [int(np.argmax(rel_scores))]
    remaining_indices = [i for i in range(len(docs)) if i != selected_indices[0]]

    while len(selected_indices) < top_k and remaining_indices:
        best_idx = None
        best_mmr = -float("inf")

        for idx in remaining_indices:
            max_redundancy = float(sim_matrix[idx, selected_indices].max())
            mmr_score = lambda_mult * float(rel_scores[idx]) - (1.0 - lambda_mult) * max_redundancy
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx

        selected_indices.append(best_idx)
        remaining_indices.remove(best_idx)

    selected_docs = [docs[i] for i in selected_indices]
    logger.debug(
        f"MMR over RRF | chunker={chunker_name} "
        f"candidates={len(docs)} -> selected={len(selected_docs)}"
    )
    return selected_docs

def retrieve(
    query: str,
    chunker_name: str = ChunkerName.RECURSIVE,
    top_k: Optional[int] = None,
    bm25_candidates: int = 20,
    dense_candidates: int = 20,
) -> Tuple[List[LangChainDocument], Dict[str, float]]:
    """Full hybrid retrieval: BM25 + Dense -> RRF -> MMR over fused candidates."""
    top_k = top_k or settings.top_k
    latencies = {}

    t0 = time.time()
    bm25_results = bm25_retrieve(query=query, chunker_name=chunker_name, top_k=bm25_candidates)
    latencies["bm25_ms"] = round((time.time() - t0) * 1000, 2)

    t0 = time.time()
    dense_results = dense_retrieve(query=query, chunker_name=chunker_name, top_k=dense_candidates)
    latencies["dense_ms"] = round((time.time() - t0) * 1000, 2)

    t0 = time.time()
    fused_results = reciprocal_rank_fusion(
        bm25_results=bm25_results,
        dense_results=dense_results,
    )
    latencies["rrf_ms"] = round((time.time() - t0) * 1000, 2)

    t0 = time.time()
    final_docs = mmr_rerank(
        query=query,
        chunker_name=chunker_name,
        top_k=top_k,
        fused_results=fused_results,
    )
    latencies["mmr_ms"] = round((time.time() - t0) * 1000, 2)

    if not final_docs and fused_results:
        logger.warning("MMR returned empty — falling back to RRF results")
        final_docs = [doc for doc, _ in fused_results[:top_k]]

    logger.debug(
        f"Hybrid retrieve | chunker={chunker_name} "
        f"final_docs={len(final_docs)} "
        f"latencies={latencies}"
    )
    return final_docs, latencies

def generate(
    query: str,
    contexts: List[LangChainDocument],
) -> Tuple[str, float, int, int]:
    """Generate using the hybrid prompt template."""
    context_text = "\n\n---\n\n".join([
        f"[Source: {doc.metadata.get('source_file', 'unknown')} "
        f"| Chunk: {doc.metadata.get('chunk_index', '?')}]\n"
        f"{doc.page_content}"
        for doc in contexts
    ])

    prompt_text = HYBRID_RAG_PROMPT.format(context=context_text, question=query)
    input_tokens = len(prompt_text) // 4

    start = time.time()
    answer = invoke_llm(prompt_text)
    latency_ms = (time.time() - start) * 1000
    output_tokens = len(answer) // 4

    return answer, latency_ms, input_tokens, output_tokens

def run(
    query: str,
    chunker_name: str = ChunkerName.RECURSIVE,
    top_k: Optional[int] = None,
    ground_truth: Optional[str] = None,
) -> Dict[str, Any]:
    """Full Hybrid RAG pipeline."""
    logger.info(f"Hybrid RAG | query='{query[:60]}...' chunker={chunker_name}")

    total_start = time.time()

    docs, retrieval_latencies = retrieve(query=query, chunker_name=chunker_name, top_k=top_k)

    if not docs:
        logger.warning("Hybrid RAG: no documents retrieved")
        return _empty_result(query, chunker_name, ground_truth)

    answer, gen_latency, input_tokens, output_tokens = generate(query=query, contexts=docs)

    total_latency_ms = (time.time() - total_start) * 1000

    logger.success(
        f"Hybrid RAG complete | "
        f"latency={total_latency_ms:.0f}ms "
        f"tokens={input_tokens + output_tokens}"
    )

    return {
        "query": query,
        "answer": answer,
        "contexts": [doc.page_content for doc in docs],
        "context_docs": docs,
        "ground_truth": ground_truth,
        "strategy": "hybrid_rag",
        "chunker": chunker_name,
        "latency_ms": round(total_latency_ms, 2),
        "retrieval_latency_ms": round(sum(retrieval_latencies.values()), 2),
        "generation_latency_ms": round(gen_latency, 2),
        "retrieval_latency_breakdown": retrieval_latencies,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "cost_usd": 0.0,
        "num_docs_retrieved": len(docs),
        "metadata": {
            "chunker": chunker_name,
            "top_k": top_k or settings.top_k,
            "model": settings.active_llm_model,
            "provider": settings.llm_provider,
            "bm25_weight": settings.bm25_weight,
            "dense_weight": settings.dense_weight,
            "mmr_lambda": settings.mmr_lambda,
        },
    }

def run_batch(
    queries: List[str],
    chunker_name: str = ChunkerName.RECURSIVE,
    top_k: Optional[int] = None,
    ground_truths: Optional[List[str]] = None,
    show_progress: bool = True,
) -> List[Dict[str, Any]]:
    """Batch execution for the benchmarker."""
    from tqdm import tqdm

    ground_truths = ground_truths or [None] * len(queries)
    results = []

    iterator = (
        tqdm(zip(queries, ground_truths), total=len(queries), desc="Hybrid RAG")
        if show_progress
        else zip(queries, ground_truths)
    )

    for query, gt in iterator:
        try:
            results.append(run(query=query, chunker_name=chunker_name, top_k=top_k, ground_truth=gt))
        except Exception as e:
            logger.error(f"Hybrid RAG batch failed on query '{query[:40]}': {e}")
            results.append(_empty_result(query, chunker_name, gt))

    logger.success(f"Hybrid RAG batch complete | {len(results)}/{len(queries)} queries processed")
    return results

def _empty_result(
    query: str,
    chunker_name: str,
    ground_truth: Optional[str],
) -> Dict[str, Any]:
    return {
        "query": query,
        "answer": "",
        "contexts": [],
        "context_docs": [],
        "ground_truth": ground_truth,
        "strategy": "hybrid_rag",
        "chunker": chunker_name,
        "latency_ms": 0.0,
        "retrieval_latency_ms": 0.0,
        "generation_latency_ms": 0.0,
        "retrieval_latency_breakdown": {},
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
        "num_docs_retrieved": 0,
        "metadata": {},
    }

def get_pipeline_info() -> Dict[str, Any]:
    """Metadata for the dashboard strategies panel."""
    return {
        "name": "Hybrid RAG",
        "strategy_id": "hybrid_rag",
        "description": (
            "Combines BM25 keyword search with dense vector retrieval. "
            "Results are fused using Reciprocal Rank Fusion (RRF) then "
            "re-ranked with Maximal Marginal Relevance (MMR) for diversity."
        ),
        "retrieval": "BM25 + Dense Vector → RRF fusion → MMR re-ranking",
        "reranking": "MMR (Maximal Marginal Relevance)",
        "llm": settings.active_llm_model,
        "embedding_model": settings.embedding_model,
        "strengths": [
            "Handles both keyword and semantic queries",
            "RRF is robust to score scale differences",
            "MMR reduces redundant context",
        ],
        "weaknesses": [
            "Higher latency than naive RAG",
            "BM25 index must be built in memory",
            "More hyperparameters to tune",
        ],
    }
