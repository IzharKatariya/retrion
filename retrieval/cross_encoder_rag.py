import time
from typing import List, Dict, Any, Optional, Tuple
from loguru import logger

from langchain.schema import Document as LangChainDocument
from langchain.prompts import PromptTemplate
from sentence_transformers import CrossEncoder

from configs.settings import get_settings, ChunkerName
from storage.chroma_store import similarity_search
from ingestion.embedder import get_collection_name
from retrieval.naive_rag import invoke_llm

settings = get_settings()

CROSS_ENCODER_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a precise and factual assistant.
Use ONLY the provided context to answer the question.
The context has been carefully re-ranked using a cross-encoder
model for maximum relevance to your specific question.
If the answer is not in the context, say
"I don't have enough information to answer this question."

Context:
{context}

Question: {question}

Answer:""",
)

_cross_encoder: Optional[CrossEncoder] = None

def get_cross_encoder() -> CrossEncoder:
    """
    CrossEncoder singleton. MiniLM-L-6 is fast enough for top-20 reranking
    on CPU without meaningful latency regression vs. the bi-encoder stage.
    """
    global _cross_encoder

    if _cross_encoder is None:
        logger.info(f"Loading cross-encoder: {settings.cross_encoder_model}")
        _cross_encoder = CrossEncoder(
            settings.cross_encoder_model,
            max_length=512,
            device="cpu",
        )
        logger.success(f"Cross-encoder ready: {settings.cross_encoder_model}")

    return _cross_encoder

def biencoder_retrieve(
    query: str,
    chunker_name: str,
    candidate_k: int,
) -> Tuple[List[LangChainDocument], float]:
    """
    First-stage retrieval: fast approximate search to build the candidate pool.
    candidate_k should be generously larger than top_k — the cross-encoder
    can only rescue documents that made it into this pool.
    """
    collection_name = get_collection_name(chunker_name)

    start = time.time()
    docs = similarity_search(
        query=query,
        collection_name=collection_name,
        top_k=candidate_k,
    )
    latency_ms = (time.time() - start) * 1000

    logger.debug(
        f"Bi-encoder | chunker={chunker_name} "
        f"candidate_k={candidate_k} "
        f"retrieved={len(docs)} "
        f"latency={latency_ms:.1f}ms"
    )
    return docs, latency_ms

def cross_encoder_rerank(
    query: str,
    candidates: List[LangChainDocument],
    top_k: int,
) -> Tuple[List[Tuple[LangChainDocument, float]], float]:
    """
    Second-stage reranking: joint (query, passage) scoring via cross-encoder.

    Unlike bi-encoders, the cross-encoder attends over both query and passage
    simultaneously, catching relevance signals that independent encodings miss —
    at the cost of O(n) inference that can't be precomputed. batch_size=16
    keeps GPU/CPU memory bounded when candidate pools are large.
    """
    if not candidates:
        return [], 0.0

    cross_encoder = get_cross_encoder()
    pairs = [[query, doc.page_content] for doc in candidates]

    logger.info(f"Cross-encoder re-ranking {len(pairs)} candidates → top {top_k}")

    start = time.time()
    try:
        scores = cross_encoder.predict(pairs, batch_size=16, show_progress_bar=False)
        latency_ms = (time.time() - start) * 1000
    except Exception as e:
        logger.error(f"Cross-encoder scoring failed: {e}")
        raise

    doc_score_pairs = sorted(zip(candidates, scores.tolist()), key=lambda x: x[1], reverse=True)
    top_results = doc_score_pairs[:top_k]

    logger.debug(
        f"Cross-encoder rerank complete | "
        f"candidates={len(candidates)} → top={len(top_results)} | "
        f"score_range=[{scores.min():.3f}, {scores.max():.3f}] | "
        f"latency={latency_ms:.1f}ms"
    )

    return top_results, latency_ms

def retrieve(
    query: str,
    chunker_name: str = ChunkerName.RECURSIVE,
    top_k: Optional[int] = None,
    candidate_multiplier: int = 4,
) -> Tuple[List[LangChainDocument], Dict[str, Any]]:
    """
    Two-stage retrieval: bi-encoder for speed, cross-encoder for precision.

    candidate_multiplier controls the recall/latency trade-off — higher values
    give the cross-encoder more to work with but increase scoring time linearly.
    4x is a reasonable default for most corpora.
    """
    top_k = top_k or settings.top_k
    candidate_k = top_k * candidate_multiplier

    metadata: Dict[str, Any] = {
        "chunker": chunker_name,
        "top_k": top_k,
        "candidate_k": candidate_k,
        "candidate_multiplier": candidate_multiplier,
    }

    candidates, biencoder_latency = biencoder_retrieve(
        query=query,
        chunker_name=chunker_name,
        candidate_k=candidate_k,
    )
    metadata["biencoder_latency_ms"] = round(biencoder_latency, 2)
    metadata["num_candidates"] = len(candidates)

    if not candidates:
        logger.warning("Cross-encoder RAG: bi-encoder returned no candidates")
        return [], metadata

    reranked, rerank_latency = cross_encoder_rerank(
        query=query,
        candidates=candidates,
        top_k=top_k,
    )
    metadata["rerank_latency_ms"] = round(rerank_latency, 2)

    final_docs = []
    scores = []
    for doc, score in reranked:

        doc.metadata["cross_encoder_score"] = round(float(score), 4)
        final_docs.append(doc)
        scores.append(float(score))

    metadata.update({
        "cross_encoder_scores": scores,
        "score_mean": round(sum(scores) / len(scores), 4) if scores else 0.0,
        "score_max": round(max(scores), 4) if scores else 0.0,
        "score_min": round(min(scores), 4) if scores else 0.0,
        "num_docs_retrieved": len(final_docs),
    })

    logger.info(
        f"Cross-encoder retrieve | chunker={chunker_name} "
        f"candidates={len(candidates)} → final={len(final_docs)} | "
        f"score_range=[{metadata['score_min']}, {metadata['score_max']}]"
    )

    return final_docs, metadata

def generate(
    query: str,
    contexts: List[LangChainDocument],
) -> Tuple[str, float, int, int]:
    """
    Generate from cross-encoder reranked context.
    Including rank and score in the prompt gives the LLM an explicit
    signal about which passages to trust most when they conflict.
    """
    context_parts = []
    for i, doc in enumerate(contexts):
        score = doc.metadata.get("cross_encoder_score", "N/A")
        source = doc.metadata.get("source_file", "unknown")
        chunk_idx = doc.metadata.get("chunk_index", "?")
        context_parts.append(
            f"[Rank {i+1} | Relevance: {score} | "
            f"Source: {source} | Chunk: {chunk_idx}]\n"
            f"{doc.page_content}"
        )

    context_text = "\n\n---\n\n".join(context_parts)
    prompt_text = CROSS_ENCODER_PROMPT.format(context=context_text, question=query)
    input_tokens = len(prompt_text) // 4

    start = time.time()
    answer = invoke_llm(prompt_text)
    latency_ms = (time.time() - start) * 1000
    output_tokens = len(answer) // 4

    logger.debug(
        f"Cross-encoder generate | "
        f"input_tokens~{input_tokens} "
        f"output_tokens~{output_tokens} "
        f"latency={latency_ms:.1f}ms"
    )

    return answer, latency_ms, input_tokens, output_tokens

def run(
    query: str,
    chunker_name: str = ChunkerName.RECURSIVE,
    top_k: Optional[int] = None,
    ground_truth: Optional[str] = None,
    candidate_multiplier: int = 4,
) -> Dict[str, Any]:
    """
    Full Cross-Encoder RAG pipeline:
        query → bi-encoder (4x candidates) → cross-encoder rerank → LLM generation

    The two-stage design keeps latency manageable: the bi-encoder handles
    the full corpus cheaply, and the cross-encoder only scores the shortlist.
    """
    logger.info(
        f"Cross-Encoder RAG | query='{query[:60]}...' "
        f"chunker={chunker_name} "
        f"candidate_mult={candidate_multiplier}"
    )

    total_start = time.time()

    try:
        docs, retrieval_meta = retrieve(
            query=query,
            chunker_name=chunker_name,
            top_k=top_k,
            candidate_multiplier=candidate_multiplier,
        )
    except Exception as e:
        logger.error(f"Cross-encoder retrieval failed: {e}")
        return _empty_result(query, chunker_name, ground_truth)

    if not docs:
        logger.warning("Cross-encoder RAG: no documents after re-ranking")
        return _empty_result(query, chunker_name, ground_truth)

    answer, gen_latency, input_tokens, output_tokens = generate(query=query, contexts=docs)

    total_latency_ms = (time.time() - total_start) * 1000
    retrieval_latency_ms = (
        retrieval_meta.get("biencoder_latency_ms", 0)
        + retrieval_meta.get("rerank_latency_ms", 0)
    )

    logger.success(
        f"Cross-encoder RAG complete | "
        f"latency={total_latency_ms:.0f}ms "
        f"tokens={input_tokens + output_tokens} "
        f"score_max={retrieval_meta.get('score_max', 0):.3f}"
    )

    return {
        "query": query,
        "answer": answer,
        "contexts": [doc.page_content for doc in docs],
        "context_docs": docs,
        "ground_truth": ground_truth,
        "strategy": "cross_encoder_rag",
        "chunker": chunker_name,
        "latency_ms": round(total_latency_ms, 2),
        "retrieval_latency_ms": round(retrieval_latency_ms, 2),
        "generation_latency_ms": round(gen_latency, 2),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "cost_usd": 0.0,
        "num_docs_retrieved": len(docs),
        "cross_encoder_scores": retrieval_meta.get("cross_encoder_scores", []),
        "metadata": {
            "chunker": chunker_name,
            "top_k": top_k or settings.top_k,
            "candidate_k": retrieval_meta.get("candidate_k"),
            "candidate_multiplier": candidate_multiplier,
            "model": settings.active_llm_model,
            "provider": settings.llm_provider,
            "cross_encoder_model": settings.cross_encoder_model,
            "biencoder_latency_ms": retrieval_meta.get("biencoder_latency_ms", 0),
            "rerank_latency_ms": retrieval_meta.get("rerank_latency_ms", 0),
            "score_mean": retrieval_meta.get("score_mean", 0),
            "score_max": retrieval_meta.get("score_max", 0),
            "score_min": retrieval_meta.get("score_min", 0),
        },
    }

def run_batch(
    queries: List[str],
    chunker_name: str = ChunkerName.RECURSIVE,
    top_k: Optional[int] = None,
    ground_truths: Optional[List[str]] = None,
    candidate_multiplier: int = 4,
    show_progress: bool = True,
) -> List[Dict[str, Any]]:
    """Batch execution for the benchmarker. Failed queries produce zeroed results."""
    from tqdm import tqdm

    ground_truths = ground_truths or [None] * len(queries)
    results = []

    iterator = (
        tqdm(zip(queries, ground_truths), total=len(queries), desc="Cross-Encoder RAG")
        if show_progress
        else zip(queries, ground_truths)
    )

    for query, gt in iterator:
        try:
            results.append(run(
                query=query,
                chunker_name=chunker_name,
                top_k=top_k,
                ground_truth=gt,
                candidate_multiplier=candidate_multiplier,
            ))
        except Exception as e:
            logger.error(f"Cross-encoder RAG batch failed on query '{query[:40]}': {e}")
            results.append(_empty_result(query, chunker_name, gt))

    logger.success(
        f"Cross-encoder RAG batch complete | "
        f"{len(results)}/{len(queries)} queries processed"
    )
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
        "strategy": "cross_encoder_rag",
        "chunker": chunker_name,
        "latency_ms": 0.0,
        "retrieval_latency_ms": 0.0,
        "generation_latency_ms": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
        "num_docs_retrieved": 0,
        "cross_encoder_scores": [],
        "metadata": {},
    }

def get_pipeline_info() -> Dict[str, Any]:
    """Metadata for the dashboard strategies panel."""
    return {
        "name": "Cross-Encoder RAG",
        "strategy_id": "cross_encoder_rag",
        "description": (
            "Two-stage retrieval. First stage uses fast bi-encoder "
            "to fetch a large candidate pool. Second stage uses a "
            "cross-encoder (ms-marco-MiniLM-L-6-v2) to jointly score "
            "each (query, passage) pair for precise relevance ranking."
        ),
        "retrieval": (
            "Bi-encoder dense search (4x candidates) → "
            "Cross-encoder joint re-ranking"
        ),
        "reranking": "Cross-encoder (ms-marco-MiniLM-L-6-v2)",
        "llm": settings.active_llm_model,
        "embedding_model": settings.embedding_model,
        "cross_encoder_model": settings.cross_encoder_model,
        "strengths": [
            "Most accurate relevance scoring",
            "Handles complex multi-part queries well",
            "Cross-encoder scores are interpretable",
        ],
        "weaknesses": [
            "Re-ranking adds latency (scales with candidate pool)",
            "Cannot pre-compute document representations",
            "Higher memory usage for large candidate pools",
        ],
    }
