import time
from typing import List, Dict, Any, Optional, Tuple
from loguru import logger
import numpy as np

from langchain.schema import Document as LangChainDocument
from langchain.prompts import PromptTemplate

from configs.settings import get_settings, ChunkerName
from storage.chroma_store import search_by_vector
from ingestion.embedder import get_collection_name, embed_query, embed_texts
from retrieval.naive_rag import invoke_llm

settings = get_settings()

HYDE_HYPOTHETICAL_PROMPT = PromptTemplate(
    input_variables=["question"],
    template="""Write a concise, factual passage that directly answers the question below.
Write in the style of an authoritative technical reference document (3-5 sentences).
Do not mention that this is hypothetical.

Question: {question}

Passage:""",
)

HYDE_RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a precise and factual assistant.
Use ONLY the provided context to answer the question.
If the answer is not in the context, say
"I don't have enough information to answer this question."

Context:
{context}

Question: {question}

Answer:""",
)

def generate_hypothetical_docs(
    query: str,
    num_hypothetical: Optional[int] = None,
) -> Tuple[List[str], float, int, int]:
    """
    Generate N hypothetical answer passages for the query.
    Embedding answer-like text bridges the lexical/semantic gap between
    short user questions and dense reference passages.
    """
    n = num_hypothetical or settings.hyde_num_hypothetical
    prompt_text = HYDE_HYPOTHETICAL_PROMPT.format(question=query)
    per_call_in = len(prompt_text) // 4

    hypothetical_docs: List[str] = []
    total_input_tokens = 0
    total_output_tokens = 0

    start = time.time()
    for i in range(n):
        try:
            doc_text = invoke_llm(prompt_text)
            if doc_text:
                hypothetical_docs.append(doc_text)
                total_input_tokens += per_call_in
                total_output_tokens += len(doc_text) // 4
        except Exception as e:
            logger.warning(f"HyDE hypothetical doc {i + 1}/{n} failed: {e}")

    latency_ms = (time.time() - start) * 1000
    logger.debug(
        f"HyDE generated {len(hypothetical_docs)}/{n} docs | "
        f"latency={latency_ms:.1f}ms | tokens~{total_input_tokens + total_output_tokens}"
    )
    return hypothetical_docs, latency_ms, total_input_tokens, total_output_tokens

def compute_hyde_embedding(
    query: str,
    hypothetical_docs: List[str],
    query_weight: float = 0.3,
) -> Tuple[List[float], float]:
    """
    Average hypothetical document embeddings, blend with the original query
    embedding to prevent topic drift, and L2-normalize for cosine search.
    """
    start = time.time()
    query_vec = np.array(embed_query(query), dtype=np.float32)

    if hypothetical_docs:
        hyp_vecs = np.array(embed_texts(hypothetical_docs), dtype=np.float32)
        mean_hyp_vec = hyp_vecs.mean(axis=0)
        blended = (1.0 - query_weight) * mean_hyp_vec + query_weight * query_vec
    else:
        blended = query_vec

    norm = float(np.linalg.norm(blended))
    if norm > 0:
        blended = blended / norm

    latency_ms = (time.time() - start) * 1000
    return blended.tolist(), latency_ms

def retrieve(
    query: str,
    chunker_name: str = ChunkerName.RECURSIVE,
    top_k: Optional[int] = None,
    num_hypothetical: Optional[int] = None,
) -> Tuple[List[LangChainDocument], Dict[str, Any]]:
    """
    HyDE retrieval: generate hypothetical docs -> average/blend embeddings -> vector search.
    Exposes sub-stage latencies and token counts for cost_tracker.py.
    """
    top_k = top_k or settings.top_k
    n_hyp = num_hypothetical or settings.hyde_num_hypothetical

    hyp_docs, hyp_gen_ms, hyp_in_tokens, hyp_out_tokens = generate_hypothetical_docs(
        query=query,
        num_hypothetical=n_hyp,
    )

    hyde_vector, embed_ms = compute_hyde_embedding(
        query=query,
        hypothetical_docs=hyp_docs,
    )

    t0 = time.time()
    docs = search_by_vector(
        query_vector=hyde_vector,
        collection_name=get_collection_name(chunker_name),
        top_k=top_k,
    )
    search_ms = (time.time() - t0) * 1000

    meta = {
        "num_hypothetical": len(hyp_docs),
        "hypothetical_docs": hyp_docs,
        "hyp_generation_latency_ms": round(hyp_gen_ms, 2),
        "embed_latency_ms": round(embed_ms, 2),
        "search_latency_ms": round(search_ms, 2),
        "hyp_input_tokens": hyp_in_tokens,
        "hyp_output_tokens": hyp_out_tokens,
    }

    logger.debug(
        f"HyDE retrieve | chunker={chunker_name} docs={len(docs)} "
        f"| hyp={hyp_gen_ms:.0f}ms embed={embed_ms:.0f}ms search={search_ms:.0f}ms"
    )
    return docs, meta

def generate(
    query: str,
    contexts: List[LangChainDocument],
) -> Tuple[str, float, int, int]:
    """Generate final grounded answer from HyDE-retrieved contexts."""
    context_text = "\n\n---\n\n".join([
        f"[Source: {doc.metadata.get('source_file', 'unknown')} "
        f"| Chunk: {doc.metadata.get('chunk_index', '?')}]\n"
        f"{doc.page_content}"
        for doc in contexts
    ])

    prompt_text = HYDE_RAG_PROMPT.format(context=context_text, question=query)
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
    num_hypothetical: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Full HyDE RAG pipeline:
        query -> N hypothetical answers -> averaged BGE vector -> ChromaDB -> LLM answer

    Total input/output tokens include both hypothetical generation and final answer
    so cost_tracker.calculate_hyde_cost() can split them cleanly.
    """
    logger.info(f"HyDE RAG | query='{query[:60]}...' chunker={chunker_name}")

    total_start = time.time()

    docs, retrieval_meta = retrieve(
        query=query,
        chunker_name=chunker_name,
        top_k=top_k,
        num_hypothetical=num_hypothetical,
    )

    if not docs:
        logger.warning("HyDE RAG: no documents retrieved")
        return _empty_result(query, chunker_name, ground_truth)

    answer, gen_latency, final_in_tokens, final_out_tokens = generate(
        query=query,
        contexts=docs,
    )

    total_latency_ms = (time.time() - total_start) * 1000
    retrieval_latency_ms = (
        retrieval_meta["hyp_generation_latency_ms"]
        + retrieval_meta["embed_latency_ms"]
        + retrieval_meta["search_latency_ms"]
    )

    total_input_tokens = retrieval_meta["hyp_input_tokens"] + final_in_tokens
    total_output_tokens = retrieval_meta["hyp_output_tokens"] + final_out_tokens

    logger.success(
        f"HyDE RAG complete | "
        f"latency={total_latency_ms:.0f}ms "
        f"tokens={total_input_tokens + total_output_tokens}"
    )

    return {
        "query": query,
        "answer": answer,
        "contexts": [doc.page_content for doc in docs],
        "context_docs": docs,
        "ground_truth": ground_truth,
        "strategy": "hyde_rag",
        "chunker": chunker_name,
        "latency_ms": round(total_latency_ms, 2),
        "retrieval_latency_ms": round(retrieval_latency_ms, 2),
        "generation_latency_ms": round(gen_latency, 2),
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "total_tokens": total_input_tokens + total_output_tokens,
        "cost_usd": 0.0,
        "num_docs_retrieved": len(docs),
        "metadata": {
            "chunker": chunker_name,
            "top_k": top_k or settings.top_k,
            "model": settings.active_llm_model,
            "provider": settings.llm_provider,
            "num_hypothetical": retrieval_meta["num_hypothetical"],
            "hyp_generation_latency_ms": retrieval_meta["hyp_generation_latency_ms"],
            "embed_latency_ms": retrieval_meta["embed_latency_ms"],
            "search_latency_ms": retrieval_meta["search_latency_ms"],
            "hyp_input_tokens": retrieval_meta["hyp_input_tokens"],
            "hyp_output_tokens": retrieval_meta["hyp_output_tokens"],
        },
    }

def run_batch(
    queries: List[str],
    chunker_name: str = ChunkerName.RECURSIVE,
    top_k: Optional[int] = None,
    ground_truths: Optional[List[str]] = None,
    num_hypothetical: Optional[int] = None,
    show_progress: bool = True,
) -> List[Dict[str, Any]]:
    """Batch execution for the benchmarker."""
    from tqdm import tqdm

    ground_truths = ground_truths or [None] * len(queries)
    results = []

    iterator = (
        tqdm(zip(queries, ground_truths), total=len(queries), desc="HyDE RAG")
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
                num_hypothetical=num_hypothetical,
            ))
        except Exception as e:
            logger.error(f"HyDE RAG batch failed on query '{query[:40]}': {e}")
            results.append(_empty_result(query, chunker_name, gt))

    logger.success(f"HyDE RAG batch complete | {len(results)}/{len(queries)} queries processed")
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
        "strategy": "hyde_rag",
        "chunker": chunker_name,
        "latency_ms": 0.0,
        "retrieval_latency_ms": 0.0,
        "generation_latency_ms": 0.0,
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
        "name": "HyDE RAG",
        "strategy_id": "hyde_rag",
        "description": (
            "Hypothetical Document Embeddings. Generates N hypothetical "
            "answer passages with the LLM, averages and blends their BGE "
            "embeddings with the query embedding, then searches ChromaDB."
        ),
        "retrieval": "Hypothetical doc generation → blended BGE centroid → vector search",
        "reranking": "None",
        "llm": settings.active_llm_model,
        "embedding_model": settings.embedding_model,
        "strengths": [
            "Bridges vocabulary mismatch between short queries and long documents",
            "Strong on abstract or conceptual questions",
            "Works without retraining the embedding model",
        ],
        "weaknesses": [
            "Highest latency and token usage (N+1 LLM calls per query)",
            "Risk of query drift if hypothetical answers hallucinate",
            "Overkill for exact-keyword lookups",
        ],
    }
