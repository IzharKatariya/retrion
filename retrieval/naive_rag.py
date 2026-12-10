import time
from typing import List, Dict, Any, Optional, Tuple
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_not_exception_type

from langchain.schema import Document as LangChainDocument
from langchain.prompts import PromptTemplate

from configs.settings import get_settings, ChunkerName
from storage.chroma_store import similarity_search
from ingestion.embedder import get_collection_name

settings = get_settings()

NAIVE_RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful assistant. Use ONLY the provided context
to answer the question. If the answer is not in the context, say
"I don't have enough information to answer this question."

Context:
{context}

Question: {question}

Answer:""",
)

_llm = None

def get_llm(max_tokens: Optional[int] = None, temperature: Optional[float] = None):
    """
    Shared LLM singleton supporting both local Ollama and Groq cloud inference.
    When called with default args, returns the cached singleton.
    When called with custom max_tokens/temperature (e.g. evaluators),
    builds a fresh configured instance without mutating the retrieval singleton.
    """
    global _llm

    use_singleton = max_tokens is None and temperature is None
    if use_singleton and _llm is not None:
        return _llm

    provider = settings.llm_provider.lower()
    temp = settings.llm_temperature if temperature is None else temperature
    tokens = settings.llm_max_tokens if max_tokens is None else max_tokens

    if provider == "groq":
        from langchain_groq import ChatGroq

        if not settings.groq_api_key:
            raise ValueError("LLM_PROVIDER=groq requires GROQ_API_KEY in .env")

        logger.info(f"Initializing Groq LLM | model={settings.groq_model}")
        instance = ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            temperature=temp,
            max_tokens=tokens,
        )
        logger.success(f"Groq LLM ready: {settings.groq_model}")
    else:
        from langchain_community.llms import Ollama

        logger.info(
            f"Initializing Ollama LLM | "
            f"model={settings.ollama_model} "
            f"base_url={settings.ollama_base_url}"
        )
        instance = Ollama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=temp,
            num_predict=tokens,
        )
        logger.success(f"Ollama LLM ready: {settings.ollama_model}")

    if use_singleton:
        _llm = instance
    return instance

def reset_llm() -> None:
    """Clear the cached LLM singleton (useful in tests or config reloads)."""
    global _llm
    _llm = None

@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1.5, min=2, max=16),
    retry=retry_if_not_exception_type((ValueError, TypeError)),
)
def invoke_llm(prompt_text: str, llm=None) -> str:
    """
    Invoke the active LLM with exponential-backoff retries for transient
    rate-limit/network errors (e.g. Groq 429s) and return a plain string.
    """
    client = llm or get_llm()
    response = client.invoke(prompt_text)
    if hasattr(response, "content"):
        return str(response.content).strip()
    return str(response).strip()

def retrieve(
    query: str,
    chunker_name: str = ChunkerName.RECURSIVE,
    top_k: Optional[int] = None,
) -> Tuple[List[LangChainDocument], float]:
    """Dense vector retrieval against the chunker's ChromaDB collection."""
    top_k = top_k or settings.top_k

    start = time.time()
    try:
        docs = similarity_search(
            query=query,
            collection_name=get_collection_name(chunker_name),
            top_k=top_k,
        )
        latency_ms = (time.time() - start) * 1000

        logger.debug(
            f"Naive retrieve | chunker={chunker_name} "
            f"k={top_k} | docs={len(docs)} "
            f"| latency={latency_ms:.1f}ms"
        )
        return docs, latency_ms

    except Exception as e:
        logger.error(f"Naive retrieval failed: {e}")
        raise

def generate(
    query: str,
    contexts: List[LangChainDocument],
) -> Tuple[str, float, int, int]:
    """Format retrieved docs into a prompt and generate via active LLM."""
    context_text = "\n\n---\n\n".join([
        f"\n{doc.page_content}"
        for doc in contexts
    ])

    prompt_text = NAIVE_RAG_PROMPT.format(
        context=context_text,
        question=query,
    )

    input_tokens = len(prompt_text) // 4

    start = time.time()
    try:
        answer = invoke_llm(prompt_text)
        latency_ms = (time.time() - start) * 1000
        output_tokens = len(answer) // 4

        logger.debug(
            f"Naive generate | "
            f"input_tokens~{input_tokens} "
            f"output_tokens~{output_tokens} "
            f"latency={latency_ms:.1f}ms"
        )
        return answer, latency_ms, input_tokens, output_tokens

    except Exception as e:
        logger.error(f"Naive generation failed: {e}")
        raise

def run(
    query: str,
    chunker_name: str = ChunkerName.RECURSIVE,
    top_k: Optional[int] = None,
    ground_truth: Optional[str] = None,
) -> Dict[str, Any]:
    """Full naive RAG pipeline for a single query."""
    logger.info(f"Naive RAG | query='{query[:60]}...' chunker={chunker_name}")

    total_start = time.time()

    docs, retrieval_latency = retrieve(query=query, chunker_name=chunker_name, top_k=top_k)

    if not docs:
        logger.warning("Naive RAG: no documents retrieved")
        return _empty_result(query, chunker_name, ground_truth)

    answer, generation_latency, input_tokens, output_tokens = generate(
        query=query,
        contexts=docs,
    )

    total_latency_ms = (time.time() - total_start) * 1000

    logger.success(
        f"Naive RAG complete | "
        f"latency={total_latency_ms:.0f}ms "
        f"tokens={input_tokens + output_tokens}"
    )

    return {
        "query": query,
        "answer": answer,
        "contexts": [doc.page_content for doc in docs],
        "context_docs": docs,
        "ground_truth": ground_truth,
        "strategy": "naive_rag",
        "chunker": chunker_name,
        "latency_ms": round(total_latency_ms, 2),
        "retrieval_latency_ms": round(retrieval_latency, 2),
        "generation_latency_ms": round(generation_latency, 2),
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
        tqdm(zip(queries, ground_truths), total=len(queries), desc="Naive RAG")
        if show_progress
        else zip(queries, ground_truths)
    )

    for query, gt in iterator:
        try:
            results.append(run(query=query, chunker_name=chunker_name, top_k=top_k, ground_truth=gt))
        except Exception as e:
            logger.error(f"Naive RAG batch failed on query '{query[:40]}': {e}")
            results.append(_empty_result(query, chunker_name, gt))

    logger.success(f"Naive RAG batch complete | {len(results)}/{len(queries)} queries processed")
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
        "strategy": "naive_rag",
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
        "name": "Naive RAG",
        "strategy_id": "naive_rag",
        "description": (
            "Basic dense retrieval. Embeds query using BGE-large, "
            "finds top-k similar chunks in ChromaDB via cosine similarity, "
            "passes context directly to the LLM for generation."
        ),
        "retrieval": "Dense vector (cosine similarity)",
        "reranking": "None",
        "llm": settings.active_llm_model,
        "embedding_model": settings.embedding_model,
        "strengths": [
            "Fastest pipeline",
            "Lowest latency",
            "Simple and predictable",
        ],
        "weaknesses": [
            "No keyword matching",
            "Sensitive to query phrasing",
            "No diversity in retrieved chunks",
        ],
    }
