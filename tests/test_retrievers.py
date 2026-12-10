from fastapi.testclient import TestClient

from api.main import app
from retrieval import cross_encoder_rag, hybrid_rag, hyde_rag, naive_rag

client = TestClient(app)

def test_all_four_strategies_expose_pipeline_info():
    expected = {
        "naive_rag": naive_rag,
        "hybrid_rag": hybrid_rag,
        "hyde_rag": hyde_rag,
        "cross_encoder_rag": cross_encoder_rag,
    }
    for strategy_id, module in expected.items():
        info = module.get_pipeline_info()
        assert info["strategy_id"] == strategy_id
        assert info["name"]
        assert info["description"]
        assert info["retrieval"]
        assert info["reranking"]

def test_list_strategies_endpoint():
    res = client.get("/strategies/")
    assert res.status_code == 200
    body = res.json()
    assert body["total"] == 4
    ids = {s["strategy_id"] for s in body["strategies"]}
    assert ids == {"naive_rag", "hybrid_rag", "hyde_rag", "cross_encoder_rag"}

def test_unknown_strategy_returns_404():
    res = client.get("/strategies/does_not_exist")
    assert res.status_code == 404

def test_query_validation_rejects_empty_query_and_bad_chunker():
    r_empty = client.post("/strategies/naive_rag/query", params={"query": "   ", "chunker": "recursive"})
    assert r_empty.status_code == 422

    r_chunker = client.post("/strategies/naive_rag/query", params={"query": "What is RAG?", "chunker": "invalid"})
    assert r_chunker.status_code == 422

def test_single_query_endpoint_with_mocked_pipeline(monkeypatch):
    def fake_run(query, chunker_name="recursive", top_k=None, ground_truth=None):
        return {
            "query": query,
            "answer": "RAG grounds LLM outputs using retrieved documents.",
            "contexts": ["RAG combines retrieval with generation."],
            "latency_ms": 145.5,
            "retrieval_latency_ms": 25.0,
            "generation_latency_ms": 120.5,
            "input_tokens": 120,
            "output_tokens": 20,
            "total_tokens": 140,
            "cost_usd": 0.0,
            "metadata": {"mock": True},
        }

    monkeypatch.setattr(naive_rag, "run", fake_run)

    res = client.post(
        "/strategies/naive_rag/query",
        params={"query": "What is RAG?", "chunker": "recursive", "evaluate": "false"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["strategy"] == "naive_rag"
    assert body["num_contexts"] == 1
    assert body["total_tokens"] == 140
    assert "RAG grounds" in body["answer"]

def test_metrics_descriptions_endpoint():
    res = client.get("/strategies/metrics/descriptions")
    assert res.status_code == 200
    body = res.json()
    assert "ragas" in body
    assert "trulens" in body

def test_invoke_llm_retries_on_transient_error():
    from retrieval.naive_rag import invoke_llm

    class FlakyLLM:
        def __init__(self):
            self.calls = 0

        def invoke(self, prompt):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("429 Too Many Requests")
            return type("Msg", (), {"content": "recovered answer"})()

    flaky = FlakyLLM()
    result = invoke_llm("hello", llm=flaky)
    assert result == "recovered answer"
    assert flaky.calls == 2
