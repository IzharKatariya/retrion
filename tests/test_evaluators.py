import time

from evaluation.cost_tracker import (
    LatencyTimer,
    annotate_results_with_costs,
    calculate_cost,
    calculate_hyde_cost,
    compare_token_efficiency,
    count_prompt_tokens,
    estimate_tokens_from_text,
    format_latency_human,
    format_tokens_human,
    get_latency_breakdown,
    get_latency_summary,
    summarize_costs,
)
from evaluation.ragas_eval import get_metric_descriptions as ragas_descriptions
from evaluation.trulens_eval import get_metric_descriptions as trulens_descriptions

def test_token_estimation():
    assert estimate_tokens_from_text("") == 0
    assert estimate_tokens_from_text("abcd" * 25) == 25
    prompt_tokens = count_prompt_tokens("What is RAG?", ["Context A" * 10], prompt_template_overhead=80)
    assert prompt_tokens > 80

def test_calculate_cost_ollama_is_zero():
    cost = calculate_cost(1000, 500, provider="ollama", model="llama3.1")
    assert cost["is_local"] is True
    assert cost["total_cost_usd"] == 0.0
    assert cost["total_tokens"] == 1500

def test_calculate_cost_groq_is_nonzero():
    cost = calculate_cost(1_000_000, 1_000_000, provider="groq", model="openai/gpt-oss-20b")
    assert cost["is_local"] is False
    assert cost["input_cost_usd"] == 0.17
    assert cost["output_cost_usd"] == 0.36
    assert cost["total_cost_usd"] == 0.53

def test_calculate_hyde_cost_splits_hypothetical_and_final():
    result = {
        "input_tokens": 1200,
        "output_tokens": 400,
        "metadata": {
            "hyp_input_tokens": 400,
            "hyp_output_tokens": 200,
            "num_hypothetical": 1,
        },
    }
    breakdown = calculate_hyde_cost(result, provider="groq", model="openai/gpt-oss-20b")
    assert breakdown["hypothetical_generation"]["input_tokens"] == 400
    assert breakdown["final_answer_generation"]["input_tokens"] == 800
    assert breakdown["total_cost_usd"] > 0.0

def test_summarize_costs_and_efficiency_ranking():
    batch = annotate_results_with_costs([
        {"input_tokens": 400, "output_tokens": 100, "latency_ms": 120.0},
        {"input_tokens": 600, "output_tokens": 200, "latency_ms": 240.0},
    ])
    summary = summarize_costs(batch)
    assert summary["num_queries"] == 2
    assert summary["total_tokens"] == 1300
    assert summary["avg_latency_ms"] == 180.0

    ranked = compare_token_efficiency({
        "hyde_rag": {"avg_total_tokens": 1800, "avg_latency_ms": 900, "total_tokens": 3600, "num_queries": 2},
        "naive_rag": {"avg_total_tokens": 650, "avg_latency_ms": 180, "total_tokens": 1300, "num_queries": 2},
    })
    assert ranked[0]["strategy"] == "naive_rag"
    assert ranked[1]["strategy"] == "hyde_rag"

def test_latency_breakdown_and_p95_summary():
    hybrid_res = {
        "strategy": "hybrid_rag",
        "latency_ms": 500.0,
        "retrieval_latency_ms": 150.0,
        "generation_latency_ms": 350.0,
        "retrieval_latency_breakdown": {"bm25_ms": 5.0, "dense_ms": 40.0, "rrf_ms": 1.0, "mmr_ms": 104.0},
    }
    bd = get_latency_breakdown(hybrid_res)
    assert bd["bm25_ms"] == 5.0
    assert bd["mmr_ms"] == 104.0

    summary = get_latency_summary([
        {"latency_ms": float(i * 100), "retrieval_latency_ms": 20.0, "generation_latency_ms": 80.0}
        for i in range(1, 21)
    ])
    assert summary["total"]["p95"] >= 1900.0

def test_latency_timer_and_human_formatters():
    with LatencyTimer() as timer:
        time.sleep(0.01)
    assert timer.elapsed_ms >= 5.0
    assert format_tokens_human(1500) == "1.5K tokens"
    assert format_latency_human(1500.0) == "1.5s"

def test_metric_descriptions_exposed():
    ragas = ragas_descriptions()
    trulens = trulens_descriptions()
    assert "faithfulness" in ragas
    assert "groundedness" in trulens

from evaluation.stats import bootstrap_ci, paired_bootstrap_delta

def test_bootstrap_ci_bounds_and_edge_cases():
    empty = bootstrap_ci([])
    assert empty["mean"] == 0.0 and empty["n"] == 0

    single = bootstrap_ci([0.85])
    assert single["mean"] == 0.85 and single["ci_low"] == 0.85 and single["ci_high"] == 0.85

    res = bootstrap_ci([0.7, 0.8, 0.9, 0.85, 0.75])
    assert res["n"] == 5
    assert res["ci_low"] <= res["mean"] <= res["ci_high"]
    assert res["margin"] >= 0.0

def test_paired_bootstrap_delta_detects_significant_gain():
    baseline = [0.50, 0.52, 0.48, 0.51, 0.49]
    candidate = [0.85, 0.88, 0.82, 0.86, 0.84]
    delta = paired_bootstrap_delta(baseline, candidate)
    assert delta is not None
    assert delta["delta"] > 0.3
    assert delta["significant"] is True
