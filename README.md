# RETRION — Production RAG Benchmarking & Evaluation Platform

[![RETRION CI](https://github.com/IzharKatariya/retrion/actions/workflows/ci.yml/badge.svg)](https://github.com/IzharKatariya/retrion/actions/workflows/ci.yml)

**RETRION** is an end-to-end Retrieval-Augmented Generation (RAG) benchmarking suite that evaluates **4 retrieval strategies** across **3 chunking methods**, measuring **RAGAS** and **TruLens** quality metrics with **95% bootstrap confidence intervals**, **p95 latency**, and **provider-aware token economics**.

---

## Architecture

```mermaid
flowchart LR
    UI["React + TypeScript Dashboard"] --> Nginx["Nginx Reverse Proxy (:80)"]
    Nginx -->|/api/*| API["FastAPI + SlowAPI Rate Limiter (:8080)"]
    API --> Pipelines["RAG Pipelines<br/>Naive · Hybrid · HyDE · Cross-Encoder"]
    Pipelines --> VectorDB["ChromaDB + BAAI/bge-large-en-v1.5"]
    Pipelines --> LLM["Groq (gpt-oss-20b) / Ollama<br/>+ Tenacity Retries"]
    API --> Eval["Evaluation Engine<br/>RAGAS · TruLens · 95% Bootstrap CIs"]
    Eval --> Store["JSONL Results Store + Run Index"]
```

---

## Core Capabilities

* **4 Retrieval Pipelines:** Naive (dense cosine), Hybrid (BM25 + Dense + RRF + MMR), HyDE (hypothetical document embeddings), and Cross-Encoder (`ms-marco-MiniLM-L-6-v2` two-stage re-ranking).
* **3 Chunking Strategies:** Fixed-size, Recursive character, and BGE-embedding Semantic chunking.
* **Statistical Rigor:** 2,000-resample 95% bootstrap confidence intervals (`evaluation/stats.py`) and paired bootstrap significance deltas (`vs_naive`).
* **Dual LLM-as-a-Judge:** RAGAS (Faithfulness, Answer Relevancy, Context Precision, Context Recall) + TruLens (Groundedness, Relevance, Coherence), tuned for Groq reasoning models (`reasoning_effort="low"`, sequential `RunConfig`).
* **Production Reliability:** `tenacity` exponential-backoff retries on transient LLM/429 errors, `slowapi` rate limiting on benchmark endpoints, and GitHub Actions CI (`pytest` + `npm run build`).

---

## Sample Benchmark Results (Groq `openai/gpt-oss-20b`, Recursive Chunker)

> *Verified single-query live evaluation baseline; update this table after running the full 10-query sample dataset across all 4 strategies.*

| Strategy | Faithfulness | Ans. Relevancy | Groundedness | Relevance | Coherence | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **Naive RAG** | 1.000 | 0.847 | — | 1.000 | 0.900 | 1,783 |
| **HyDE RAG** | 1.000 | 0.847 | 1.000 | 1.000 | 0.900 | 3,203 |
| **Hybrid RAG** | *Pending full run* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| **Cross-Encoder** | *Pending full run* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |

---

## Quick Start

### 1. Docker Compose (Recommended)
```bash
cp .env.example .env
# Set LLM_PROVIDER=groq and GROQ_API_KEY in .env
docker compose up -d --build api frontend
```
Open `http://localhost` (served via Nginx reverse proxy).

### 2. Local Development
```bash
# Backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn api.main:app --host 0.0.0.0 --port 8080 --reload

# Frontend (separate terminal)
cd frontend
npm install
npm run dev
```

### 3. Run Test Suite
```bash
pytest tests/ -v
```

---

## Known Limitations

* **Memory Footprint:** Local `BAAI/bge-large-en-v1.5` + `ms-marco-MiniLM-L-6-v2` + PyTorch CPU require ~2.5–3 GB RAM, so 512 MB free-tier containers will OOM; target >=4 GB RAM (e.g., Oracle Cloud Always Free ARM 12 GB).
* **Groq Free-Tier TPM Limits:** `openai/gpt-oss-20b` enforces an 8,000 TPM cap on free tiers; RAGAS runs with `max_workers=1` and `strictness=1` to avoid 429 timeouts during multi-query benchmarks.
* **Single-Node Storage:** ChromaDB and JSONL run logs persist on local/mounted disk rather than a distributed database.
