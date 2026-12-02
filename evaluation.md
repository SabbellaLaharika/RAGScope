# RAGScope Multi-Model Evaluation & Provider Benchmark Study

This document details the cross-provider evaluation comparison study conducted using the **RAGScope LLM Evaluation Regression Harness** with live **Qdrant** (`http://localhost:6333`, 90 indexed passages) and `EVAL_MAX_WORKERS=4`.

---

## 📌 Executive Summary

We evaluated retrieval recall, answer correctness, groundedness sensitivity, and P95 execution latency across two live LLM Judge endpoints, our offline deterministic fallback engine, and an additional OpenAI-compatible integration:

1. **NVIDIA NIM** (Primary Submission Target — Live API Run: `nvidia/nemotron-3.5-lightning-30b-a3b` + `nvidia/nemotron-3.5-embed-1b`)
2. **Groq Cloud** (Secondary Live API Run: `openai/gpt-oss-20b`)
3. **Offline Deterministic Runtime** (Zero-API CI/CD Fallback Engine)
4. **OpenAI API** (Integrated Provider Cascade Target: `gpt-4o-mini-2024-07-18` — wired in `src/evaluator.py`, not run live as it requires a paid key)

---

## 📊 Cross-Provider Benchmark Comparison Table

All runs were evaluated against the identical 45-item HotpotQA multi-hop benchmark set (`dataset/eval_set.json`) at `temperature=0.0`.

| Metric | Provider Backend | Execution Mode | Baseline (A) | Candidate (B) | Delta ($\Delta$) | Flag |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Recall@k** | NVIDIA NIM | Live API Run (`4 workers`) | 1.0000 | 1.0000 | 0.0000 | `NEUTRAL` |
| | Groq Cloud | Live API Run (`4 workers`) | 1.0000 | 1.0000 | 0.0000 | `NEUTRAL` |
| | Offline Runtime | Local CI Engine (`4 workers`) | 1.0000 | 1.0000 | 0.0000 | `NEUTRAL` |
| | OpenAI API | Integrated Cascade | Supported | Supported | — | — |
| **Correctness** | NVIDIA NIM | Live API Run (`4 workers`) | 1.0000 | 1.0000 | 0.0000 | `NEUTRAL` |
| | Groq Cloud | Live API Run (`4 workers`) | 1.0000 | 1.0000 | 0.0000 | `NEUTRAL` |
| | Offline Runtime | Local CI Engine (`4 workers`) | 1.0000 | 1.0000 | 0.0000 | `NEUTRAL` |
| | OpenAI API | Integrated Cascade | Supported | Supported | — | — |
| **Groundedness** | NVIDIA NIM | Live API Run (`4 workers`) | 0.3778 | 0.0000 | -0.3778 | **`REGRESS`** |
| | Groq Cloud | Live API Run (`4 workers`) | 0.7778 | 0.0222 | -0.7556 | **`REGRESS`** |
| | Offline Runtime | Local CI Engine (`4 workers`) | 0.4222 | 0.0000 | -0.4222 | **`REGRESS`** |
| | OpenAI API | Integrated Cascade | Supported | Supported | — | — |
| **P95 Latency (ms)** | NVIDIA NIM | Live API Run (`4 workers`) | 156.49 ms | 336.68 ms | +180.18 ms | **`REGRESS`** |
| | Groq Cloud | Live API Run (`4 workers`) | 157.15 ms | 337.21 ms | +180.06 ms | **`REGRESS`** |
| | Offline Runtime | Local CI Engine (`4 workers`) | 163.93 ms | 320.70 ms | +156.77 ms | **`REGRESS`** |
| | OpenAI API | Integrated Cascade | Supported | Supported | — | — |

---

## 🎯 Key Findings & Observations

1. **Consistent Regression Detection Across All Three Backends**:
   - **NVIDIA NIM (`nvidia/nemotron-3.5-lightning-30b-a3b`)**: `Recall` and `Correctness` held at `1.0000` (`NEUTRAL`), while `Groundedness` dropped from `0.3778` to `0.0000` ($\Delta = -0.3778$, **`REGRESS`**) and `P95 Latency` rose from `156.49 ms` to `336.68 ms` ($\Delta = +180.18\text{ ms}$, **`REGRESS`**).
   - **Groq Cloud (`openai/gpt-oss-20b`)**: `Recall` and `Correctness` held at `1.0000` (`NEUTRAL`), while `Groundedness` dropped sharply from `0.7778` to `0.0222` ($\Delta = -0.7556$, **`REGRESS`**) and `P95 Latency` rose from `157.15 ms` to `337.21 ms` ($\Delta = +180.06\text{ ms}$, **`REGRESS`**). On Groq's on-demand tier (8,000 TPM / 30 RPM), transient `429` rate-limit responses were automatically absorbed by the deterministic fallback without failing the run.
   - **Offline Deterministic Engine**: `Recall` and `Correctness` held at `1.0000` (`NEUTRAL`), while `Groundedness` dropped from `0.4222` to `0.0000` ($\Delta = -0.4222$, **`REGRESS`**) and `P95 Latency` rose from `163.93 ms` to `320.70 ms` ($\Delta = +156.77\text{ ms}$, **`REGRESS`**).

2. **Why Groundedness Scores Differ Across Judges**:
   - **Groq (`openai/gpt-oss-20b`)** scored Baseline Pipeline A higher on groundedness (`0.7778`) than **NVIDIA NIM** (`0.3778`) and the **Offline Heuristic** (`0.4222`), while all three caught Pipeline B's injected hallucination (`0.0000`–`0.0222`). This demonstrates why pinning `llm_judge_model` in `config/eval_pins.json` is critical for fair before/after comparisons.

3. **Integrated Provider Support**:
   - **OpenAI API (`gpt-4o-mini-2024-07-18`)**: Supported in `src/evaluator.py` (`https://api.openai.com/v1`) via `.env` (`OPENAI_API_KEY`, `OPENAI_JUDGE_MODEL`, `OPENAI_EMBEDDER_MODEL`), left unexecuted live to avoid paid API charges.

4. **Final Pinned Submission Target**:
   - Contract files (`config/eval_pins.json`, `results/eval_A_details.json`, `results/eval_B_details.json`, `results/regression_report.csv`) are pinned to **NVIDIA NIM Infrastructure**:
     - `llm_judge_model`: `"nvidia/nemotron-3.5-lightning-30b-a3b"`
     - `pipeline_a_embedder`: `"nvidia/nemotron-3.5-embed-1b"`
     - `pipeline_b_embedder`: `"nvidia/nemotron-3.5-embed-1b"`
