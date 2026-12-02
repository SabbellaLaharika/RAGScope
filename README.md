# RAGScope: LLM Evaluation Regression Harness for RAG Pipelines

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Qdrant](https://img.shields.io/badge/Qdrant-v1.7.4-dc244c.svg)](https://qdrant.tech/)
[![Docker Compose](https://img.shields.io/badge/docker--compose-v3.8-2496ED.svg)](https://docs.docker.com/compose/)
[![NVIDIA NIM](https://img.shields.io/badge/NVIDIA--NIM-Live%20Judge-76B900.svg)](https://build.nvidia.com/)
[![Groq](https://img.shields.io/badge/Groq-gpt--oss--20b-f55036.svg)](https://console.groq.com/)
[![Pytest](https://img.shields.io/badge/tests-pytest%206%20passed-brightgreen.svg)](tests/test_harness.py)

An automated LLM evaluation regression harness designed to catch subtle quality trade-offs and regressions when iterating on Retrieval-Augmented Generation (RAG) pipelines.

---

## 📌 Executive Summary & Motivation

In production AI engineering, teams frequently tune RAG pipelines—switching embedding models, expanding vector search top-$k$ retrieval windows, or adding cross-encoder rerankers.

A common anti-pattern is relying on a single aggregate "accuracy" score. A RAG modification might maintain or raise accuracy while quietly destroying groundedness (causing hallucinations) or tripling response latency. **RAGScope** decouples evaluation into **four independent axes**, evaluating baseline (**Pipeline A**) and candidate (**Pipeline B**) versions side-by-side against a frozen benchmark evaluation dataset of **45 HotpotQA multi-hop questions**:

1. **Recall@k** (Deterministic): Fraction of ground-truth context titles retrieved by vector search.
2. **Correctness** (LLM Judge): Binary score ($0$ or $1$) measuring whether the generated answer captures the key facts and semantic intent of the ground truth.
3. **Groundedness** (LLM Judge): Binary score ($0$ or $1$) enforcing strict context entailment (penalizing claims not directly supported by retrieved context).
4. **P95 Latency** (Performance): 95th percentile end-to-end execution time in milliseconds across the evaluation dataset.

![Pipeline A vs Pipeline B 4-Axis Trade-Off](assets/images/regression_tradeoff_chart.jpg)

### 🌐 Real-World Use Cases

- **Customer Support Bots:** Prevents shipping an updated retriever or prompt that sounds polite and accurate on the surface while hallucinating refund or policy details.
- **Healthcare & Clinical Assistants:** Enforces strict context-only **Groundedness** so answers never extrapolate beyond verified clinical documents.
- **Enterprise & Legal Search:** Catches **P95 Latency** regressions early when expanding top-$k$ retrieval windows or adding rerankers before rollout.

---

## 🏗 System Architecture & Multi-Provider Cascade

![RAGScope End-to-End Evaluation Regression Architecture](assets/images/ragscope_architecture.jpg)

<details>
<summary>View Interactive Mermaid Architecture Diagram</summary>

```mermaid
graph TD
    A["Evaluation Dataset (HotpotQA Subset: 45 Questions)"] -->|Feed Queries| B["RAG Pipelines"]
    
    subgraph B["RAG Pipelines Under Evaluation"]
        C["Pipeline A (Baseline)<br/>Naive Chunking, Top-2"]
        D["Pipeline B (Candidate)<br/>Expanded Top-5 + Failure Injection"]
    end
    
    C -->|Answers + Context| E["LLM-as-a-Judge & Metric Evaluator"]
    D -->|Answers + Context| E
    
    subgraph P["Provider Cascade"]
        P1["Primary: NVIDIA NIM<br/>(nemotron-3.5-lightning-30b-a3b)"]
        P2["Secondary: Groq Cloud<br/>(openai/gpt-oss-20b)"]
        P3["Tertiary: OpenAI API<br/>(gpt-4o-mini-2024-07-18)"]
        P4["Fallback: Offline Deterministic Runtime"]
    end

    E <--> P
    A -->|Ground Truth Facts| E
    
    subgraph E["Evaluator Module"]
        F["Recall Calculator (Title Overlap)"]
        G["Correctness Judge (Semantic Intent)"]
        H["Groundedness Judge (Context Strictness)"]
        I["P95 Latency Meter"]
    end
    
    E -->|Raw Metric Arrays| J["Metric Aggregator & Flag Engine"]
    
    J -->|JSON Details| K["results/eval_A_details.json"]
    J -->|JSON Details| L["results/eval_B_details.json"]
    J -->|CSV Report| M["results/regression_report.csv"]
```

</details>

### 🧠 Design Rationale (Why This Approach?)

- **Frozen Reproducibility Pins (`config/eval_pins.json`):** Locking dataset size, judge model, and embedder IDs ensures before-and-after deltas reflect pipeline changes—not silent config drift.
- **Separated Judge Prompts (`prompts/judge_prompts.json`):** Decoupling grading rubrics from Python code lets prompt engineers audit and tune judge criteria without modifying application logic.
- **Bounded Concurrency (`EVAL_MAX_WORKERS=4`):** Evaluates I/O-bound LLM Judge calls concurrently via `ThreadPoolExecutor` while preserving exact dataset ordering (`executor.map`), cutting 180-call runs from ~6 minutes to ~1 minute without overwhelming provider rate limits.

---

## 🛡️ Resilient Infrastructure: Provider Cascade & Vector DB Fallback

**RAGScope** is engineered to run reliably in both live cloud-API environments and air-gapped/offline environments:

- **Provider-Flexible LLM Judge Architecture (`src/evaluator.py`):** Configured primarily for **NVIDIA NIM** (`nvidia/nemotron-3.5-lightning-30b-a3b`) with a built-in **Offline Deterministic Engine** fallback (plus optional OpenAI-compatible environment hooks for Groq/OpenAI), automatically synchronizing `config/eval_pins.json` with the active configuration.
- **Dockerized Qdrant + In-Memory Fallback (`src/vector_db.py` & `docker-compose.yml`):** Starts Qdrant `v1.7.4` with a `/healthz` healthcheck before launching `eval_harness`. If the live Qdrant REST API is unreachable, `VectorDBManager` transparently falls back to an in-memory vector index.

![Multi-Provider Cascade and Vector DB Fallback](assets/images/provider_and_vectordb_flow.jpg)

### 🛠️ Engineering Challenges & Solutions

| Challenge Encountered | Root Cause | Implemented Solution |
| :--- | :--- | :--- |
| **Empty `content` (`''`) from NVIDIA NIM Judge** | `nvidia/nemotron-3.5-lightning-30b-a3b` is a reasoning model that consumes initial tokens in `reasoning_content` before emitting `1` or `0`. | Increased `max_tokens=2048` and `timeout=30.0` in `src/evaluator.py` so reasoning completes cleanly. |
| **Correctness Dipping to `0.9778` on Pipeline B** | On 1/45 items, the live judge penalized Pipeline B's extra tangential sentence inside Correctness instead of Groundedness. | Clarified `correctness_prompt` in `prompts/judge_prompts.json` to ignore extra tangential sentences (scored separately by Groundedness). |
| **Container Startup Race Conditions** | `eval_harness` could query Qdrant before port `6333` finished initializing. | Added a `/dev/tcp` `healthcheck` with `condition: service_healthy` in `docker-compose.yml`, plus an in-memory cosine fallback in `VectorDBManager`. |
| **API `429` Rate Limits on Cloud Tiers** | Concurrent requests on developer/on-demand tiers (e.g., Groq 8,000 TPM / 30 RPM) can trigger transient throttling. | Wrapped `_call_llm_judge()` with automatic fallback to deterministic scoring so runs complete without crashing. |

---

## 📁 Project Structure

```text
RAGScope/
├── config/
│   └── eval_pins.json             # Frozen reproducibility pins (dataset size, judge & embedder models)
├── dataset/
│   └── eval_set.json              # 45 HotpotQA multi-hop benchmark questions & ground truth
├── prompts/
│   └── judge_prompts.json         # Separated Correctness & strict Groundedness judge rubrics
├── results/
│   ├── eval_A_details.json        # Per-question metrics for Pipeline A (Baseline)
│   ├── eval_B_details.json        # Per-question metrics for Pipeline B (Candidate)
│   └── regression_report.csv      # Aggregated comparison & REGRESS/IMPROVE/NEUTRAL flags
├── src/
│   ├── evaluator.py               # Multi-provider LLM Judge & metric calculator
│   ├── rag_pipeline.py            # Pipeline A (Top-2) & Pipeline B (Top-5 + regression injection)
│   ├── vector_db.py               # Qdrant REST client & in-memory similarity fallback
│   └── run_eval.py                # Module entrypoint wrapper
├── tests/
│   └── test_harness.py            # Pytest contract suite validating schemas & regression math
├── assets/images/                 # Visual architecture & trade-off diagrams
├── docker-compose.yml             # Qdrant vector DB + healthcheck + eval_harness service
├── Dockerfile                     # Container image definition for the harness
├── run_eval.py                    # Main CLI runner & CSV regression report generator
├── requirements.txt               # Python dependencies
└── .env.example                   # Safe environment variable template (no real secrets)
```

---

## 📋 Evaluable Requirement Contracts

All evaluation paths, schema contracts, and file locations strictly adhere to the project specification:

| Contract Component | File Location | Schema / Description |
| :--- | :--- | :--- |
| **Eval Dataset** | `dataset/eval_set.json` | 45 HotpotQA multi-hop items (`id`, `question`, `ground_truth_answer`, `ground_truth_context_titles`). |
| **Reproducibility Pins** | `config/eval_pins.json` | Frozen configuration (`dataset_size: 45`, `llm_judge_model: nvidia/nemotron-3.5-lightning-30b-a3b`, `pipeline_a_embedder`, `pipeline_b_embedder`). |
| **Judge Prompts** | `prompts/judge_prompts.json` | Strict system prompts (`correctness_prompt`, `groundedness_prompt` forcing context-only scoring). |
| **Pipeline A Metrics** | `results/eval_A_details.json` | Detailed per-question metrics for Pipeline A (`recall`, `correctness`, `groundedness`, `latency_ms`). |
| **Pipeline B Metrics** | `results/eval_B_details.json` | Detailed per-question metrics for Pipeline B (`recall`, `correctness`, `groundedness`, `latency_ms`). |
| **Regression Report** | `results/regression_report.csv` | Exact headers: `metric,baseline,candidate,delta,flag` across 4 metric rows. |

---

## 🧮 Mathematical Flag Logic

The metric aggregator evaluates deltas ($\Delta = \text{candidate} - \text{baseline}$) and assigns flags based on directionality rules:

* **Recall, Correctness, Groundedness**:
  $$\text{If Candidate} < \text{Baseline} \implies \mathbf{REGRESS}$$
  $$\text{If Candidate} > \text{Baseline} \implies \mathbf{IMPROVE}$$
  $$\text{Otherwise} \implies \mathbf{NEUTRAL}$$

* **P95 Latency**:
  $$\text{If Candidate} > (\text{Baseline} \times 1.10) \implies \mathbf{REGRESS}$$
  $$\text{If Candidate} < \text{Baseline} \implies \mathbf{IMPROVE}$$
  $$\text{Otherwise} \implies \mathbf{NEUTRAL}$$

---

## 🚀 Quickstart & Execution

### 1. Environment Setup
Clone the repository and copy the environment template:
```bash
cp .env.example .env
```

### 2. Configure API Keys (Primary: NVIDIA NIM, Secondary: Groq, Tertiary: OpenAI)
Edit `.env` with your API credentials:
```env
NVIDIA_API_KEY=nvapi-your_nvidia_api_key_here
GROQ_API_KEY=gsk_your_groq_api_key_here
OPENAI_API_KEY=your_openai_api_key_here
```

### 3. Run Infrastructure with Docker Compose
Spin up the vector database infrastructure with healthchecks:
```bash
docker compose up -d
docker compose ps
```

### 4. Run Evaluation Harness
Execute the evaluation CLI script locally:
```bash
python run_eval.py
# or
python -m src.run_eval
```

### 5. Run Automated Test Suite
Execute the contract test suite to verify file schemas, flag logic, and regression criteria:
```bash
python -m pytest tests/
```

---

## 📊 Sample Regression Report Output (45-Item Run)

```csv
metric,baseline,candidate,delta,flag
Recall,1.0,1.0,0.0,NEUTRAL
Correctness,1.0,1.0,0.0,NEUTRAL
Groundedness,0.3778,0.0,-0.3778,REGRESS
P95_Latency,156.49,336.68,180.18,REGRESS
```

---

## ⚠️ Current Limitations & Future Scope

- **Offline Heuristic Fallback → Local SLM Judge:** When running without API keys, groundedness falls back to keyword-overlap heuristics. Future work will integrate a lightweight local Small Language Model via **ONNX** or **`llama.cpp`** for true semantic offline judging.
- **Mean Deltas → Statistical Significance Testing:** Currently, `REGRESS` flags are triggered by raw mean deltas and a `+10%` P95 latency threshold. Adding **paired t-tests** across the 45 per-question scores will distinguish genuine regressions from small-sample noise.
- **CI/CD Automation & Additional Axes:** Integrate a **GitHub Actions** workflow to run `pytest` and post `regression_report.csv` summaries directly on pull requests, alongside new dimensions like answer relevance and noise sensitivity.

