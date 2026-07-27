# 🤖 Savage Sentinel: Autonomous Hardware Systems AI Copilot

[![Architecture: LangGraph](https://img.shields.io/badge/Architecture-LangGraph%20Cyclic%20State-blue.svg)](https://github.com/langchain-ai/langgraph)
[![Vector & Cache: Qdrant + Redis](https://img.shields.io/badge/Vector%20%26%20Memory-Qdrant%20RRF%20%2B%20Redis%20VSS-red.svg)](https://redis.io/)
[![API: FastAPI](https://img.shields.io/badge/API-FastAPI%20Async-009688.svg)](https://fastapi.tiangolo.com/)
[![Evaluation: RAGAS](https://img.shields.io/badge/Evaluation-RAGAS%20CI%2FCD-green.svg)](https://docs.ragas.io/)
[![Inference: Groq LPU](https://img.shields.io/badge/Inference-Groq%20LPU%20(~300%20tok%2Fsec)-orange.svg)](https://groq.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

An enterprise-grade, deterministic AI copilot engineered to architect, troubleshoot, and calculate complex specifications for autonomous robotics platforms — purpose-built around the **Savage Sentinel** hardware stack.

Unlike a standard linear `Prompt → LLM → Output` chain, this system implements a **self-healing, cyclic state machine** wrapped in an asynchronous **FastAPI** backend and containerized via **Docker Compose**. It combines pre-retrieval query expansion, multi-hop database retrieval, enterprise safety guardrails, persistent episodic memory, and deterministic mathematical execution — all continuously validated by an automated RAGAS evaluation suite.

---

## 🏛️ Architecture & System Design

```mermaid
flowchart TD
    A["📥 Incoming User Query (FastAPI)"] --> SG["🛡️ Enterprise Guardrails<br/>Prompt Injection & Override Shield"]

    SG -- "Blocked" --> ERR["❌ HTTP 400 Bad Request"]
    SG -- "Passed" --> B{"⚡ Redis Semantic Cache<br/>Cosine Similarity ≥ 0.92"}

    B -- "HIT · ~12ms · $0.00" --> C["✅ Return Cached Response"]
    B -- "MISS" --> M["🧠 Redis Episodic Memory<br/>Inject User Profile & Constraints"]

    M --> D["⚙️ LangGraph Cyclic State Node<br/>(Groq LPU · llama-3.3-70b)"]
    D --> E{"🔀 Conditional Router:<br/>Tool call requested?"}

    E -- "No — Final Answer Ready" --> H["📝 Write to Cache & Memory<br/>Return Final Answer"]
    E -- "Yes" --> F["🛠️ Tool Execution Node"]

    F --> F1["🔀 Query Transformation<br/>HyDE Spec + Step-Back Abstraction"]
    F --> F2["🧮 AST Math Engine<br/>Zero-Hallucination Arithmetic"]

    F1 --> F3["🔎 Qdrant Multi-Query RRF<br/>BM25 + Dense + Cross-Encoder Rerank"]

    F3 --> G["➕ Append Reducer<br/>(Shared State Memory)"]
    F2 --> G

    G -. "Self-Healing Loop on Tool Error" .-> D
    G -- "Reasoning Continues" --> D
    H --> C

    style SG fill:#8e44ad,stroke:#fff,color:#fff
    style ERR fill:#8e44ad,stroke:#fff,color:#fff
    style B fill:#1a1a2e,stroke:#e94560,color:#fff
    style M fill:#16213e,stroke:#e94560,color:#fff
    style D fill:#16213e,stroke:#0f3460,color:#fff
    style F fill:#16213e,stroke:#0f3460,color:#fff
    style F1 fill:#0f3460,stroke:#00b894,color:#fff
    style F3 fill:#0f3460,stroke:#00b894,color:#fff
    style G fill:#0f3460,stroke:#e94560,color:#fff
    style C fill:#1a1a2e,stroke:#00b894,color:#fff
    style H fill:#1a1a2e,stroke:#00b894,color:#fff
```

**Read the graph as an enterprise decision funnel:** every request passes through the security guardrail firewall before it ever reaches the semantic cache; only a genuine cache miss triggers episodic memory compilation and pays the cost of the full LangGraph agentic loop.

---

## 🚀 Core Architectural Pillars

### 1. Enterprise Safety Guardrails & Input Shield
Before any query touches the cache, memory, or the reasoning graph, it passes through a dedicated firewall layer:

- **Prompt Injection Defense** — pattern-matching heuristics intercept adversarial jailbreaks and prompt-hijacking attempts before they reach the LLM.
- **Physical Safety Envelope** — monitors tool arguments and parameters to enforce hard limits that cannot be bypassed by the model, regardless of what it's asked to compute or recommend: thermal cut-off ≤ 75°C, absolute voltage ceiling ≤ 14V, and chassis current threshold ≤ 2.4A.

### 2. Advanced Query Transformation & Multi-Query RRF Retrieval
Raw user prompts are frequently too literal, too narrow, or too conversational to match well against dense technical documentation:

- **HyDE & Step-Back Expansion** — a lightweight model (`llama-3.1-8b-instant`) expands each retrieval-bound query into a Hypothetical Document Embedding (a synthetic "ideal spec excerpt") and a broader Step-Back question, closing the vocabulary gap between short prompts and dense technical manuals.
- **Multi-Query Reciprocal Rank Fusion (RRF)** — runs parallel BM25 sparse lookups and dense vector search via Qdrant's modern `.query_points()` API (Qdrant v1.18+), fusing all query variants into one ranked candidate set.
- **Deep Reranking** — pooled candidates pass through a local Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) to lock in the most factually relevant chunks before prompt injection.

### 3. Cyclic LangGraph State Machine & Self-Healing AI
Standard linear chains fail on multi-hop engineering problems. This system implements a cyclic graph using **LangGraph**:

- **Append Reducers** — uses `Annotated[Sequence[BaseMessage], operator.add]` so tool outputs append to shared state rather than overwriting it, preventing amnesia across multi-step reasoning loops.
- **Deterministic AST Math Engine** — all calculations are sandboxed through Python's `ast.parse` evaluator, preventing LLM arithmetic hallucination entirely.
- **Autonomous Self-Healing** — tool execution exceptions are caught and fed back into shared memory, letting the model diagnose and correct its own syntax in real time rather than failing the request.
- **Load-Balanced Inference** — served via **Groq LPU** (`llama-3.3-70b-versatile`) with an automated round-robin multi-key rotator to bypass free-tier rate limits.

### 4. Sub-15ms Redis Semantic Caching & Episodic Memory
- **Semantic Vector Cache** — checks incoming query embeddings against a Redis VSS index. Queries scoring ≥ 0.92 cosine similarity bypass the entire agent, dropping latency from ~1,800ms to ~12ms at $0.00 token cost.
- **Episodic Memory** — persistent hardware constraints are stored as O(1) Redis Hashes, and chronological session milestones as LTRIM-capped Redis Lists, giving the agent continuity across distributed sessions rather than starting cold on every request.

### 5. Production API & Containerized Deployment
The system is no longer a set of standalone scripts — it's wrapped as a deployable service:

- **FastAPI Backend** — an async production web server exposes the agent over HTTP with interactive Swagger docs, replacing ad-hoc module invocations with a real API surface.
- **Docker Compose Stack** — Qdrant, Redis, and the FastAPI server are orchestrated as a single multi-container stack, so the entire system starts with one command instead of manually wiring up local infrastructure.

---

## 📊 CI/CD Benchmark Performance

Automated evaluation generated via `src/evals/ragas_benchmark.py` against complex hardware-spec and multi-hop arithmetic workloads:

| Metric | Measured Score | Enterprise Target | Status |
| :--- | :---: | :---: | :---: |
| **Context Precision** | `0.8333` | `> 0.80` | 🟢 PASSED |
| **Faithfulness** | `0.7778`* | `> 0.75` | 🟢 PASSED |
| **Answer Relevancy** | `0.9230` | `> 0.85` | 🟢 PASSED |
| **Semantic Cache Latency** | `12–32 ms` | `< 50 ms` | 🟢 PASSED |
| **Full Agent Loop Latency** | `1.4–1.8 s` | `< 3.0 s` | 🟢 PASSED |

<sub>*Faithfulness variance accounts for dynamic AST tool calculations (e.g., current × voltage) where numeric results are synthesized via real-time code execution rather than static text extraction. Sample size is currently small (n=3 seed questions) — treat these numbers as illustrative of the eval harness, not a statistically robust benchmark, until the question set is expanded.</sub>

---

## 🛠️ Technology Stack

| Layer | Technology |
| :--- | :--- |
| **API Backend** | FastAPI, Uvicorn, Pydantic v2 |
| **Orchestration & State Machine** | LangGraph, LangChain Core |
| **Inference Engines** | Groq LPU (`llama-3.3-70b-versatile`, `llama-3.1-8b-instant`), Google Gemini (`gemini-2.5-flash` for evals) |
| **Vector & Memory Databases** | Qdrant (Docker, RAG), Redis Stack (Docker, VSS cache + episodic hashes) |
| **Query Transformation** | HyDE (Hypothetical Document Embeddings), Step-Back Prompting |
| **Embeddings & Rerankers** | Sentence-Transformers (`all-MiniLM-L6-v2`), HuggingFace Cross-Encoders (`ms-marco-MiniLM-L-6-v2`) |
| **Safety & Guardrails** | Custom prompt-injection heuristics, physical safety envelope validators |
| **Containerization** | Docker, Docker Compose, `uv` package manager |
| **Evaluation & Testing** | RAGAS `v0.2+`, HuggingFace Datasets, NumPy, Pandas |

---

## ⚡ Quick Start Guide

### Prerequisites
1. **Docker Desktop** installed and running.
2. **Python 3.12+** and **`uv`** installed.

### 1. Spin Up the Full Containerized Stack (Docker Compose)
The cleanest way to run the entire application — Qdrant, Redis, and the FastAPI server — is via Docker Compose:
```bash
docker compose up --build -d
```
Once running, open `http://localhost:8000/docs` for interactive FastAPI Swagger documentation.

### 2. Configure Environment Variables
```bash
cp .env.example .env
```

In PowerShell (or your shell of choice):
```powershell
$env:GROQ_API_KEY_1 = "gsk_your_primary_groq_key"
$env:GROQ_API_KEY_2 = "gsk_your_secondary_groq_key"   # for round-robin load balancing
$env:GOOGLE_API_KEY = "your_gemini_key"               # for RAGAS automated evaluation
```
> ⚠️ Never commit real keys or paste them into shared terminals/logs — treat `.env` as gitignored and rotate any key that leaks into a log, chat, or screenshot.

### 3. Local Development & Pipeline Verifications
If you prefer running modules directly via `uv` instead of the full container stack:
```bash
# Ingest hardware specs into Qdrant
uv run python -m src.retrieval.ingestion

# Test HyDE transformations & Multi-Query RRF search
uv run python -m src.retrieval.hybrid_search

# Verify Redis episodic memory
uv run python -m src.memory.episodic_memory

# Verify enterprise security guardrails
uv run python -m src.agent.guardrails

# Run the automated RAGAS evaluation suite
uv run python -m src.evals.ragas_benchmark
```

---

## 📁 Project Structure

```
Advance-ai-copilot/
├── src/
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── graph.py             # LangGraph cyclic state machine & conditional router
│   │   ├── guardrails.py        # Enterprise security firewall & input/output shield
│   │   └── tools.py             # Deterministic AST math & Qdrant retrieval tools
│   ├── api/
│   │   ├── __init__.py
│   │   └── server.py            # FastAPI async production web server
│   ├── cache/
│   │   ├── __init__.py
│   │   └── semantic_cache.py    # Redis vector similarity search & semantic caching
│   ├── evals/
│   │   ├── __init__.py
│   │   └── ragas_benchmark.py   # Automated CI/CD suite with round-robin key rotation
│   ├── memory/
│   │   ├── __init__.py
│   │   └── episodic_memory.py   # Redis Hash constraints & LTRIM chronological episode logs
│   └── retrieval/
│       ├── __init__.py
│       ├── hybrid_search.py     # Qdrant BM25 + Dense RRF + Cross-Encoder reranking
│       ├── ingestion.py         # Tabular markdown & hardware specification parser
│       └── query_transform.py   # HyDE synthetic doc & Step-Back query expansion engine
├── .env.example                 # Template for required environment variables
├── .gitignore                   # Strict exclusions for secrets, venvs, and local DBs
├── Dockerfile                   # Production container definition via uv
├── docker-compose.yml           # Multi-container stack (Qdrant, Redis, FastAPI)
├── pyproject.toml               # Modern dependency definitions via uv
└── README.md                    # System architecture documentation
```

---

## 🗺️ Engineering Roadmap

- [x] **Phase 1** — Hybrid RRF ingestion, dense embeddings, and cross-encoder reranking
- [x] **Phase 2** — LangGraph ReAct cyclic graph, AST math execution, and self-healing loops
- [x] **Phase 3** — Redis vector semantic caching and automated RAGAS CI/CD evaluation suite
- [x] **Phase 4** — Advanced query transformations (Step-Back Prompting & HyDE expansion)
- [x] **Phase 5** — Long-term episodic user memory across distributed Redis sessions
- [x] **Phase 6** — Enterprise guardrails (prompt injection defense & physical safety envelope)
- [x] **Phase 7** — Production containerization & deployment (FastAPI + Docker Compose stack)
- [ ] **Phase 8** — Cloud deployment (AWS/GCP), observability (structured tracing), and load testing

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.