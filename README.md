# 🤖 Savage Sentinel: Autonomous Hardware Systems AI Copilot

[![Architecture: LangGraph](https://img.shields.io/badge/Architecture-LangGraph%20Cyclic%20State-blue.svg)](https://github.com/langchain-ai/langgraph)
[![Vector DB: Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant%20Hybrid%20RRF-red.svg)](https://qdrant.tech/)
[![Cache: Redis VSS](https://img.shields.io/badge/Semantic%20Cache-Redis%20Vector%20Search-dc382d.svg)](https://redis.io/)
[![Evaluation: RAGAS](https://img.shields.io/badge/Evaluation-RAGAS%20CI%2FCD-green.svg)](https://docs.ragas.io/)
[![Inference: Groq LPU](https://img.shields.io/badge/Inference-Groq%20LPU%20(~300%20tok%2Fsec)-orange.svg)](https://groq.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

An enterprise-grade, deterministic AI copilot engineered to architect, troubleshoot, and calculate complex specifications for autonomous robotics platforms — purpose-built around the **Savage Sentinel** hardware stack.

Unlike a standard linear `Prompt → LLM → Output` chain, this system implements a **self-healing, cyclic state machine** with query-transformation-aware retrieval and persistent episodic memory. Every response path is continuously validated by an automated RAGAS evaluation suite and accelerated by a sub-15ms semantic caching layer.

---

## 🏛️ Architecture & System Design

```mermaid
flowchart TD
    A["📥 Incoming User Query"] --> B{"⚡ Redis Semantic Cache<br/>Cosine Similarity ≥ 0.92"}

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

**Read the graph as a decision funnel, not a pipeline:** every query first hits the cache; a genuine miss loads the user's episodic memory before reasoning even starts; a retrieval-bound tool call gets rewritten (HyDE / step-back) before it ever touches Qdrant; and every loop iteration is allowed to fail, self-diagnose, and retry before it's allowed to answer.

---

## 🚀 Core Architectural Pillars

### 1. Hybrid Retrieval Engine with Cross-Encoder Reranking
To eliminate vector retrieval blindness on dense technical documentation, the retrieval pipeline abandons standard semantic search in favor of a multi-stage fusion architecture:

- **Ingestion Engine** — custom chunking strategies preserve tabular formatting (e.g., Markdown hardware matrices) and parse multi-page enterprise PDFs without breaking semantic boundaries.
- **Reciprocal Rank Fusion (RRF)** — runs simultaneous sparse keyword lookups (`BM25`) and dense semantic vector search (`all-MiniLM-L6-v2`) against a local **Qdrant** container, fusing scores to balance exact part-number matches against conceptual queries.
- **Deep Reranking** — top RRF candidates pass through a local **Cross-Encoder** (`ms-marco-MiniLM-L-6-v2`) to score and lock in the most factually dense context chunks before prompt injection.

### 2. Cyclic LangGraph State Machine & Self-Healing AI
Standard linear chains fail on multi-hop engineering problems. This system implements a cyclic graph using **LangGraph**:

- **State Memory with Append Reducers** — uses `Annotated[Sequence[BaseMessage], operator.add]` so tool outputs are appended to shared state rather than overwriting it, preventing amnesia across multi-step reasoning loops.
- **Deterministic AST Math Engine** — the LLM is never trusted to do arithmetic mentally. All mathematical operations are routed to a sandboxed Python `ast.parse` evaluator.
- **Autonomous Self-Healing** — if a tool call fails (e.g., malformed arguments in an LLM-generated expression), the graph catches the exception, appends it to shared memory, and loops back to the reasoning node so the model can diagnose and correct itself in real time.
- **High-Speed Inference** — served via **Groq LPU** (`llama-3.3-70b-versatile`) with an automated round-robin multi-key rotator to bypass free-tier rate limits, executing multi-step tool loops in under 2 seconds.

### 3. Query Transformation: HyDE + Step-Back Prompting
Raw user queries are frequently too literal, too narrow, or too conversational to match well against dense technical documentation. Before a retrieval-bound tool call reaches Qdrant, it passes through a transformation stage:

- **HyDE (Hypothetical Document Embeddings)** — for spec-lookup queries, the LLM first drafts a hypothetical "ideal answer" document, embeds *that* instead of the raw query, and searches against it — closing the semantic gap between how a question is phrased and how the answer is actually written in source documentation.
- **Step-Back Abstraction** — for narrow or highly specific queries (e.g., a single part number or a nested multi-hop question), the graph generates a broader, more general version of the question first to retrieve the surrounding conceptual context, then re-grounds the specific answer against it.
- Both transformations feed into the same **Qdrant Multi-Query RRF** stage, so retrieval quality improves without changing the underlying hybrid search or reranking logic.

### 4. Redis Episodic Memory & Persistent User Context
Beyond caching identical queries, the system now maintains **cross-session memory** so the agent doesn't start cold on every request:

- On a cache miss, the graph loads a user's episodic memory record from Redis — prior constraints, preferred units, previously resolved ambiguities, and session-level context — and injects it into the reasoning state before the LLM sees the query.
- This closes a real gap in the original design: a purely stateless RAG+cache loop re-derives the same clarifying context on every session. Episodic memory lets the agent behave like it "remembers" a user across conversations, not just across identical cached queries.
- Memory writes happen alongside cache writes at the end of a successful reasoning loop, keeping both layers consistent.

### 5. Sub-15ms Redis Semantic Caching & RAGAS CI/CD Evaluation
Production readiness comes from formal evaluation and caching layers, not manual spot-checks:

- **Redis Semantic Vector Cache** — incoming queries are embedded via `all-MiniLM-L6-v2` and checked against a local **Redis Vector Similarity Search (VSS)** flat index. Queries scoring ≥ `0.92` cosine similarity bypass LangGraph, memory lookup, and Qdrant entirely, dropping latency from ~1,800ms to ~12ms at $0.00 token cost.
- **RAGAS CI/CD Automated Benchmarking** — replaces manual "vibe checks" with programmatic regression testing. An independent LLM judge (**Google Gemini 2.5 Flash**) scores live pipeline outputs against ground-truth references across three metrics:
  - **Context Precision** — verifies Qdrant + Cross-Encoder rank factual truth at the top.
  - **Faithfulness** — measures hallucination rate and entailment against retrieved specs.
  - **Answer Relevancy** — ensures responses resolve user intent without conversational drift.

---

## 📊 CI/CD Benchmark Performance

Automated evaluation generated via `src/evals/ragas_benchmark.py` against complex hardware-spec and multi-hop arithmetic workloads:

| Metric | Measured Score | Target | Status |
| :--- | :---: | :---: | :---: |
| **Context Precision** | `0.8333` | `> 0.80` | 🟢 PASSED |
| **Faithfulness** | `0.7778`* | `> 0.75` | 🟢 PASSED |
| **Answer Relevancy** | `0.9230` | `> 0.85` | 🟢 PASSED |
| **Semantic Cache Latency** | `12–32 ms` | `< 50 ms` | 🟢 PASSED |
| **Full Agent Loop Latency** | `1.4–1.8 s` | `< 3.0 s` | 🟢 PASSED |

<sub>*Faithfulness variance accounts for dynamic AST tool calculations (e.g., current × voltage) where numeric results are synthesized via code execution rather than static text extraction. Sample size is currently small (n=3 seed questions) — treat these numbers as illustrative of the eval harness, not a statistically robust benchmark, until the question set is expanded.</sub>

---

## 🛠️ Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Orchestration & State Machine** | LangGraph, LangChain Core, Pydantic v2 |
| **Inference Engines** | Groq LPU (`llama-3.3-70b-versatile`), Google Gemini (`gemini-2.5-flash` for evals) |
| **Vector Databases** | Qdrant (local Docker, RAG), Redis Stack (local Docker, semantic cache + episodic memory) |
| **Query Transformation** | HyDE (Hypothetical Document Embeddings), Step-Back Prompting |
| **Embeddings & Rerankers** | Sentence-Transformers (`all-MiniLM-L6-v2`), HuggingFace Cross-Encoders (`ms-marco-MiniLM-L-6-v2`) |
| **Evaluation & Testing** | RAGAS `v0.2+`, HuggingFace Datasets, NumPy, Pandas |
| **Package & Dependency Manager** | `uv` (Rust-based Python environment manager) |

---

## ⚡ Quick Start Guide

### Prerequisites
1. **Docker Desktop** installed and running.
2. **Python 3.12+** and **`uv`** installed.

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/harshagm665-netizen/Advance-ai-copilot.git
cd Advance-ai-copilot
uv venv
uv sync
```

### 2. Spin Up Local Infrastructure (Qdrant + Redis)
```bash
# Start Qdrant Vector Database
docker run -d --name qdrant_loc -p 6333:6333 qdrant/qdrant:latest

# Start Redis Stack (with RediSearch & Vector modules enabled — used for both cache and episodic memory)
docker run -d --name redis-semantic-cache -p 6379:6379 -p 8001:8001 redis/redis-stack:latest
```

### 3. Configure Environment Variables
Copy the template file and insert your own keys:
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

### 4. Execute Pipeline Verifications
```bash
# Run the LangGraph agentic state machine
uv run python -m src.agent.graph

# Verify sub-15ms Redis semantic caching
uv run python -m src.cache.semantic_cache

# Execute the automated RAGAS evaluation suite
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
│   │   └── tools.py             # Deterministic AST math & Qdrant retrieval tools
│   ├── cache/
│   │   ├── __init__.py
│   │   └── semantic_cache.py    # Redis vector similarity search & semantic caching
│   ├── memory/
│   │   ├── __init__.py
│   │   └── episodic_memory.py   # Redis-backed persistent user context across sessions
│   ├── evals/
│   │   ├── __init__.py
│   │   └── ragas_benchmark.py   # Automated CI/CD suite with round-robin key rotation
│   └── retrieval/
│       ├── __init__.py
│       ├── hybrid_search.py     # Qdrant BM25 + Dense RRF + Cross-Encoder reranking
│       ├── query_transform.py   # HyDE + Step-Back query transformation
│       └── ingestion.py         # Tabular markdown & PDF data parsing pipeline
├── .env.example                 # Template for required environment variables
├── .gitignore                   # Strict exclusions for secrets, venvs, and local DBs
├── pyproject.toml               # Modern dependency definitions via uv
└── README.md                    # System architecture documentation
```

---

## 🗺️ Engineering Roadmap

- [x] **Phase 1** — Hybrid RRF ingestion, dense embeddings, and cross-encoder reranking
- [x] **Phase 2** — LangGraph ReAct cyclic graph, AST math execution, self-healing loops
- [x] **Phase 3** — Redis vector semantic caching and automated RAGAS CI/CD evaluation suite
- [x] **Phase 4** — Advanced query transformations (Step-Back Prompting & HyDE)
- [x] **Phase 5** — Long-term episodic user memory across distributed Redis sessions
- [ ] **Phase 6** — Enterprise guardrails (NeMo Guardrails / Llama-Guard) for input/output sanitization
- [ ] **Phase 7** — Production containerization & cloud deployment (FastAPI + Docker Compose + AWS/GCP)

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.