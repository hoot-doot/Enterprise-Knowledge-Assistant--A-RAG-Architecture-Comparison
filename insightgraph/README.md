# InsightGraph — Enterprise Knowledge Assistant MVP

InsightGraph is a reproducible academic prototype for an internal enterprise knowledge assistant proposed for **Foodmandu (Nepal)**. It demonstrates and empirically compares three retrieval architectures over multi-source enterprise data:

- **System A — Traditional Vector RAG**: Semantic chunk search via ChromaDB (`all-MiniLM-L6-v2` embeddings), with zero graph traversal.
- **System B — GraphRAG**: Entity matching and bounded BFS traversal (`depth <= 2`) over a persistent NetworkX knowledge graph (GraphML), retrieving connected source documents without vector embeddings.
- **System C — Hybrid GraphRAG (Recommended)**: Combines semantic vector retrieval with entity-seeded knowledge graph expansion, deduplicates evidence by document, and ranks results via weighted hybrid fusion.

> **Important Dataset Distinction:** **Foodmandu** is the hypothetical client case study. All indexed documents, entities, relationships, and benchmark questions in this prototype come from the synthetic **Redwood Inference** corpus (*EnterpriseRAG-Bench*). Redwood employees, customers, tickets, and events are experimental benchmark data and must never be presented as actual Foodmandu operational records.

---

## Project Architecture

```text
EnterpriseRAG-Bench (Redwood Inference)
   ├── Ingestion & Sampling (deterministic, seed=42 -> 150 questions, 279 docs across 9 sources)
   ├── Chunking & Vector Store (800 tokens / 120 overlap -> 516 chunks in ChromaDB)
   └── Knowledge Graph Builder (structured metadata + pattern extraction -> NetworkX GraphML)
            │
            ├── System A: VectorRAGRetriever       (ChromaDB semantic similarity)
            ├── System B: GraphRAGRetriever        (Entity match + bounded BFS traversal)
            └── System C: HybridGraphRAGRetriever  (Vector + Graph expansion + weighted fusion)
                     │
                     ▼
        Shared Grounded Generator (Gemini API or Retrieval-Only Fallback)
                     │
         ┌───────────┴───────────┐
         ▼                       ▼
   FastAPI REST API      Streamlit Web Application (5 Pages)
```

### Technology Choices
- **Python 3.13 + FastAPI + Pydantic**: Clean, typed API endpoints independent of the UI.
- **ChromaDB + SentenceTransformers (`all-MiniLM-L6-v2`)**: Persistent local vector storage and fast CPU embeddings without external vector infrastructure.
- **NetworkX + GraphML**: Portable, persistent property graph (`storage/knowledge_graph.graphml`) with JSON-serialized provenance and source document references.
- **Google Gemini (`google-genai`, `gemini-3.5-flash-lite`)**: Shared grounded answer generator configured via `.env`, with automatic **retrieval-only fallback** when no API key is present or an API error occurs.
- **Streamlit + Plotly + Pandas + scikit-learn**: Interactive 5-page MVP UI and transparent, deterministic evaluation metrics.

---

## Directory Structure

```text
insightgraph/
├── app/
│   ├── main.py                  # FastAPI entry point
│   ├── config.py                # Pydantic settings (.env loader)
│   ├── models.py                # Shared Pydantic request/response schemas
│   ├── services.py              # Central application service container
│   ├── api/routes.py            # REST endpoints
│   ├── ingestion/               # Loader, preprocessing, stratified sampling, chunking
│   ├── storage/                 # DocumentStore, VectorStore (Chroma), GraphStore (GraphML)
│   ├── graph/                   # Entity/relationship extraction, builder, bounded traversal
│   ├── retrieval/               # vector_rag.py, graph_rag.py, hybrid_rag.py, ranking.py
│   ├── generation/              # Evidence-grounded prompts, Gemini client, fallback
│   ├── evaluation/              # Deterministic metrics, resumable runner, CSV reporting
│   └── frontend/                # 5-page Streamlit application
├── data/
│   ├── processed/               # documents.jsonl, questions.jsonl, entities.jsonl, relationships.jsonl, sampling_manifest.json
│   └── evaluation/              # eval_results.jsonl, eval_results.csv, eval_summary.json
├── scripts/                     # CLI utilities (sample_dataset.py, build_indexes.py, run_evaluation.py)
├── storage/                     # Persisted chroma_db/ and knowledge_graph.graphml
├── tests/                       # Automated pytest suite
├── .env.example
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Setup & Execution

### 1. Environment Setup
```bash
cd insightgraph
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Configure credentials in `.env` (at either `insightgraph/.env` or parent workspace `.env`):
```bash
cp .env.example .env
# Set Gemini_API_Key=<your_key> or LLM_API_KEY=<your_key>
```
*(If no API key is configured, the application still starts and operates in retrieval-only fallback mode.)*

### 2. Dataset Sampling, Indexing & Knowledge Graph Build
```bash
# Step A: Deterministic stratified sampling (150 questions, 279 docs, seed=42)
.venv/bin/python scripts/sample_dataset.py

# Step B: Chunking, ChromaDB vector indexing, and NetworkX GraphML construction
.venv/bin/python scripts/build_indexes.py
```

### 3. Run the Application

**Option A — Standalone Streamlit UI (simplest local run):**
```bash
.venv/bin/streamlit run app/frontend/streamlit_app.py
```
Open `http://127.0.0.1:8501`.

**Option B — Separate FastAPI Backend + Streamlit Frontend:**
```bash
# Terminal 1: Start FastAPI backend
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Start Streamlit UI connected to FastAPI
INSIGHTGRAPH_USE_HTTP=1 API_BASE_URL=http://127.0.0.1:8000 \
  .venv/bin/streamlit run app/frontend/streamlit_app.py
```

**Option C — Docker Compose:**
```bash
docker compose up --build
```

---

## FastAPI Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service health, LLM config status, vector/graph counts |
| `GET` | `/stats` | Corpus, sampling manifest, source system, and graph statistics |
| `POST` | `/ingest` | Run or rebuild sampling, vector index, and knowledge graph |
| `POST` | `/ask` | Query one selected architecture (`vector_rag`, `graph_rag`, `hybrid_graph_rag`) |
| `POST` | `/compare` | Run the same question across all three architectures side by side |
| `GET` | `/graph/search` | Search graph entities by name or entity type |
| `GET` | `/graph/entity/{entity_id}` | Inspect entity attributes, connected edges, and linked docs |
| `GET` | `/documents/{document_id}` | Retrieve normalized document metadata and full text |
| `POST` | `/evaluate` | Execute or resume benchmark evaluation |
| `GET` | `/evaluate/results` | Fetch summary metrics and filtered per-question records |
| `GET` | `/evaluate/export` | Download evaluation results CSV |

---

## Running Benchmark Evaluation & Tests

```bash
# Run automated unit and API integration tests
.venv/bin/pytest -v

# Run or resume benchmark evaluation across all three architectures
.venv/bin/python scripts/run_evaluation.py --max-questions 20 --sleep 0.2
```

Evaluation outputs are saved incrementally to:
- `data/evaluation/eval_results.jsonl`
- `data/evaluation/eval_results.csv`
- `data/evaluation/eval_summary.json`
- `data/evaluation/retrieval_benchmark_150q.json`

---

## Observed Evaluation Summary

### End-to-End RAG + Gemini (`gemini-3.5-flash-lite`) Evaluation (20 Stratified Questions, 2 per Category)
| Architecture | Precision | Recall | Correctness | Faithfulness | Multi-Doc | Traceability | Retrieval (ms) | Total (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Vector RAG** | **0.3625** | 0.9479 | 0.4826 | **0.7604** | 0.8381 | **0.9750** | 329.37 | 4189.66 |
| **GraphRAG** | 0.2500 | 0.6094 | 0.5104 | 0.7245 | 0.8310 | 0.9250 | **112.91** | **3424.48** |
| **Hybrid GraphRAG** | 0.3250 | **0.9688** | **0.5259** | 0.7330 | **0.9000** | 0.8375 | 500.78 | 4503.13 |

### Retrieval-Only Benchmark Across All 150 Sampled Questions (141 with Ground-Truth Docs)
| Architecture | Mean Precision | Mean Recall | Project-Related Recall (n=12) | Conflicting-Info Recall (n=6) | Mean Retrieval (ms) |
|---|---:|---:|---:|---:|---:|
| **Vector RAG** | **0.2736** | **0.7987** | 0.7477 | 0.7500 | **14.75** |
| **GraphRAG** | 0.1617 | 0.4927 | 0.5127 | **0.8333** | 78.95 |
| **Hybrid GraphRAG** | 0.2326 | 0.7865 | **0.8183** | **0.8333** | 115.77 |

**Key Findings:**
- **Hybrid GraphRAG** achieved the highest end-to-end **Retrieval Recall (0.9688)**, **Answer Correctness (0.5259)**, and **Multi-Document Reasoning (0.9000)** on the 20-question stratified Gemini evaluation, and outperformed Vector RAG on multi-document `project_related` (+7.1 pp) and `conflicting_info` (+8.3 pp) across all 150 sampled questions.
- **Vector RAG** provided the lowest standalone retrieval latency (14.75 ms across 150 queries) and strongest performance on indirectly worded `semantic` and `miscellaneous` queries where entity names do not appear verbatim.
- **GraphRAG** was strong on entity-linked multi-document categories (`completeness` and `conflicting_info`) while struggling when queries lacked explicit entity or title keyword matches.

---

## Foodmandu Demonstration Guide

On the **Knowledge Assistant** page, use the *Foodmandu Illustrative Business Scenarios* selector to test:
1. **Delivery / Latency Issues**: *"What issues are shared between high latency or performance degradation incidents and customer support tickets?"*
2. **Partner / Customer Account Performance**: *"What recurring operational issues, escalation requests, or blockers are associated with Cascade Financial Group or Northbridge Bank?"*
3. **Cross-System Knowledge Discovery**: *"What information is available across different source systems about KV cache or quantization latency issues and rollback procedures?"*

Then open **Knowledge Graph Explorer** to inspect connected `Customer`, `Issue`, `Person`, and `Document` nodes, and open **Architecture Comparison** to compare Vector RAG, GraphRAG, and Hybrid GraphRAG side by side on any Redwood benchmark question.

---

## Known Limitations & Future Foodmandu Pilot Requirements

### Known Limitations
1. **Sampled Corpus Scope**: Evaluates 150 stratified benchmark questions and 279 documents (out of 511,971 total Redwood documents) to remain lightweight on an 8 GB local machine.
2. **Heuristic Graph Extraction**: Graph construction prioritizes explicit structured JSON metadata (`structured_metadata`) plus deterministic regex/directory pattern matching (`pattern_extracted`). Unstructured narrative entities not present in metadata or the employee directory are not extracted unless optional LLM graph extraction is enabled.
3. **Deterministic Evaluation Metrics**: Answer correctness and faithfulness use transparent lexical/TF-IDF and fact-coverage checks rather than subjective LLM-as-judge scoring; nuanced contradictions (`conflicting_info`, `high_level`) are flagged for human review (`needs_human_review`).
4. **API Cost Reporting**: Gemini free-tier testing reports exact input/output token counts (`usage_metadata`), while monetary USD cost is reported as unavailable until paid billing rates are configured.

### Requirements for a Future Foodmandu Production Pilot
- Connectors for Foodmandu's actual internal data systems (order dispatch logs, rider telemetry, partner CRM, Zendesk/Jira support tickets, Slack/email) with PII redaction and role-based access control (RBAC).
- Scheduled incremental ingestion and entity resolution against Foodmandu's restaurant, rider, zone, and order IDs.
- Human-in-the-loop SME validation on Foodmandu operational policies before production rollout.
