# Enterprise Autonomous Knowledge Assistant

A production-quality, multi-document Retrieval-Augmented Generation (RAG) platform built with **FastAPI**, **LangChain**, **ChromaDB**, **Sentence Transformers / Cross-Encoder Reranking**, **SQLite/PostgreSQL**, and **React 18 + Tailwind CSS 3**.

---

## Key Capabilities

- **Multi-Document PDF Ingestion & Semantic Chunking**: Validates file extensions, MIME types, file size, and `%PDF-` signatures; prevents duplicate ingestion with SHA-256 hashing; extracts page-level text via PyMuPDF with a pluggable OCR extension interface (`BaseOCRProvider`) for scanned PDFs; chunks along headings, paragraphs, and list boundaries using `tiktoken` budgets.
- **Hybrid Retrieval + Cross-Encoder Reranking**: Combines persistent **ChromaDB** dense vector search with **BM25Okapi** sparse keyword retrieval via **Reciprocal Rank Fusion (RRF)**, followed by Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`), duplicate passage pruning, and configurable relevance thresholds.
- **Advanced Prompt Engineering & Configurable LLMs**: Supports **Google Gemini** and **OpenAI** via environment variables with Enterprise Knowledge Analyst persona, multi-scenario few-shot prompting, private structured reasoning, and Pydantic-validated JSON output with automatic repair retries.
- **Multi-Layer Hallucination & Security Guardrails**:
  - Input validation and prompt injection blocking.
  - Untrusted document delimiter isolation (`<retrieved_evidence untrusted="true">`) and chunk neutralization.
  - Citation cross-verification (`chunk_id`, `document_name`, `page_number`, and quoted evidence overlap).
  - Independent factual grounding verification (`HallucinationChecker`).
  - Secret-redacting structured logging and strict safe refusal fallback.
- **Enterprise Conversational UI & Telemetry**: Drag-and-drop multi-PDF upload, document scope filtering, SSE streaming responses, clickable page-level citations with highlighted source page preview, conversation memory, document summarization, multi-document comparison/conflict detection, and a live performance & knowledge-gap analytics dashboard.

---

## Architecture Diagram

```mermaid
flowchart TB
    UI["React 18 + Tailwind CSS 3 UI"] -->|REST / SSE| API["FastAPI Gateway (Rate Limit, CORS, Validation)"]
    API --> ING["Ingestion Pipeline (PyMuPDF, OCR Hook, SHA-256, Semantic Chunker)"]
    ING --> VDB["ChromaDB (HuggingFace Embeddings)"]
    ING --> BM25["BM25 Sparse Index"]
    ING --> DB["SQLite / PostgreSQL (Docs, Chunks, History, Metrics)"]

    API --> RAG["RAG Orchestrator"]
    RAG --> QP["Stage 1: Follow-Up Query Rewriter"]
    QP --> HYB["Stage 2: Hybrid Search (Dense + BM25 + RRF)"]
    HYB --> RR["Stage 3: Cross-Encoder Reranker"]
    RR --> REL["Stage 4-5: Relevance Gate & Token-Budgeted Context"]
    REL --> LLM["LangChain LLM Provider (Gemini / OpenAI)"]
    LLM --> VER["Guardrails (Citation Validator + Hallucination Verifier + Secret Scrubber)"]
```

---

## Project Structure

```text
├── .env.example
├── .gitignore
├── docker-compose.yml
├── sample_docs/                        # Generated technical sample PDFs
├── backend/
│   ├── Dockerfile
│   ├── pyproject.toml
│   ├── requirements.txt
│   ├── scripts/generate_sample_docs.py
│   ├── app/
│   │   ├── main.py
│   │   ├── core/                       # config.py, logging.py, security.py, tokenizer.py
│   │   ├── db/                         # database.py, models.py
│   │   ├── ingestion/                  # ocr.py, extractor.py, chunker.py, pipeline.py
│   │   ├── embeddings/                 # base.py, huggingface.py
│   │   ├── vectorstore/                # base.py, chroma_store.py
│   │   ├── retrieval/                  # query_processor.py, bm25_index.py, hybrid_retriever.py, reranker.py, context_builder.py, relevance.py
│   │   ├── llm/                        # base.py, factory.py, gemini_provider.py, openai_provider.py
│   │   ├── prompts/                    # system_persona.py, few_shot.py, templates.py
│   │   ├── guardrails/                 # input_guard.py, citation_validator.py, hallucination_checker.py, output_guard.py
│   │   ├── memory/                     # conversation_memory.py
│   │   ├── services/                   # document_service.py, rag_service.py, analytics_service.py, advanced_rag.py
│   │   ├── evaluation/                 # rag_eval.py
│   │   └── api/routes/                 # health, documents, chat, sources, analytics, advanced
│   └── tests/                          # Pytest unit, API integration, and RAG evaluation suites
└── frontend/
    ├── Dockerfile
    ├── nginx.conf
    ├── package.json
    └── src/
        ├── api/client.ts
        ├── components/
        └── tests/
```

---

## Local Setup & Running

### 1. Configure Environment

```bash
cp .env.example .env
# Edit .env and set LLM_PROVIDER (gemini or openai) and your API key (GEMINI_API_KEY or OPENAI_API_KEY)
```

### 2. Run Backend (FastAPI)

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Swagger API documentation is available at `http://localhost:8000/docs`.

### 3. Run Frontend (React + Vite)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Upload the sample PDFs in `sample_docs/` to test multi-document Q&A, citation previews, summarization, and document comparison.

---

## Docker Deployment

```bash
cp .env.example .env
# Populate GEMINI_API_KEY or OPENAI_API_KEY in .env
docker compose up --build -d
```

- Frontend UI: `http://localhost:3000`
- Backend API & Swagger Docs: `http://localhost:8000/docs`

---

## API Reference Summary

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Readiness, active LLM status, document/vector counts |
| `POST` | `/api/documents/upload` | Multi-PDF ingestion with validation and SHA-256 deduplication |
| `GET` | `/api/documents` | List ingested documents |
| `GET` | `/api/documents/{id}` | Retrieve document metadata |
| `DELETE` | `/api/documents/{id}` | Remove document, SQLite records, ChromaDB vectors, and BM25 entries |
| `POST` | `/api/documents/{id}/summarize` | Generate cached executive & technical summary |
| `POST` | `/api/chat` | Grounded RAG query with verified citations and telemetry |
| `POST` | `/api/chat/stream` | Server-Sent Events (SSE) streaming RAG response |
| `GET` | `/api/chat/history` | List conversations |
| `GET` | `/api/chat/{conversation_id}` | Retrieve conversation messages |
| `DELETE` | `/api/chat/{conversation_id}` | Clear/delete conversation |
| `POST` | `/api/chat/messages/{message_id}/feedback` | Submit helpful/unhelpful rating |
| `GET` | `/api/sources/{document_id}/pages/{page_number}` | Retrieve page text and indexed chunks for citation preview |
| `POST` | `/api/advanced/compare` | Compare multiple documents and detect conflicts |
| `GET` | `/api/analytics` | Query latency averages, frequent queries, feedback, and knowledge gaps |

---

## Automated Testing & RAG Evaluation

### Backend Tests (Unit, Integration, Guardrails, RAG Evaluation)

```bash
cd backend
pytest tests -v
```

### Frontend Tests & Production Build

```bash
cd frontend
npm test
npm run build
```
