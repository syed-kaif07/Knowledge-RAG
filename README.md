# Knowledge RAG

Production-grade Retrieval-Augmented Generation (RAG) system for querying AI and machine learning research papers. Features dual ingestion pipelines (LlamaParse markdown + PyPDF), hybrid search (ChromaDB vector search + BM25 keyword search), Cohere reranking, a 3-tier guardrail system (relevance gating, prompt isolation, citation validation), Groq LLM failover, and live RAGAS evaluation.

---

## Key Highlights

- **Dual Ingestion**:
  - **LlamaParse**: Converts PDFs to Markdown preserving tables, equations, and code hierarchy via `MarkdownHeaderTextSplitter` and recursive token chunking.
  - **PyPDF**: Page-based extraction with recursive character splitting.
- **Isolated Dual Indices**:
  - LlamaParse index stored in local `chroma_db_llamaparse/` and `bm25_llamaparse.pkl`.
  - PyPDF index stored in MongoDB Atlas Vector Search / `chroma_db/` and `bm25.pkl`.
- **Hybrid Retrieval & Reranking**:
  - Combines dense semantic search (`perplexity/pplx-embed-v1-4b` via OpenRouter) and sparse lexical search (`rank-bm25`) using Reciprocal Rank Fusion ($k=60$).
  - Top 15 fused candidates reranked to top 5 via Cohere (`rerank-english-v3.0`).
- **3-Tier Guardrail System**:
  - **Tier 1 (Input Firewall)**: Unicode NFKC normalization, length capping (1,000 chars), and bounded regex filters blocking prompt injections, persona hijacks, and DDL/SQL attacks before retrieval.
  - **Tier 2 (Relevance Gate & Prompt Hardening)**: Short-circuits queries scoring $<0.05$ on Cohere rerank without calling LLM; isolates untrusted inputs using XML tags (`<retrieved_context>`, `<user_query>`) and dynamic runtime canary tokens.
  - **Tier 3 (Output Verification)**: Canary leak scanning, exact fallback detection, and file stem token-boundary origin validation to eliminate ungrounded citations.
- **Inference Resilience**:
  - Primary LLM: NVIDIA NIM (`nvidia/nemotron-3.5-lightning-30b-a3b`).
  - Automatic failover to Groq (`openai/gpt-oss-120b`) on timeouts or 503 service overloads with exponential backoff.
- **Live RAGAS 0.4.3 Evaluation**:
  - Real-time scoring for Faithfulness, Answer Relevancy, and Context Utilization.
  - Shielded execution: runs only on verified grounded answers to prevent NaN score contamination.

---

## Architecture

![Knowledge RAG Architecture](assets/rag_architecture.png)

---

## Tech Stack

| Component | Technology |
| :--- | :--- |
| **Primary LLM** | NVIDIA NIM (`nvidia/nemotron-3.5-lightning-30b-a3b`) |
| **Failover LLM** | Groq (`openai/gpt-oss-120b`) |
| **Embeddings** | OpenRouter (`perplexity/pplx-embed-v1-4b`) |
| **Vector DB** | ChromaDB & MongoDB Atlas Vector Search |
| **Sparse Search** | BM25 (`rank-bm25`) |
| **Reranker** | Cohere (`rerank-english-v3.0`) |
| **Document Parsers** | LlamaParse (Markdown) & PyPDF |
| **Guardrails** | 3-Tier Guardrail Pipeline (`src/guardrails.py`) |
| **Evaluation** | RAGAS 0.4.3 |
| **Backend API** | FastAPI & Uvicorn |
| **Frontend** | Vanilla HTML5, CSS3, JavaScript (Dark Theme) |

---

## Project Structure

```
RAG/
├── src/
│   ├── config.py                 # Paths, models, chunk sizes, and API configurations
│   ├── guardrails.py             # 3-tier guardrails (input firewall, delimiters, output validation)
│   ├── retrieval.py              # Parallel hybrid search, RRF fusion, Cohere reranking
│   ├── generation.py             # XML-isolated prompt template, LLM generation, Groq failover
│   ├── markdown_ingestion.py     # LlamaParse markdown loading, header chunking, and indexing
│   ├── llamaparse_ingestion.py   # LlamaParse PDF-to-Markdown batch conversion script
│   ├── ingestion.py              # PyPDF loading, chunking, and MongoDB Atlas/BM25 indexing
│   ├── eval_ragas.py             # RAGAS 0.4.3 evaluation logic with NaN protection
│   ├── reviewer.py               # Telemetry log scanner and daily system briefing generator
│   └── error_handler.py          # Structured file and console logging
├── eval_workflow/
│   └── run_baseline_eval.py      # Automated 20-question benchmark evaluation script
├── docs/                         # Local folder for source PDFs (gitignored; hosted on Google Drive)
├── parsed_docs/llamaparse/       # Converted Markdown documents
├── chroma_db/                    # PyPDF Chroma database
├── chroma_db_llamaparse/         # LlamaParse Chroma database
├── tested_queries/               # Benchmark query suites (SET-1, SET-2, SET-3, SET-4)
├── server.py                     # FastAPI application and API routes
├── frontend/                     # Custom dark web interface
│   ├── index.html                # Application layout (Chat, RAGAS Dashboard, Reviewer)
│   ├── style.css                 # Dark theme responsive styling
│   └── app.js                    # Contract-driven UI state and API integration
├── Dockerfile                    # Container configuration (Python 3.12-slim)
├── .dockerignore                 # Excludes local environments, caches, and logs
├── requirements.txt              # Pinned Python dependencies
└── .env                          # API credentials (NVIDIA, Cohere, Groq, LlamaParse, Mongo)
```

---

## Setup & Installation

### 1. Virtual Environment Setup
```bash
python -m venv venv

# Windows
.\venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the root directory:
```env
NVIDIA_API_KEY=your_nvidia_api_key
COHERE_API_KEY=your_cohere_api_key
GROQ_API_KEY=your_groq_api_key
OPENROUTER_API_KEY=your_openrouter_api_key
LLAMA_CLOUD_API_KEY=your_llama_cloud_api_key
MONGO_URI=your_mongodb_atlas_uri
```

### 3. Configure Local Admin Credentials (`/admin`)
Create your gitignored local `admin_credentials.json` (stored with PBKDF2-SHA256 hashing, outside `.env`):
```bash
python -m src.auth
```

### 4. Research Papers Corpus (PDFs)
Pre-converted Markdown files are already included in `parsed_docs/llamaparse/` for immediate indexing. If you want the original source PDFs (for PyPDF mode or re-parsing), download them from the [Google Drive Corpus Folder](https://drive.google.com/drive/folders/14k1n5vceTKY6ElrqGzmIa9_v8s1jGcFc?usp=drive_link) into `docs/`.

---

## Usage

### 1. Ingestion
- **LlamaParse Markdown Mode (Recommended):**
  ```bash
  python parse_all_pdfs.py       # Convert docs/*.pdf to parsed_docs/llamaparse/*.md
  python index_llamaparse.py     # Index markdown chunks into chroma_db_llamaparse
  ```
- **PyPDF Standard Mode:**
  - Upload PDFs in the `/admin` console and click **Index Documents**.

### 2. Run Web Application
```bash
uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```
Open `http://localhost:8000` in your browser.

### 3. Run with Docker
```bash
docker build -t knowledgerag .
docker run -p 8000:8000 --env-file .env knowledgerag
```

### 4. Run Benchmark Evaluation
```bash
python eval_workflow/run_baseline_eval.py
```
