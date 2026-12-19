# Enterprise GenAI Knowledge Assistant

A Retrieval-Augmented Generation (RAG) assistant built with FastAPI, ChromaDB, `BAAI/bge-small-en-v1.5` embeddings, Groq (`openai/gpt-oss-20b`), and a Streamlit frontend. Upload enterprise documents in multiple formats and ask questions with inline `[n]` source citations.

## Features

- **Multi-format ingestion:** PDF, DOCX, TXT, CSV, XLSX (sheet-aware chunk IDs), and JSON
- **Cleaning & chunking:** Configurable chunk size (`CHUNK_SIZE=800`) and overlap (`CHUNK_OVERLAP=120`) with metadata preservation
- **Vector search:** Persistent ChromaDB store using cosine similarity and `BAAI/bge-small-en-v1.5` embeddings
- **Grounded RAG responses:** Groq LLM generation (`openai/gpt-oss-20b`) with inline `[1]` citations and 200-character source excerpts
- **Guardrails & observability:** Prompt-injection regex filtering, PII redaction, low-relevance fallback, and JSONL event logging (`data/logs/rag_events.jsonl`)
- **UI & API:** FastAPI backend (`/health`, document upload/list/delete, `/chat`) + Streamlit frontend

## Architecture

```
Upload (PDF/DOCX/TXT/CSV/XLSX/JSON)
   -> Loader -> Cleaner -> Chunker -> bge-small-en-v1.5 Embeddings -> ChromaDB

Query -> Injection Check -> ChromaDB Retriever -> Groq LLM (openai/gpt-oss-20b)
      -> Citation Formatting & PII Redaction -> JSONL Log -> FastAPI / Streamlit UI
```

## Setup & Installation

1. **Clone the repository**
   ```bash
   git clone [https://github.com/dishav-preet/gen-ai-assistant.git](https://github.com/dishav-preet/gen-ai-assistant.git)
   cd gen-ai-assistant
   ```

2. **Create and activate a virtual environment**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   Copy `.env.example` to `.env` and add your Groq API key:
   ```powershell
   Copy-Item .env.example .env
   ```
   ```env
   GROQ_API_KEY=your_actual_groq_api_key
   GROQ_MODEL=openai/gpt-oss-20b
   ```

## Running the App

Start the backend and frontend in two separate terminals (with `.venv` activated in both):

**Terminal 1 — FastAPI Backend**
```bash
uvicorn app.main:app --reload
```

**Terminal 2 — Streamlit Frontend**
```bash
streamlit run frontend/app.py
```

## Testing & Evaluation

Run the automated test suite:
```bash
pytest
```

Run the evaluation script:
```bash
python -m app.evaluation.evaluate
```