# Enterprise GenAI Knowledge Assistant

A modular Retrieval-Augmented Generation (RAG) knowledge assistant built with FastAPI, Streamlit, ChromaDB, `BAAI/bge-small-en-v1.5`, and the Groq API (`openai/gpt-oss-20b`).

## Features
- **Multi-format document ingestion:** PDF, DOCX, TXT, CSV, XLSX, and JSON
- **Chunking & embeddings:** Recursive character chunker with local `BAAI/bge-small-en-v1.5` embeddings
- **Persistent vector search:** ChromaDB with source metadata and chunk management
- **Grounded RAG chat:** Inline bracketed citations (`[1]`, `[2]`) with expandable excerpts and similarity scores
- **Guardrails & observability:** Prompt-injection blocking, email/phone PII redaction, low-relevance fallback, and JSONL telemetry (`data/logs/rag_events.jsonl`)
- **Evaluation:** Built-in evaluation script measuring pass rate, citation rate, and latency

## Quick Start

### 1. Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt