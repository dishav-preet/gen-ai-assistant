# Enterprise GenAI Knowledge Assistant

A Retrieval-Augmented Generation (RAG) assistant built with FastAPI, ChromaDB, `BAAI/bge-small-en-v1.5` embeddings, Groq (`openai/gpt-oss-20b`), and a Streamlit frontend. Upload enterprise documents in multiple formats and ask questions with inline `[n]` source citations.

## Features

- **Multi-format ingestion:** PDF, DOCX, TXT, CSV, XLSX (sheet-aware chunk IDs), and JSON
- **Cleaning & chunking:** Configurable chunk size (`CHUNK_SIZE=800`) and overlap (`CHUNK_OVERLAP=120`) with metadata preservation
- **Vector search:** Persistent ChromaDB store using cosine similarity and `BAAI/bge-small-en-v1.5` embeddings
- **Grounded RAG responses:** Groq LLM generation (`openai/gpt-oss-20b`) with inline `[1]` citations, cited-only sources, and 200-character excerpts
- **Guardrails & observability:** Prompt-injection filtering, relevance threshold, email/phone PII redaction, citation validation, `X-Request-ID` tracing, `GET /metrics`, and JSONL event logging (`data/logs/rag_events.jsonl`)
- **UI, API & tests:** FastAPI backend (`/health`, `/metrics`, document upload/list/delete, `/chat`), Streamlit frontend, and 26 automated `pytest` tests

## Architecture

```text
User (Streamlit UI)
  |
  v
FastAPI (X-Request-ID middleware)
  |
  +-- POST /documents/upload --> Loaders (PDF/DOCX/TXT/CSV/XLSX/JSON) --> Cleaner & Chunker --> ChromaDB
  +-- GET  /health           --> Service status & active model
  +-- GET  /metrics          --> Total requests, avg & p95 latency, status breakdown (from JSONL log)
  |
  +-- POST /chat
        |
        v
      Prompt-Injection Guardrail --(blocked)--> Refusal + log event
        |
        v
      ChromaDB Retrieval (top_k, BAAI/bge-small-en-v1.5) --(low_relevance)--> Refusal + log event
        |
        v
      Groq LLM (openai/gpt-oss-20b, PROMPT_VERSION=v1|v2|v3)
        |
        v
      PII Redaction (emails & formatted phones) + Citation Validation
        |
        v
      Filter to Used Citations Only + Structured JSONL Log (with request_id & guardrails)
        |
        v
      Response + X-Request-ID header