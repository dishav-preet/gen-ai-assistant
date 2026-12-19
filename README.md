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
```

## Setup and Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/dishav-preet/gen-ai-assistant.git
   cd gen-ai-assistant
   ```

2. **Create and activate a virtual environment (Windows PowerShell)**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   ```powershell
   Copy-Item .env.example .env
   ```
   Open `.env` and set `GROQ_API_KEY` to your own key. Never commit `.env`.

## Running the App

Use two terminals, both with `.venv` activated.

**Terminal 1: backend**
```bash
uvicorn app.main:app --reload
```

**Terminal 2: frontend**
```bash
streamlit run frontend/app.py
```

Backend API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

## Prompt Versions

Set `PROMPT_VERSION` in `.env` to choose the system prompt used by the RAG pipeline (see `app/rag/prompts.py`).

| Version | What it does |
|---|---|
| `v1` | Concise grounded answer with inline `[n]` citations |
| `v2` | Stricter grounding rules and explicit refusal wording |
| `v3` | Step-by-step reasoning before the final cited answer |

## Guardrails

- **Prompt-injection check:** Regex filter blocks attempts to override system instructions (`status="blocked"`).
- **Relevance threshold:** Low-similarity retrievals return a polite refusal instead of hallucinating (`status="low_relevance"`).
- **PII redaction:** Masks emails (`[REDACTED_EMAIL]`) and formatted phone numbers in answers and logs.
- **Citation validation:** Strips invalid `[n]` tags outside the retrieved range and returns only sources actually cited in the final answer.

## Observability

- Every response carries an `X-Request-ID` header.
- Each query appends one JSON line to `data/logs/rag_events.jsonl` with the request ID, status, latency per stage and guardrail outcomes.
- `GET /metrics` returns total requests, average and p95 latency, and counts by status (`ok`, `blocked`, `low_relevance`).

## Testing and Evaluation

```bash
pytest
```

To run the evaluation, first upload all files from `data/sample_docs/` in the app, make sure `GROQ_API_KEY` is set, then run:
```bash
python -m app.evaluation.evaluate
```
Results are saved to `docs/eval_report.md`.

## Evaluation Results

*(To be updated after regenerating `docs/eval_report.md` and running `latency_check.py`.)*

## Screenshots

![Upload and chat](docs/images/chat.png)
![Metrics](docs/images/metrics.png)
![Swagger docs](docs/images/swagger.png)

## Limitations and Future Work

- Guardrails use regular expressions, so paraphrased attacks can pass.
- The evaluation set has 18 questions and one LLM judge, so scores are indicative, not precise.
- Only Groq is supported as an LLM provider.
- Possible next steps: Docker image, GitHub Actions CI, a reranker, and a provider abstraction (for example Ollama).