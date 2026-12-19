"""Structured JSONL observability logger for RAG queries."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from app.guardrails.safety import redact_pii

LOG_FILE = Path("data/logs/rag_events.jsonl")


def log_rag_event(
    question: str,
    model: str,
    prompt_version: str,
    latency_ms: float,
    num_hits: int,
    top_score: float,
    status: str = "ok",
    retrieve_ms: float = 0.0,
    generate_ms: float = 0.0,
    request_id: str | None = None,
    guardrails: dict[str, Any] | None = None,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Append a structured RAG telemetry event as a single JSON line."""
    target = log_path or LOG_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    event: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "question": redact_pii(question),
        "model": model,
        "prompt_version": prompt_version,
        "retrieve_ms": round(retrieve_ms, 1),
        "generate_ms": round(generate_ms, 1),
        "latency_ms": round(latency_ms, 2),
        "num_hits": num_hits,
        "top_score": round(top_score, 4),
        "status": status,
        "guardrails": guardrails or {},
    }
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, ensure_ascii=False) + "\n")
    return event