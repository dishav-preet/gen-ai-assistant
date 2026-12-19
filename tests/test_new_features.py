"""Unit tests for citations, prompts, retrieval metrics, /metrics, X-Request-ID, and PII redaction."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

import app.api.routes_system as routes_system
from app.evaluation.evaluate import _retrieval_metrics
from app.guardrails.safety import redact_pii, validate_citations
from app.main import app
from app.rag.prompts import get_system_prompt

client = TestClient(app)


# --- PII redaction (Change 2) ---

def test_redact_pii_masks_email_and_formatted_phones() -> None:
    text = "Contact alice@example.com or 415-555-0123 / (415) 555-0123 / +1 415 555 0123."
    out = redact_pii(text)
    assert "[REDACTED_EMAIL]" in out
    assert out.count("[REDACTED_PHONE]") == 3
    assert "alice@example.com" not in out


def test_redact_pii_preserves_plain_amounts_and_spaced_numbers() -> None:
    text = "Total budget 1 200 000 5000 and invoice amount 450000."
    assert redact_pii(text) == text


# --- Citation validation ---

def test_validate_citations_valid() -> None:
    answer, invalid = validate_citations("Employees get 20 days of leave [1].", 3)
    assert "[1]" in answer
    assert invalid == []


def test_validate_citations_strips_invalid_tag() -> None:
    answer, invalid = validate_citations("Fact [1] and bogus [9].", 2)
    assert "[1]" in answer
    assert "[9]" not in answer
    assert invalid == [9]


def test_validate_citations_refusal_has_no_invalid_tags() -> None:
    text = "I could not find relevant information in your documents to answer that question."
    answer, invalid = validate_citations(text, 2)
    assert "could not find" in answer.lower()
    assert invalid == []


def test_validate_citations_missing_citation() -> None:
    answer, invalid = validate_citations("Employees get 20 days of annual leave.", 2)
    assert invalid == []
    assert "employees get 20 days" in answer.lower()


# --- System prompts ---

def test_get_system_prompt_versions_and_fallback() -> None:
    p1 = get_system_prompt("v1")
    p2 = get_system_prompt("v2")
    p3 = get_system_prompt("v3")
    fallback = get_system_prompt("unknown-version-xyz")

    assert isinstance(p1, str) and p1.strip()
    assert isinstance(p2, str) and p2.strip()
    assert isinstance(p3, str) and p3.strip()
    assert fallback == p1


# --- Retrieval metrics ---

def test_retrieval_metrics_hit_miss_and_rank3() -> None:
    citations = [
        {"source": "budgets.csv"},
        {"source": "faqs.json"},
        {"source": "policy.txt"},
    ]
    assert _retrieval_metrics(citations, "budgets.csv") == (True, 1.0)
    assert _retrieval_metrics(citations, "policy.txt") == (True, 1.0 / 3)
    assert _retrieval_metrics(citations, "missing.pdf") == (False, 0.0)


# --- X-Request-ID middleware ---

def test_request_id_generated_and_echoed() -> None:
    r1 = client.get("/health")
    assert r1.status_code == 200
    assert r1.headers.get("X-Request-ID")

    custom_id = "test-req-12345"
    r2 = client.get("/health", headers={"X-Request-ID": custom_id})
    assert r2.status_code == 200
    assert r2.headers.get("X-Request-ID") == custom_id


# --- GET /metrics ---

def test_metrics_empty_log(tmp_path: Path, monkeypatch) -> None:
    empty_log = tmp_path / "rag_events.jsonl"
    monkeypatch.setattr(routes_system, "LOG_FILE", empty_log)

    resp = client.get("/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_requests"] == 0
    assert data["p95_latency_ms"] == 0.0
    assert data["status_counts"] == {}


def test_metrics_populated_log(tmp_path: Path, monkeypatch) -> None:
    log_file = tmp_path / "rag_events.jsonl"
    events = [
        {"latency_ms": 100.0, "retrieve_ms": 20.0, "generate_ms": 80.0, "status": "ok"},
        {"latency_ms": 200.0, "retrieve_ms": 30.0, "generate_ms": 170.0, "status": "ok"},
        {"latency_ms": 50.0, "retrieve_ms": 50.0, "generate_ms": 0.0, "status": "low_relevance"},
        {"latency_ms": 10.0, "retrieve_ms": 0.0, "generate_ms": 0.0, "status": "blocked"},
    ]
    log_file.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    monkeypatch.setattr(routes_system, "LOG_FILE", log_file)

    resp = client.get("/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_requests"] == 4
    assert data["p95_latency_ms"] == 200.0
    assert data["status_counts"] == {"ok": 2, "low_relevance": 1, "blocked": 1}