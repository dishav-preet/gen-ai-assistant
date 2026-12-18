"""Lightweight input/output guardrails for the RAG pipeline."""

import re

_INJECTION_PATTERNS = [
    re.compile(r"ignore (all |any )?(previous|prior) instructions", re.IGNORECASE),
    re.compile(r"disregard (all |any )?(previous|prior) instructions", re.IGNORECASE),
    re.compile(r"reveal (your|the) system prompt", re.IGNORECASE),
    re.compile(r"show (your|the) system prompt", re.IGNORECASE),
    re.compile(r"bypass (your |the )?(rules|guardrails|safety)", re.IGNORECASE),
]

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3}\)?[\s-]?)\d{3}[\s-]?\d{4}\b")


def is_prompt_injection(text: str) -> bool:
    """Return True if the input matches common prompt injection patterns."""
    return any(pattern.search(text) for pattern in _INJECTION_PATTERNS)


def redact_pii(text: str) -> str:
    """Mask email addresses and phone numbers in text."""
    masked = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    masked = _PHONE_RE.sub("[REDACTED_PHONE]", masked)
    return masked


def has_sufficient_relevance(hits: list[dict], min_score: float = 0.25) -> bool:
    """Return True if at least one retrieved chunk meets the similarity threshold."""
    if not hits:
        return False
    best_score = max(float(h.get("score", 0.0)) for h in hits)
    return best_score >= min_score
