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
_PHONE_RE = re.compile(
    r"(?:\+\d{1,3}[\s-]?(?:\(\d{3}\)|\d{3})[\s-]?\d{3}[\s-]?\d{4}\b|\(\d{3}\)[\s-]?\d{3}[\s-]?\d{4}\b|\b\d{3}-\d{3}-\d{4}\b)"
)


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

_CITATION_RE = re.compile(r"\[(\d+)\]")


def validate_citations(answer: str, num_citations: int) -> tuple[str, list[int]]:
    """Verify inline [n] citations exist in 1..num_citations.

    Returns (validated_answer, invalid_citation_numbers).
    """
    found = [int(n) for n in _CITATION_RE.findall(answer)]
    invalid = sorted({n for n in found if n < 1 or n > num_citations})

    # Strip invalid citation tags so users never see broken [n] references
    cleaned = answer
    for bad in invalid:
        cleaned = re.sub(rf"\s*\[{bad}\]", "", cleaned)

    # If no valid citations remain and it isn't a refusal, add a grounding warning
    has_valid = any(1 <= n <= num_citations for n in found)
    lower = cleaned.lower()
    is_refusal = (
        "do not have enough information" in lower
        or "cannot find" in lower
        or "not enough information" in lower
    )
    if num_citations == 0 or (not has_valid and not is_refusal):
        cleaned = (
            f"{cleaned.strip()}\n\n"
            "*(Note: This response could not be verified against inline source citations.)*"
        )

    return cleaned, invalid