"""Text cleaning utilities applied before chunking."""

import re


def clean_text(text: str) -> str:
    """Normalize whitespace, line breaks, and strip control characters."""
    if not text:
        return ""

    # Remove null bytes and non-printable control chars (keep \n and \t)
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Normalize Windows/Mac line endings to \n
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse repeated spaces/tabs on the same line
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    # Collapse 3+ consecutive newlines into 2 (preserve paragraph breaks)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()
