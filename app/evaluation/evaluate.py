"""Lightweight evaluation script for the RAG pipeline."""

import time
from typing import Any

from app.rag.pipeline import rag_pipeline

DEFAULT_EVAL_SET = [
    {
        "question": "How many days of paid annual leave do employees get?",
        "expected_keywords": ["20", "annual leave"],
    },
    {
        "question": "How many sick days are employees entitled to?",
        "expected_keywords": ["12", "sick leave"],
    },
    {
        "question": "How many days per week can employees work remotely?",
        "expected_keywords": ["2", "remote"],
    },
]


def evaluate(eval_set: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Run eval questions through the RAG pipeline and summarize metrics."""
    cases = eval_set or DEFAULT_EVAL_SET
    passed = 0
    cited = 0
    latencies: list[float] = []

    for idx, case in enumerate(cases, start=1):
        start = time.perf_counter()
        result = rag_pipeline.ask(case["question"])
        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies.append(elapsed_ms)

        answer = result.get("answer", "").lower()
        ok = all(kw.lower() in answer for kw in case["expected_keywords"])
        has_cite = bool(result.get("citations"))

        if ok:
            passed += 1
        if has_cite:
            cited += 1

        print(
            f"[{idx}/{len(cases)}] {'PASS' if ok else 'FAIL'} | "
            f"cited={has_cite} | {elapsed_ms:.0f}ms | Q: {case['question']}"
        )

    total = len(cases)
    summary = {
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 2) if total else 0.0,
        "citation_rate": round(cited / total, 2) if total else 0.0,
        "avg_latency_ms": round(sum(latencies) / total, 1) if total else 0.0,
    }
    print("\nSummary:", summary)
    return summary


if __name__ == "__main__":
    evaluate()
