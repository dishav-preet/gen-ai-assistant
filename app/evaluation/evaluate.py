"""Evaluation script for the RAG pipeline with Hit Rate@k, MRR, and prompt A/B comparison."""

from pathlib import Path
import time
from typing import Any

from app.config import settings
from app.rag.pipeline import rag_pipeline

DEFAULT_EVAL_SET = [
    {
        "question": "How many days of paid annual leave do employees get?",
        "expected_keywords": ["20", "annual leave"],
        "expected_source": "policy.txt",
    },
    {
        "question": "How many sick days are employees entitled to?",
        "expected_keywords": ["12", "sick leave"],
        "expected_source": "policy.txt",
    },
    {
        "question": "How many days per week can employees work remotely?",
        "expected_keywords": ["2", "remote"],
        "expected_source": "remote_work.docx",
    },
    {
        "question": "What does the remote work policy cover?",
        "expected_keywords": ["remote"],
        "expected_source": "remote_work.docx",
    },
    {
        "question": "What information is in the budgets document?",
        "expected_keywords": ["budget"],
        "expected_source": "budgets.csv",
    },
    {
        "question": "What departments or items have budgets listed?",
        "expected_keywords": ["budget"],
        "expected_source": "budgets.csv",
    },
    {
        "question": "What is listed in the services spreadsheet?",
        "expected_keywords": ["service"],
        "expected_source": "services.xlsx",
    },
    {
        "question": "Which services are documented in the knowledge base?",
        "expected_keywords": ["service"],
        "expected_source": "services.xlsx",
    },
    {
        "question": "What questions are answered in the FAQs?",
        "expected_keywords": ["faq"],
        "expected_source": "faqs.json",
    },
    {
        "question": "What does the audit document report?",
        "expected_keywords": ["audit"],
        "expected_source": "audit.pdf",
    },
]


def _retrieval_metrics(citations: list[dict[str, Any]], expected_source: str) -> tuple[bool, float]:
    """Compute (hit, reciprocal_rank) for expected_source against returned citations."""
    target = expected_source.lower()
    for rank, cite in enumerate(citations, start=1):
        source = str(cite.get("source", "")).lower()
        if target in source:
            return True, 1.0 / rank
    return False, 0.0


def evaluate(
    eval_set: list[dict[str, Any]] | None = None,
    prompt_version: str | None = None,
) -> dict[str, Any]:
    """Run eval questions through the RAG pipeline and compute retrieval + answer metrics."""
    cases = eval_set or DEFAULT_EVAL_SET
    original_version = settings.prompt_version
    if prompt_version:
        settings.prompt_version = prompt_version

    active_version = settings.prompt_version
    passed = 0
    cited = 0
    hits = 0
    mrr_sum = 0.0
    latencies: list[float] = []

    try:
        for idx, case in enumerate(cases, start=1):
            start = time.perf_counter()
            result = rag_pipeline.ask(case["question"])
            elapsed_ms = (time.perf_counter() - start) * 1000
            latencies.append(elapsed_ms)

            answer = result.get("answer", "").lower()
            citations = result.get("citations") or []

            ok = all(kw.lower() in answer for kw in case["expected_keywords"])
            has_cite = bool(citations)
            hit, rr = _retrieval_metrics(citations, case.get("expected_source", ""))

            if ok:
                passed += 1
            if has_cite:
                cited += 1
            if hit:
                hits += 1
            mrr_sum += rr

            print(
                f"[{active_version} {idx}/{len(cases)}] {'PASS' if ok else 'FAIL'} | "
                f"hit={hit} | rr={rr:.2f} | cited={has_cite} | {elapsed_ms:.0f}ms | Q: {case['question']}"
            )
    finally:
        settings.prompt_version = original_version

    total = len(cases)
    summary = {
        "prompt_version": active_version,
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 2) if total else 0.0,
        "hit_rate": round(hits / total, 2) if total else 0.0,
        "mrr": round(mrr_sum / total, 3) if total else 0.0,
        "citation_rate": round(cited / total, 2) if total else 0.0,
        "avg_latency_ms": round(sum(latencies) / total, 1) if total else 0.0,
    }
    print(f"\nSummary ({active_version}):", summary)
    return summary


def compare_prompts(
    versions: tuple[str, ...] = ("v1", "v2", "v3"),
    report_path: str = "docs/eval_report.md",
) -> list[dict[str, Any]]:
    """Run the eval suite across multiple prompt versions and save a Markdown report."""
    results = [evaluate(prompt_version=v) for v in versions]

    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Evaluation Report — Prompt Version Comparison",
        "",
        "| Prompt | Total | Pass Rate | Hit Rate@k | MRR | Citation Rate | Avg Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['prompt_version']}` | {r['total']} | {r['pass_rate']:.2f} | "
            f"{r['hit_rate']:.2f} | {r['mrr']:.3f} | {r['citation_rate']:.2f} | "
            f"{r['avg_latency_ms']:.1f} |"
        )
    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved comparison report to {report_path}")
    return results


if __name__ == "__main__":
    compare_prompts()