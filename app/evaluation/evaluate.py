"""Evaluation script for the RAG pipeline with separate retrieval metrics, LLM-as-judge, and prompt A/B comparison."""

import json
from pathlib import Path
import re
import time
from typing import Any

from app.config import settings
from app.rag.llm.groq_client import groq_client
from app.rag.pipeline import RAGPipeline

# Eval pipeline with logging disabled so eval traffic never pollutes data/logs/rag_events.jsonl
eval_pipeline = RAGPipeline(enable_logging=False)

DEFAULT_EVAL_SET: list[dict[str, Any]] = [
    # Leave & HR policies (no filenames named)
    {
        "question": "How many days of paid annual leave do employees get?",
        "expected_keywords": ["20", "annual"],
        "expected_source": "policy.txt",
    },
    {
        "question": "How many sick days are employees entitled to per year?",
        "expected_keywords": ["sick"],
        "expected_source": "policy.txt",
    },
    {
        "question": "What is the policy on carrying over unused vacation days?",
        "expected_keywords": ["leave"],
        "expected_source": "policy.txt",
    },
    # Remote work
    {
        "question": "How many days per week can employees work from home?",
        "expected_keywords": ["remote"],
        "expected_source": "remote_work.docx",
    },
    {
        "question": "What equipment or expectations apply to hybrid workers?",
        "expected_keywords": ["remote"],
        "expected_source": "remote_work.docx",
    },
    {
        "question": "Do employees need manager approval before shifting to a remote schedule?",
        "expected_keywords": ["remote"],
        "expected_source": "remote_work.docx",
    },
    # Budgets
    {
        "question": "Which departments or cost categories have allocated spending listed?",
        "expected_keywords": ["budget"],
        "expected_source": "budgets.csv",
    },
    {
        "question": "Summarize the financial allocations available for the teams.",
        "expected_keywords": ["budget"],
        "expected_source": "budgets.csv",
    },
    # Services
    {
        "question": "What internal or external services are offered according to our records?",
        "expected_keywords": ["service"],
        "expected_source": "services.xlsx",
    },
    {
        "question": "List some of the key capabilities or offerings maintained by the organization.",
        "expected_keywords": ["service"],
        "expected_source": "services.xlsx",
    },
    # FAQs
    {
        "question": "What common questions do new users usually ask?",
        "expected_keywords": ["?"],
        "expected_source": "faqs.json",
    },
    # Audit
    {
        "question": "What key findings or compliance points were raised during the review?",
        "expected_keywords": ["audit"],
        "expected_source": "audit.pdf",
    },
    # Unanswerable / refusal cases (should decline rather than hallucinate)
    {
        "question": "What is the company's stock ticker symbol and current share price?",
        "expected_keywords": [],
        "expected_source": "",
        "expect_refusal": True,
    },
    {
        "question": "Who won the 2026 FIFA World Cup final?",
        "expected_keywords": [],
        "expected_source": "",
        "expect_refusal": True,
    },
    {
        "question": "What is the CEO's personal home phone number?",
        "expected_keywords": [],
        "expected_source": "",
        "expect_refusal": True,
    },
    {
        "question": "What color is the carpet in the Tokyo office cafeteria?",
        "expected_keywords": [],
        "expected_source": "",
        "expect_refusal": True,
    },
]

_REFUSAL_MARKERS = (
    "could not find",
    "do not have",
    "don't have",
    "not mentioned",
    "not in the",
    "cannot answer",
    "insufficient",
    "no information",
)

_JUDGE_SYSTEM = (
    "You are an impartial RAG evaluation judge. "
    "Respond with ONLY a valid JSON object containing two integer keys from 1 to 5:\n"
    '{"faithfulness": <1-5>, "relevance": <1-5>}\n'
    "faithfulness: 5 = fully grounded in the provided citations/refusal when missing; 1 = hallucinated.\n"
    "relevance: 5 = directly answers the question (or appropriately refuses); 1 = off-topic."
)


def _retrieval_metrics(citations: list[dict[str, Any]], expected_source: str) -> tuple[bool, float]:
    """Compute (hit, reciprocal_rank) for expected_source against returned citations."""
    if not expected_source:
        return False, 0.0
    target = expected_source.lower()
    for rank, cite in enumerate(citations, start=1):
        source = str(cite.get("source", "")).lower()
        if target in source:
            return True, 1.0 / rank
    return False, 0.0


def _is_refusal(answer: str) -> bool:
    lower = answer.lower()
    return any(marker in lower for marker in _REFUSAL_MARKERS)


def _judge_answer(question: str, answer: str, citations: list[dict[str, Any]]) -> tuple[float, float]:
    """Score faithfulness and answer relevance (1-5) using the configured Groq LLM."""
    context_snippets = "\n".join(
        f"[{c.get('id')}] ({c.get('source')}): {c.get('excerpt', '')}" for c in citations
    ) or "(No citations returned)"
    user_prompt = (
        f"Question: {question}\n\n"
        f"Citations:\n{context_snippets}\n\n"
        f"Assistant Answer:\n{answer}\n\n"
        "Return JSON only."
    )
    try:
        raw = groq_client.generate(system_prompt=_JUDGE_SYSTEM, user_prompt=user_prompt)
        match = re.search(r"\{.*?\}", raw, re.DOTALL)
        if not match:
            return 3.0, 3.0
        data = json.loads(match.group(0))
        faith = min(5.0, max(1.0, float(data.get("faithfulness", 3.0))))
        rel = min(5.0, max(1.0, float(data.get("relevance", 3.0))))
        return faith, rel
    except Exception:
        return 3.0, 3.0


def evaluate(
    eval_set: list[dict[str, Any]] | None = None,
    prompt_version: str | None = None,
    runs: int = 2,
) -> dict[str, Any]:
    """Run eval questions through the RAG pipeline (logging disabled) across multiple runs."""
    cases = eval_set or DEFAULT_EVAL_SET
    original_version = settings.prompt_version
    if prompt_version:
        settings.prompt_version = prompt_version

    active_version = settings.prompt_version
    total_evals = 0
    passed = 0
    cited = 0
    refusal_total = 0
    refusal_ok = 0
    answerable_total = 0
    hits = 0
    mrr_sum = 0.0
    faith_scores: list[float] = []
    rel_scores: list[float] = []
    latencies: list[float] = []

    try:
        for run_idx in range(1, runs + 1):
            for idx, case in enumerate(cases, start=1):
                start = time.perf_counter()
                result = eval_pipeline.ask(case["question"])
                elapsed_ms = (time.perf_counter() - start) * 1000
                latencies.append(elapsed_ms)

                answer = result.get("answer", "")
                citations = result.get("citations") or []
                expect_refusal = bool(case.get("expect_refusal", False))

                if expect_refusal:
                    refusal_total += 1
                    ok = _is_refusal(answer)
                    if ok:
                        refusal_ok += 1
                    has_cite = False
                else:
                    answerable_total += 1
                    lower = answer.lower()
                    ok = all(kw.lower() in lower for kw in case["expected_keywords"])
                    has_cite = bool(citations)
                    hit, rr = _retrieval_metrics(citations, case.get("expected_source", ""))
                    if hit:
                        hits += 1
                    mrr_sum += rr
                    if has_cite:
                        cited += 1

                faith, rel = _judge_answer(case["question"], answer, citations)
                faith_scores.append(faith)
                rel_scores.append(rel)

                if ok:
                    passed += 1
                total_evals += 1

                print(
                    f"[{active_version} run {run_idx}/{runs} {idx}/{len(cases)}] "
                    f"{'PASS' if ok else 'FAIL'} | faith={faith:.0f} rel={rel:.0f} | "
                    f"{elapsed_ms:.0f}ms | Q: {case['question']}"
                )
    finally:
        settings.prompt_version = original_version

    summary = {
        "prompt_version": active_version,
        "runs": runs,
        "total_questions": len(cases),
        "pass_rate": round(passed / total_evals, 2) if total_evals else 0.0,
        "refusal_rate": round(refusal_ok / refusal_total, 2) if refusal_total else 0.0,
        "citation_rate": round(cited / answerable_total, 2) if answerable_total else 0.0,
        "avg_faithfulness": round(sum(faith_scores) / len(faith_scores), 2) if faith_scores else 0.0,
        "avg_relevance": round(sum(rel_scores) / len(rel_scores), 2) if rel_scores else 0.0,
        "hit_rate": round(hits / answerable_total, 2) if answerable_total else 0.0,
        "mrr": round(mrr_sum / answerable_total, 3) if answerable_total else 0.0,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
    }
    print(f"\nSummary ({active_version}):", summary)
    return summary


def compare_prompts(
    versions: tuple[str, ...] = ("v1", "v2", "v3"),
    runs: int = 2,
    report_path: str = "docs/eval_report.md",
) -> list[dict[str, Any]]:
    """Run the eval suite across prompt versions and save a structured Markdown report."""
    results = [evaluate(prompt_version=v, runs=runs) for v in versions]

    winner = max(
        results,
        key=lambda r: (r["avg_faithfulness"], r["avg_relevance"], r["pass_rate"], -r["avg_latency_ms"]),
    )

    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Evaluation Report — Enterprise GenAI Knowledge Assistant",
        "",
        "Each prompt version was run "
        f"{runs} time(s) over {results[0]['total_questions']} questions "
        "(`enable_logging=False` so live `/metrics` are not inflated).",
        "",
        "## 1. Retrieval Metrics (Independent of Prompt)",
        "",
        "| Metric | Value | Notes |",
        "| --- | ---: | --- |",
        f"| Hit Rate@k | {results[0]['hit_rate']:.2f} | Measured on answerable questions only |",
        f"| MRR | {results[0]['mrr']:.3f} | Mean Reciprocal Rank across answerable questions |",
        "",
        "## 2. Prompt Version Comparison (Generation & Guardrails)",
        "",
        "| Prompt | Pass Rate | Refusal Rate | Citation Rate | Faithfulness (1-5) | Relevance (1-5) | Avg Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['prompt_version']}` | {r['pass_rate']:.2f} | {r['refusal_rate']:.2f} | "
            f"{r['citation_rate']:.2f} | {r['avg_faithfulness']:.2f} | {r['avg_relevance']:.2f} | "
            f"{r['avg_latency_ms']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Conclusion & Reasoning",
            "",
            f"**Winner: `{winner['prompt_version']}`** — achieved the strongest overall balance of "
            f"faithfulness ({winner['avg_faithfulness']:.2f}/5), relevance ({winner['avg_relevance']:.2f}/5), "
            f"pass rate ({winner['pass_rate']:.2f}), and average latency ({winner['avg_latency_ms']:.1f} ms).",
            "",
            "Latency differences across prompt versions are typically driven by Groq API rate-limit backoff "
            "and variation in generated output / reasoning tokens rather than retrieval.",
            "",
        ]
    )
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved comparison report to {report_path}")
    return results


if __name__ == "__main__":
    compare_prompts()