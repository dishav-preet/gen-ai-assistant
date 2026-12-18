"""Unit tests for all document loaders."""

import json
from pathlib import Path

import pandas as pd
from docx import Document as DocxDocument

from app.ingestion.loaders import load_document


def _create_sample_files(sample_dir: Path) -> None:
    """Create one minimal sample file of each supported format."""
    sample_dir.mkdir(parents=True, exist_ok=True)

    # TXT
    (sample_dir / "policy.txt").write_text(
        "Employees get 20 days of paid annual leave. Carryover is capped at 5 days.",
        encoding="utf-8",
    )

    # DOCX
    doc = DocxDocument()
    doc.add_paragraph("Remote Work Policy: Employees may work remotely up to 3 days per week.")
    doc.save(sample_dir / "remote_work.docx")

    # CSV
    df_csv = pd.DataFrame([
        {"employee": "Alice", "department": "Engineering", "budget": 5000},
        {"employee": "Bob", "department": "HR", "budget": 3000},
    ])
    df_csv.to_csv(sample_dir / "budgets.csv", index=False)

    # XLSX
    df_xlsx = pd.DataFrame([
        {"service": "AuthAPI", "sla": "99.9%", "owner": "Platform"},
        {"service": "BillingAPI", "sla": "99.95%", "owner": "Payments"},
    ])
    df_xlsx.to_excel(sample_dir / "services.xlsx", index=False)

    # JSON
    (sample_dir / "faqs.json").write_text(
        json.dumps([
            {"question": "How to reset password?", "answer": "Use the SSO self-service portal."},
            {"question": "Support hours?", "answer": "Monday to Friday, 9 AM to 6 PM."},
        ]),
        encoding="utf-8",
    )

    # Minimal valid 1-page PDF
    pdf_bytes = (
        b"%PDF-1.4\n"
        b"1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj\n"
        b"2 0 obj<< /Type /Pages /Kids [3 0 R] /Count 1 >>endobj\n"
        b"3 0 obj<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>endobj\n"
        b"4 0 obj<< /Length 55 >>stream\nBT /F1 12 Tf 20 100 Td (Security Audit Passed 2026) Tj ET\nendstream\nendobj\n"
        b"5 0 obj<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>endobj\n"
        b"xref\n0 6\n0000000000 65535 f \n"
        b"0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n"
        b"0000000241 00000 n \n0000000346 00000 n \n"
        b"trailer<< /Size 6 /Root 1 0 R >>\nstartxref\n416\n%%EOF\n"
    )
    (sample_dir / "audit.pdf").write_bytes(pdf_bytes)


def test_all_six_loaders() -> None:
    """Verify every supported file type loads text and metadata correctly."""
    sample_dir = Path("data/sample_docs")
    _create_sample_files(sample_dir)

    txt_docs = load_document(sample_dir / "policy.txt")
    assert len(txt_docs) == 1
    assert "20 days" in txt_docs[0].text
    assert txt_docs[0].metadata["file_type"] == "txt"

    docx_docs = load_document(sample_dir / "remote_work.docx")
    assert len(docx_docs) == 1
    assert "3 days per week" in docx_docs[0].text
    assert docx_docs[0].metadata["file_type"] == "docx"

    csv_docs = load_document(sample_dir / "budgets.csv")
    assert len(csv_docs) == 2
    assert "Alice" in csv_docs[0].text
    assert csv_docs[0].metadata["row"] == 1

    xlsx_docs = load_document(sample_dir / "services.xlsx")
    assert len(xlsx_docs) == 2
    assert "AuthAPI" in xlsx_docs[0].text
    assert "sheet" in xlsx_docs[0].metadata

    json_docs = load_document(sample_dir / "faqs.json")
    assert len(json_docs) == 2
    assert "SSO" in json_docs[0].text

    pdf_docs = load_document(sample_dir / "audit.pdf")
    assert len(pdf_docs) == 1
    assert "Security Audit" in pdf_docs[0].text
    assert pdf_docs[0].metadata["page"] == 1
