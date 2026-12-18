"""Document loaders for unstructured (PDF, DOCX, TXT) and structured (CSV, XLSX, JSON) files."""

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import pandas as pd
from docx import Document as DocxDocument
from pypdf import PdfReader


@dataclass
class LoadedDocument:
    """Standardized unit of extracted text and source metadata."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _row_to_sentence(row_index: int, row_dict: dict[str, Any]) -> str:
    """Convert a structured record into a readable sentence for embedding."""
    pairs = [f"{key}={value}" for key, value in row_dict.items() if pd.notna(value)]
    return f"Row {row_index}: " + ", ".join(pairs)


def load_txt(file_path: Path) -> list[LoadedDocument]:
    """Load plain text file as a single document."""
    text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return []
    return [
        LoadedDocument(
            text=text,
            metadata={"source": file_path.name, "file_type": "txt", "page": 1},
        )
    ]


def load_pdf(file_path: Path) -> list[LoadedDocument]:
    """Load PDF file, one LoadedDocument per non-empty page."""
    reader = PdfReader(str(file_path))
    docs: list[LoadedDocument] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(
                LoadedDocument(
                    text=text,
                    metadata={"source": file_path.name, "file_type": "pdf", "page": idx},
                )
            )
    return docs


def load_docx(file_path: Path) -> list[LoadedDocument]:
    """Load DOCX file paragraphs and tables into a single document."""
    doc = DocxDocument(str(file_path))
    parts: list[str] = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                parts.append(row_text)
    full_text = "\n".join(parts).strip()
    if not full_text:
        return []
    return [
        LoadedDocument(
            text=full_text,
            metadata={"source": file_path.name, "file_type": "docx", "page": 1},
        )
    ]


def load_csv(file_path: Path) -> list[LoadedDocument]:
    """Load CSV file, converting each row into a readable text unit."""
    df = pd.read_csv(file_path)
    docs: list[LoadedDocument] = []
    for idx, row in enumerate(df.to_dict(orient="records"), start=1):
        docs.append(
            LoadedDocument(
                text=_row_to_sentence(idx, row),
                metadata={"source": file_path.name, "file_type": "csv", "row": idx},
            )
        )
    return docs


def load_xlsx(file_path: Path) -> list[LoadedDocument]:
    """Load Excel workbook, converting each row across all sheets into text units."""
    sheets = pd.read_excel(file_path, sheet_name=None)
    docs: list[LoadedDocument] = []
    for sheet_name, df in sheets.items():
        for idx, row in enumerate(df.to_dict(orient="records"), start=1):
            docs.append(
                LoadedDocument(
                    text=_row_to_sentence(idx, row),
                    metadata={
                        "source": file_path.name,
                        "file_type": "xlsx",
                        "sheet": sheet_name,
                        "row": idx,
                    },
                )
            )
    return docs


def load_json(file_path: Path) -> list[LoadedDocument]:
    """Load JSON file (list of records or single object) into readable text units."""
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    records = raw if isinstance(raw, list) else [raw]
    docs: list[LoadedDocument] = []
    for idx, record in enumerate(records, start=1):
        if isinstance(record, dict):
            text = _row_to_sentence(idx, record)
        else:
            text = f"Row {idx}: {record}"
        docs.append(
            LoadedDocument(
                text=text,
                metadata={"source": file_path.name, "file_type": "json", "row": idx},
            )
        )
    return docs


LOADERS = {
    ".txt": load_txt,
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".csv": load_csv,
    ".xlsx": load_xlsx,
    ".json": load_json,
}


def load_document(file_path: str | Path) -> list[LoadedDocument]:
    """Dispatch to the right loader based on file extension."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        supported = ", ".join(sorted(LOADERS.keys()))
        raise ValueError(f"Unsupported file type '{path.suffix}'. Supported: {supported}")
    return loader(path)
