"""Document ingestion and management endpoints."""

from pathlib import Path
import tempfile
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.embeddings.embedder import embedder
from app.ingestion.chunker import chunk_documents
from app.ingestion.loaders import LOADERS, load_document
from app.vectorstore.chroma_store import vector_store

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)) -> dict[str, Any]:
    """Upload, chunk, embed, and store a document in ChromaDB."""
    filename = Path(file.filename or "").name
    if not filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    ext = Path(filename).suffix.lower()
    if ext not in LOADERS:
        supported = ", ".join(sorted(LOADERS.keys()))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: {supported}",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / filename
        tmp_path.write_bytes(content)

        docs = load_document(tmp_path)
        if not docs:
            raise HTTPException(status_code=400, detail="No text could be extracted from file.")

        chunks = chunk_documents(docs)
        embeddings = embedder.embed_texts([c.text for c in chunks])
        added = vector_store.add_chunks(chunks, embeddings)

    return {
        "filename": filename,
        "file_type": ext.lstrip("."),
        "chunks_indexed": added,
        "total_chunks": vector_store.count(),
    }


@router.get("")
def list_documents() -> dict[str, Any]:
    """List all indexed source documents and their chunk counts."""
    docs = vector_store.list_documents()
    return {"documents": docs, "total_chunks": vector_store.count()}


@router.delete("/{source}")
def delete_document(source: str) -> dict[str, Any]:
    """Delete all chunks associated with a source filename."""
    deleted = vector_store.delete_document(source)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"Document '{source}' not found.")
    return {"deleted_source": source, "chunks_removed": deleted}
