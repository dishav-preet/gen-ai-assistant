"""Persistent ChromaDB vector store wrapper."""

from pathlib import Path
from typing import Any

import chromadb

from app.config import settings
from app.ingestion.chunker import TextChunk


class ChromaStore:
    """Wrapper around a persistent ChromaDB collection."""

    def __init__(
        self,
        persist_dir: str | None = None,
        collection_name: str = "enterprise_docs",
    ) -> None:
        self.persist_dir = persist_dir or settings.chroma_dir
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=self.persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> int:
        """Upsert text chunks and their embeddings into ChromaDB."""
        if not chunks:
            return 0
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=embeddings,
            metadatas=[c.metadata for c in chunks],
        )
        return len(chunks)

    def query(
        self,
        query_embedding: list[float],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return the top_k most similar chunks with metadata and distance score."""
        k = top_k if top_k is not None else settings.top_k
        count = self._collection.count()
        if count == 0:
            return []
        actual_k = min(k, count)
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=actual_k,
            include=["documents", "metadatas", "distances"],
        )
        hits: list[dict[str, Any]] = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]
        ids = results.get("ids", [[]])[0]

        for chunk_id, text, meta, dist in zip(ids, docs, metas, dists):
            hits.append(
                {
                    "chunk_id": chunk_id,
                    "text": text,
                    "metadata": meta,
                    "score": round(1.0 - float(dist), 4),
                }
            )
        return hits

    def list_documents(self) -> list[dict[str, Any]]:
        """Return unique source documents and their chunk counts."""
        data = self._collection.get(include=["metadatas"])
        counts: dict[str, int] = {}
        file_types: dict[str, str] = {}
        for meta in data.get("metadatas", []):
            src = str(meta.get("source", "unknown"))
            counts[src] = counts.get(src, 0) + 1
            file_types[src] = str(meta.get("file_type", "unknown"))
        return [
            {"source": src, "file_type": file_types[src], "chunks": cnt}
            for src, cnt in sorted(counts.items())
        ]

    def delete_document(self, source: str) -> int:
        """Delete all chunks belonging to a given source filename."""
        existing = self._collection.get(where={"source": source}, include=[])
        ids = existing.get("ids", [])
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def count(self) -> int:
        """Return total number of stored chunks."""
        return self._collection.count()


vector_store = ChromaStore()
