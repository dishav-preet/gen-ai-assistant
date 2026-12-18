"""Semantic retriever over the ChromaDB vector store."""

from typing import Any

from app.config import settings
from app.embeddings.embedder import Embedder, embedder as default_embedder
from app.vectorstore.chroma_store import ChromaStore, vector_store as default_store


class Retriever:
    """Retrieves top-k relevant chunks for a user query."""

    def __init__(
        self,
        store: ChromaStore | None = None,
        emb: Embedder | None = None,
    ) -> None:
        self.store = store or default_store
        self.embedder = emb or default_embedder

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """Embed the query and return the most similar chunks from ChromaDB."""
        cleaned = query.strip()
        if not cleaned:
            return []
        k = top_k if top_k is not None else settings.top_k
        query_vec = self.embedder.embed_query(cleaned)
        return self.store.query(query_vec, top_k=k)


retriever = Retriever()
