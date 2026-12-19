"""Embedding model wrapper using sentence-transformers."""

from sentence_transformers import SentenceTransformer

from app.config import settings


class Embedder:
    """Lazy-loaded local embedding model for documents and queries."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.embedding_model
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        """Load the embedding model on first use."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of text chunks into normalized vectors."""
        if not texts:
            return []
        vectors = self.model.encode(texts, normalize_embeddings=True)
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Embed a single user query into a normalized vector."""
        vector = self.model.encode(query, normalize_embeddings=True)
        return vector.tolist()


embedder = Embedder()
