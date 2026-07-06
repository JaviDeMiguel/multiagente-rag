"""Vector store en memoria con búsqueda por similitud de coseno.

Suficiente para un corpus pequeño/mediano y 100% offline. La interfaz (`add`,
`search`) es la misma que expondría un vector store real (Chroma, FAISS,
pgvector), por lo que migrar solo afecta a este archivo.
"""

from dataclasses import dataclass, field

from app.models import RetrievedChunk
from app.rag.embeddings import LocalHashingEmbedding, cosine_similarity


@dataclass
class _Entry:
    doc_id: str
    chunk_id: str
    text: str
    embedding: list[float]


@dataclass
class InMemoryVectorStore:
    """Almacén de vectores con recuperación top-k por coseno."""

    embedder: LocalHashingEmbedding
    _entries: list[_Entry] = field(default_factory=list)

    def add(self, doc_id: str, chunk_id: str, text: str) -> None:
        """Indexa un fragmento calculando su embedding."""
        self._entries.append(
            _Entry(
                doc_id=doc_id,
                chunk_id=chunk_id,
                text=text,
                embedding=self.embedder.embed(text),
            )
        )

    def __len__(self) -> int:
        return len(self._entries)

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Devuelve los `top_k` fragmentos más similares a la consulta."""
        if not self._entries:
            return []
        query_vec = self.embedder.embed(query)
        scored = [
            RetrievedChunk(
                doc_id=e.doc_id,
                chunk_id=e.chunk_id,
                text=e.text,
                score=cosine_similarity(query_vec, e.embedding),
            )
            for e in self._entries
        ]
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]
