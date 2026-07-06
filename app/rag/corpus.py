"""Carga del corpus, fragmentación e indexado; herramienta de recuperación.

`Retriever` es la fachada que usan tanto el grafo de agentes como el servidor
MCP para buscar en el corpus: un único punto de entrada a la capa RAG.
"""

from pathlib import Path

from app.config import Settings
from app.models import RetrievedChunk
from app.rag.embeddings import LocalHashingEmbedding
from app.rag.vector_store import InMemoryVectorStore


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Divide el texto en fragmentos de `chunk_size` palabras con solapamiento."""
    words = text.split()
    if not words:
        return []
    step = max(1, chunk_size - overlap)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        fragment = " ".join(words[start : start + chunk_size]).strip()
        if fragment:
            chunks.append(fragment)
        if start + chunk_size >= len(words):
            break
    return chunks


class Retriever:
    """Fachada de recuperación sobre el vector store."""

    def __init__(self, store: InMemoryVectorStore, top_k: int) -> None:
        self._store = store
        self._default_top_k = top_k

    @property
    def size(self) -> int:
        return len(self._store)

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Busca en el corpus los fragmentos más relevantes."""
        return self._store.search(query, top_k or self._default_top_k)


def build_retriever_from_documents(
    documents: dict[str, str], settings: Settings
) -> Retriever:
    """Indexa un diccionario `{doc_id: texto}` y devuelve un `Retriever`.

    Útil en tests: permite construir un corpus en memoria sin tocar el disco.
    """
    store = InMemoryVectorStore(embedder=LocalHashingEmbedding(settings.embedding_dim))
    for doc_id, text in documents.items():
        for i, fragment in enumerate(
            chunk_text(text, settings.chunk_size, settings.chunk_overlap)
        ):
            store.add(doc_id=doc_id, chunk_id=f"{doc_id}#{i}", text=fragment)
    return Retriever(store, settings.top_k)


def load_corpus(settings: Settings) -> dict[str, str]:
    """Lee los archivos .md/.txt de `settings.corpus_dir` como `{doc_id: texto}`."""
    corpus_dir = Path(settings.corpus_dir)
    documents: dict[str, str] = {}
    if not corpus_dir.exists():
        return documents
    for path in sorted(corpus_dir.glob("*")):
        if path.suffix.lower() in {".md", ".txt"} and path.is_file():
            documents[path.stem] = path.read_text(encoding="utf-8")
    return documents


def build_retriever(settings: Settings) -> Retriever:
    """Construye el `Retriever` a partir del corpus en disco."""
    return build_retriever_from_documents(load_corpus(settings), settings)
