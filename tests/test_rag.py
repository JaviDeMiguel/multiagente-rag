"""Tests de la capa RAG: embeddings, vector store y fragmentación."""

import pytest

from app.rag.corpus import build_retriever_from_documents, chunk_text
from app.rag.embeddings import LocalHashingEmbedding, cosine_similarity
from app.rag.vector_store import InMemoryVectorStore


@pytest.mark.parametrize("dim", [64, 256, 512])
def test_embedding_normalizado(dim):
    vector = LocalHashingEmbedding(dim).embed("recuperación aumentada por generación")
    assert len(vector) == dim
    norm = sum(v * v for v in vector) ** 0.5
    assert norm == pytest.approx(1.0, abs=1e-6)


def test_embedding_texto_vacio_es_vector_cero():
    assert LocalHashingEmbedding(32).embed("   ") == [0.0] * 32


def test_texto_relevante_mas_similar():
    emb = LocalHashingEmbedding(512)
    q = emb.embed("guardrails de entrada y salida")
    rel = emb.embed("los guardrails validan la entrada y la salida del modelo")
    irr = emb.embed("las plantas realizan la fotosíntesis con luz solar")
    assert cosine_similarity(q, rel) > cosine_similarity(q, irr)


def test_vector_store_devuelve_top_k_ordenado():
    store = InMemoryVectorStore(embedder=LocalHashingEmbedding(256))
    store.add("d1", "d1#0", "el protocolo MCP expone herramientas")
    store.add("d2", "d2#0", "la fotosíntesis ocurre en las plantas")
    store.add("d3", "d3#0", "MCP conecta clientes con herramientas externas")
    hits = store.search("¿qué es MCP y las herramientas?", top_k=2)
    assert len(hits) == 2
    assert hits[0].score >= hits[1].score
    assert hits[0].doc_id in {"d1", "d3"}


@pytest.mark.parametrize(
    "n_palabras, tam, solap, esperado",
    [(10, 10, 0, 1), (20, 10, 0, 2), (100, 30, 10, 5)],
)
def test_chunk_text_numero_fragmentos(n_palabras, tam, solap, esperado):
    texto = " ".join(f"w{i}" for i in range(n_palabras))
    assert len(chunk_text(texto, tam, solap)) == esperado


def test_retriever_indexa_y_busca(settings):
    retriever = build_retriever_from_documents(
        {"a": "texto sobre agentes y grafos de estado"}, settings
    )
    assert retriever.size >= 1
    assert retriever.search("agentes")  # devuelve algo
