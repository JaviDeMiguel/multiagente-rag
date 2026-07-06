"""Tests del servidor MCP y su herramienta de búsqueda."""

import asyncio

from app.mcp_server import build_mcp_server, search_corpus_impl


def test_search_corpus_impl_devuelve_fragmentos(retriever, settings):
    hits = search_corpus_impl(retriever, "protocolo de contexto MCP", settings.top_k)
    assert hits
    for hit in hits:
        assert set(hit) == {"doc_id", "chunk_id", "text", "score"}


def test_servidor_registra_la_herramienta(retriever, settings):
    server = build_mcp_server(retriever, settings)
    tools = asyncio.run(server.list_tools())
    names = [t.name for t in tools]
    assert "search_corpus" in names


def test_herramienta_tiene_esquema_de_entrada(retriever, settings):
    server = build_mcp_server(retriever, settings)
    tool = next(t for t in asyncio.run(server.list_tools()) if t.name == "search_corpus")
    # El esquema declara el argumento 'query' para que el cliente sepa qué enviar.
    assert "query" in tool.inputSchema.get("properties", {})
