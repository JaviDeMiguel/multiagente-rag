"""Servidor MCP que expone la búsqueda del corpus como herramienta.

El Model Context Protocol (MCP) permite que cualquier cliente compatible (otro
asistente, un IDE, etc.) reutilice la capacidad de recuperación de este proyecto
sin acoplarse a su implementación interna. Aquí se expone una única herramienta,
`search_corpus`, construida sobre el mismo `Retriever` que usa el grafo.

Ejecutar como servidor (transporte stdio):
    python -m app.mcp_server
"""

from mcp.server.fastmcp import FastMCP

from app.config import Settings, get_settings
from app.rag.corpus import Retriever, build_retriever


def search_corpus_impl(retriever: Retriever, query: str, top_k: int) -> list[dict]:
    """Lógica de la herramienta: devuelve fragmentos como diccionarios simples."""
    return [
        {
            "doc_id": hit.doc_id,
            "chunk_id": hit.chunk_id,
            "text": hit.text,
            "score": round(hit.score, 4),
        }
        for hit in retriever.search(query, top_k)
    ]


def build_mcp_server(retriever: Retriever, settings: Settings) -> FastMCP:
    """Crea un servidor MCP que expone `search_corpus` sobre el retriever dado."""
    server = FastMCP("corpus-rag")

    @server.tool()
    def search_corpus(query: str, top_k: int = 0) -> list[dict]:
        """Busca en el corpus los fragmentos más relevantes a la consulta.

        Args:
            query: Texto de la consulta en lenguaje natural.
            top_k: Número de fragmentos a devolver (0 = valor por defecto).
        """
        return search_corpus_impl(retriever, query, top_k or settings.top_k)

    return server


def create_default_server() -> FastMCP:
    """Servidor por defecto, con el corpus cargado desde disco."""
    settings = get_settings()
    return build_mcp_server(build_retriever(settings), settings)


if __name__ == "__main__":
    create_default_server().run()
