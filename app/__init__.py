"""Asistente de investigación multiagente sobre un corpus (RAG agéntico).

Grafo LangGraph con guardrails de entrada/salida, bucle de auto-verificación y
un servidor MCP que expone la herramienta de búsqueda. Proveedor de LLM
configurable (Anthropic / OpenAI / fake para tests).
"""

__version__ = "0.1.0"
