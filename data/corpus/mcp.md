# Model Context Protocol (MCP)

El Model Context Protocol es un estándar abierto que define cómo las
aplicaciones de LLM se conectan con fuentes de datos y herramientas externas.
Un servidor MCP expone recursos, prompts y herramientas mediante un protocolo
uniforme, y un cliente MCP (por ejemplo, un asistente) los consume.

La ventaja es la interoperabilidad: en lugar de integrar cada herramienta con
una API propia, se expone una sola vez como servidor MCP y cualquier cliente
compatible puede usarla. Las herramientas se describen con un esquema de
entrada, de modo que el modelo sabe qué argumentos enviar.

En un sistema RAG, exponer la búsqueda del corpus como una herramienta MCP
permite que otros agentes o aplicaciones reutilicen esa capacidad de
recuperación sin acoplarse a la implementación interna.
