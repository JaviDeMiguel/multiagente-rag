# Asistente Multiagente RAG — con guardrails y evaluación

[![CI](https://github.com/JaviDeMiguel/multiagente-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/JaviDeMiguel/multiagente-rag/actions/workflows/ci.yml)

Sistema **multiagente** construido con **LangGraph** que responde preguntas
sobre un corpus (RAG) mediante un grafo de agentes con **auto-verificación**,
**guardrails** de entrada/salida, un **servidor MCP** que expone la búsqueda
como herramienta, y un **harness de evaluación** con métricas específicas de
GenAI/RAG.

Funciona **100% offline y sin claves** gracias a un proveedor de LLM `fake`
determinista: el proyecto arranca, se demuestra y se testea sin coste. Cambiando
una variable de entorno usa **Anthropic (Claude)** u **OpenAI** reales.

## 🎯 Qué demuestra

| Competencia | Cómo se materializa |
|---|---|
| **Sistemas multiagente** | Grafo de estado en LangGraph: supervisor/planner, retriever, sintetizador y crítico coordinados |
| **Patrón agéntico de auto-corrección** | Bucle crítico → retriever: si la respuesta no está fundamentada, se reintenta |
| **Guardrails** | Entrada (inyección de prompts, PII, longitud) y salida (redacción de PII, bloqueo de lo no fundamentado) |
| **RAG real** | Indexado + recuperación por embeddings + generación acotada al contexto |
| **MCP** | Servidor Model Context Protocol que expone `search_corpus` como herramienta reutilizable |
| **Evaluación GenAI ≠ ML clásico** | faithfulness, answer relevancy, context precision/recall (no accuracy/F1) |
| **Abstracción de proveedores** | Anthropic / OpenAI / fake tras una única interfaz (`BaseChatModel`) |
| **Ingeniería** | Capas, type hints, Pydantic, 48 tests con mocks (91% cobertura), ruff, Docker, CI |

## 🏗️ Arquitectura

```mermaid
flowchart TD
    START([pregunta]) --> IG[Guardrail entrada]
    IG -- inyección / PII / longitud --> REF([rechazo controlado])
    IG -- ok --> PL[Planner: subpreguntas]
    PL --> RE[Retriever: RAG sobre el corpus]
    RE --> SY[Synthesizer: redacta con citas]
    SY --> CR[Critic: ¿fundamentada?]
    CR -- no, reintentar --> RE
    CR -- sí / agotado --> OG[Guardrail salida: redacta PII / bloquea]
    OG --> END([respuesta + fuentes + traza])
```

Cada nodo es una función que recibe el estado compartido y devuelve una
actualización parcial. Las aristas condicionales enrutan (rechazo temprano,
bucle de reintento) según el estado.

## 📁 Estructura

```
app/
├── config.py                 # Settings (proveedor, modelo, umbrales)
├── models.py                 # Modelos Pydantic (estado, resultados, métricas)
├── llm/
│   ├── provider.py           # Fábrica: Anthropic / OpenAI / fake
│   └── fake.py               # Chat model determinista para tests/offline
├── rag/
│   ├── embeddings.py         # Embeddings locales (feature hashing)
│   ├── vector_store.py       # Vector store en memoria (coseno)
│   └── corpus.py             # Carga, fragmentación e indexado; Retriever
├── guardrails/
│   ├── patterns.py           # Detección/redacción de PII e inyección
│   ├── input_guardrails.py   # Guardrail de entrada
│   └── output_guardrails.py  # Guardrail de salida
├── agents/
│   ├── state.py              # Estado del grafo (TypedDict + reductores)
│   ├── prompts.py            # Prompts de sistema por nodo
│   ├── nodes.py              # Nodos (planner, retriever, synthesizer, critic...)
│   └── graph.py              # Ensamblaje del grafo LangGraph + AgentApp
├── eval/
│   ├── metrics.py            # faithfulness, answer relevancy, context prec/recall
│   └── evaluate.py           # Evaluador sobre el dataset
├── mcp_server.py             # Servidor MCP (herramienta search_corpus)
└── cli.py                    # CLI: ask / eval
data/
├── corpus/                   # Documentos de ejemplo
└── eval_dataset.json         # Dataset etiquetado de evaluación
```

## 🚀 Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt

# Preguntar (proveedor fake por defecto, sin claves)
python -m app.cli ask "¿Qué es LangGraph y para qué sirven sus ciclos?"

# Evaluar el sistema sobre el dataset
python -m app.cli eval
```

Salida de `ask`: la respuesta, sus fuentes (con score) y la **traza** de los
nodos por los que pasó el grafo.

### Usar un LLM real

```powershell
$env:LLM_PROVIDER = "anthropic"   # o "openai"
$env:ANTHROPIC_API_KEY = "sk-ant-..."
python -m app.cli ask "..."
```

### Servidor MCP

```powershell
python -m app.mcp_server          # expone search_corpus por stdio
```

Cualquier cliente MCP compatible puede entonces invocar la herramienta
`search_corpus(query, top_k)` para buscar en el corpus.

## 🧪 Tests

Los tests corren con el proveedor **fake**: no llaman a ninguna API ni gastan
cuota. Cubren guardrails, RAG, el grafo de extremo a extremo (incluido el bucle
de reintento y el bloqueo por respuesta no fundamentada), la evaluación y el MCP.

```powershell
pip install -r requirements-dev.txt
pytest
```

48 tests · cobertura 91% (umbral mínimo 85% exigido en CI).

## 🐳 Docker

```powershell
docker build -t multiagente-rag .
docker run --rm multiagente-rag eval
docker run --rm multiagente-rag ask "¿Qué son los guardrails de entrada?"
```

## 🧠 Decisiones técnicas

- **Proveedor `fake` determinista** — implementa la interfaz `BaseChatModel` de
  LangChain y enruta su respuesta según una etiqueta del prompt. Hace que el
  grafo completo sea reproducible y testeable sin API. Cambiar a Anthropic/OpenAI
  no toca el resto del código.
- **Guardrails deterministas** — la detección de PII e inyección es por regex:
  rápida, gratuita y perfectamente testeable. En producción se complementaría con
  un clasificador o un LLM juez.
- **Evaluación GenAI vs ML clásico** — no se usan accuracy ni F1; se separan las
  métricas de recuperación (precision/recall con etiquetas de oro) de las de
  generación (faithfulness por LLM-juez, answer relevancy por embeddings).
- **Embeddings locales** — feature hashing determinista, sin descargas ni claves;
  sustituible por embeddings semánticos implementando la misma interfaz.
