"""Fixtures compartidas: corpus en memoria, modelo fake y app del agente.

Todo corre con el proveedor `fake`, así que ningún test llama a una API real.
"""

import json

import pytest

from app.agents.graph import AgentApp
from app.config import Settings
from app.llm.fake import ScriptedFakeChatModel
from app.rag.corpus import build_retriever_from_documents

# Corpus de prueba con temas bien separados.
DOCS = {
    "langgraph": (
        "LangGraph modela aplicaciones con LLMs como grafos de estado. Las "
        "aristas condicionales enrutan el flujo segun el estado y permiten "
        "ciclos y bucles de auto-correccion entre nodos agente."
    ),
    "rag": (
        "RAG combina un modelo de lenguaje con recuperacion de informacion. El "
        "flujo tiene indexado, recuperacion y generacion, y reduce la "
        "alucinacion al fundamentar la respuesta en fragmentos del corpus."
    ),
    "mcp": (
        "El Model Context Protocol expone herramientas, recursos y prompts "
        "mediante un protocolo uniforme para que cualquier cliente compatible "
        "los reutilice sin acoplarse a la implementacion."
    ),
}


def critic_json(grounded: bool) -> str:
    """Respuesta JSON del crítico, para inyectar en el modelo fake."""
    return json.dumps({"grounded": grounded, "reason": "test"})


@pytest.fixture
def settings() -> Settings:
    return Settings(
        llm_provider="fake",
        chunk_size=50,
        chunk_overlap=10,
        top_k=3,
        max_retries=2,
    )


@pytest.fixture
def retriever(settings):
    return build_retriever_from_documents(DOCS, settings)


@pytest.fixture
def fake_model() -> ScriptedFakeChatModel:
    return ScriptedFakeChatModel()


@pytest.fixture
def agent_app(settings, fake_model, retriever) -> AgentApp:
    return AgentApp(settings, model=fake_model, retriever=retriever)
