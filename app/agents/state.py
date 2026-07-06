"""Estado compartido del grafo de agentes (LangGraph)."""

import operator
from typing import Annotated, TypedDict

from app.models import RetrievedChunk


class AgentState(TypedDict, total=False):
    """Estado que fluye por el grafo.

    `trace` usa un reductor (`operator.add`) para que cada nodo pueda **añadir**
    líneas de traza devolviendo solo su fragmento; el resto de claves se
    reemplazan con el último valor devuelto.
    """

    question: str
    input_allowed: bool
    subquestions: list[str]
    context: list[RetrievedChunk]
    draft_answer: str
    grounded: bool
    critic_reason: str
    attempts: int
    final_answer: str
    blocked: bool
    block_reason: str
    trace: Annotated[list[str], operator.add]
