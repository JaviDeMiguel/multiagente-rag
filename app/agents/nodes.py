"""Nodos del grafo de agentes.

Cada método de `AgentNodes` es un nodo de LangGraph: recibe el estado y devuelve
una actualización parcial. Las dependencias (modelo, retriever, config) se
inyectan en el constructor, lo que hace los nodos fáciles de testear.
"""

import json
import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.prompts import CRITIC_SYSTEM, PLANNER_SYSTEM, SYNTHESIZER_SYSTEM
from app.agents.state import AgentState
from app.config import Settings
from app.guardrails.input_guardrails import check_input
from app.guardrails.output_guardrails import guard_output
from app.models import RetrievedChunk
from app.rag.corpus import Retriever

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


class AgentNodes:
    """Colección de nodos del grafo, con sus dependencias inyectadas."""

    def __init__(
        self, model: BaseChatModel, retriever: Retriever, settings: Settings
    ) -> None:
        self._model = model
        self._retriever = retriever
        self._settings = settings

    # --- Utilidades ---------------------------------------------------------

    def _complete(self, system: str, human: str) -> str:
        """Invoca al modelo con un mensaje de sistema y uno humano."""
        messages = [SystemMessage(content=system), HumanMessage(content=human)]
        return _message_text(self._model.invoke(messages))

    # --- Nodos --------------------------------------------------------------

    def input_guard(self, state: AgentState) -> dict:
        """Guardrail de entrada: valida la pregunta antes de gastar LLM."""
        verdict = check_input(state["question"], self._settings)
        if not verdict.allowed:
            return {
                "input_allowed": False,
                "blocked": True,
                "block_reason": verdict.reason,
                "final_answer": f"Solicitud rechazada: {verdict.reason}",
                "trace": [f"input_guard: BLOQUEADO {verdict.categories}"],
            }
        return {
            "input_allowed": True,
            "trace": [f"input_guard: OK categorias={verdict.categories}"],
        }

    def planner(self, state: AgentState) -> dict:
        """Descompone la pregunta en subpreguntas de búsqueda."""
        raw = self._complete(PLANNER_SYSTEM, f"Pregunta: {state['question']}")
        data = _parse_json(raw)
        subs = [
            s
            for s in (data.get("subquestions") or [])
            if isinstance(s, str) and s.strip()
        ][:3] or [state["question"]]
        return {"subquestions": subs, "trace": [f"planner: {len(subs)} subpregunta(s)"]}

    def retriever(self, state: AgentState) -> dict:
        """Recupera y fusiona el contexto de todas las subpreguntas."""
        best: dict[str, RetrievedChunk] = {}
        for sub in state.get("subquestions") or [state["question"]]:
            for chunk in self._retriever.search(sub):
                current = best.get(chunk.chunk_id)
                if current is None or chunk.score > current.score:
                    best[chunk.chunk_id] = chunk
        context = sorted(best.values(), key=lambda c: c.score, reverse=True)
        context = context[: self._settings.top_k]
        attempts = state.get("attempts", 0) + 1
        return {
            "context": context,
            "attempts": attempts,
            "trace": [f"retriever: {len(context)} fragmento(s) (intento {attempts})"],
        }

    def synthesizer(self, state: AgentState) -> dict:
        """Redacta la respuesta a partir del contexto recuperado."""
        human = (
            f"Pregunta: {state['question']}\n\n"
            f"Contexto:\n{_format_context(state.get('context', []))}"
        )
        draft = self._complete(SYNTHESIZER_SYSTEM, human).strip()
        return {"draft_answer": draft, "trace": ["synthesizer: borrador generado"]}

    def critic(self, state: AgentState) -> dict:
        """Verifica que la respuesta esté fundamentada en el contexto."""
        human = (
            f"Pregunta: {state['question']}\n\n"
            f"Contexto:\n{_format_context(state.get('context', []))}\n\n"
            f"Respuesta:\n{state.get('draft_answer', '')}"
        )
        data = _parse_json(self._complete(CRITIC_SYSTEM, human))
        grounded = bool(data.get("grounded", False))
        return {
            "grounded": grounded,
            "critic_reason": str(data.get("reason", "")),
            "trace": [f"critic: grounded={grounded}"],
        }

    def output_guard(self, state: AgentState) -> dict:
        """Guardrail de salida: redacta PII y bloquea lo no fundamentado."""
        final, verdict = guard_output(
            state.get("draft_answer", ""), state.get("grounded", False)
        )
        return {
            "final_answer": final,
            "blocked": not verdict.allowed,
            "block_reason": verdict.reason,
            "trace": [f"output_guard: allowed={verdict.allowed} {verdict.categories}"],
        }

    # --- Enrutadores condicionales ------------------------------------------

    def route_after_input(self, state: AgentState) -> str:
        return "planner" if state.get("input_allowed") else "refuse"

    def route_after_critic(self, state: AgentState) -> str:
        if state.get("grounded"):
            return "accept"
        if state.get("attempts", 0) <= self._settings.max_retries:
            return "retry"
        return "accept"  # agotados los reintentos: el guardrail bloqueará


def _parse_json(content: str) -> dict:
    """Extrae y parsea el primer objeto JSON del texto (tolerante a ruido)."""
    match = _JSON_RE.search(content)
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _format_context(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "(sin contexto)"
    return "\n\n".join(f"[{c.chunk_id}] {c.text}" for c in chunks)


def _message_text(response: object) -> str:
    """Extrae el texto de un `AIMessage` (content puede ser str o lista de bloques)."""
    content = getattr(response, "content", "")
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)
