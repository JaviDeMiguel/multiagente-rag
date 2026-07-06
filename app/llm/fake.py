"""Modelo de chat *fake* determinista para desarrollo y tests.

Implementa la interfaz `BaseChatModel` de LangChain, así que es intercambiable
por `ChatAnthropic`/`ChatOpenAI` sin que el resto del código lo note. En lugar
de llamar a una API, decide su respuesta según una **etiqueta** al inicio del
mensaje de sistema (p. ej. `[PLANNER]`, `[SYNTHESIZER]`, `[CRITIC]`), de modo
que el grafo completo se ejecuta de forma reproducible y sin coste.

Los tests pueden inyectar respuestas concretas por etiqueta mediante `overrides`
(útil, por ejemplo, para forzar que el crítico rechace una respuesta y disparar
el bucle de reintento).
"""

import json
import re
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

_TAG_RE = re.compile(r"\[([A-Z_]+)\]")


class ScriptedFakeChatModel(BaseChatModel):
    """Chat model determinista, enrutado por la etiqueta del mensaje de sistema."""

    # Respuestas fijas que un test puede imponer por etiqueta: {"CRITIC": "..."}.
    overrides: dict[str, str] = {}
    # Cola de respuestas por etiqueta (se consumen en orden). Permite, p. ej.,
    # que el crítico falle la 1ª vez y acepte la 2ª: {"CRITIC": ["...false...", "...true..."]}.
    queues: dict[str, list[str]] = {}

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        text = self._route(messages)
        message = AIMessage(content=text)
        return ChatResult(generations=[ChatGeneration(message=message)])

    # --- Enrutado -----------------------------------------------------------

    def _route(self, messages: list[BaseMessage]) -> str:
        system = next(
            (m.content for m in messages if m.type == "system"), ""
        )
        human = next(
            (m.content for m in messages if m.type == "human"), ""
        )
        tag_match = _TAG_RE.search(str(system))
        tag = tag_match.group(1) if tag_match else "DEFAULT"

        if tag in self.queues and self.queues[tag]:
            return self.queues[tag].pop(0)
        if tag in self.overrides:
            return self.overrides[tag]
        return self._default_for(tag, str(human))

    def _default_for(self, tag: str, human: str) -> str:
        """Respuesta por defecto coherente para cada tipo de nodo."""
        if tag == "PLANNER":
            # Devuelve la propia pregunta como única subpregunta.
            pregunta = _extract_after(human, "Pregunta:") or human.strip()
            return json.dumps({"subquestions": [pregunta[:200]]}, ensure_ascii=False)

        if tag == "SYNTHESIZER":
            # Responde citando el contexto -> la respuesta queda "fundamentada".
            contexto = _extract_after(human, "Contexto:")
            fragmento = (contexto or human)[:240].replace("\n", " ").strip()
            return f"Según el contexto recuperado: {fragmento}"

        if tag == "CRITIC":
            return json.dumps(
                {"grounded": True, "reason": "La respuesta se apoya en el contexto."},
                ensure_ascii=False,
            )

        if tag == "FAITHFULNESS":
            # Juez de fidelidad: todas las afirmaciones soportadas.
            return json.dumps({"supported": 1, "total": 1}, ensure_ascii=False)

        return "OK"


def _extract_after(text: str, marker: str) -> str:
    """Devuelve el texto que sigue a `marker` (hasta el final)."""
    idx = text.find(marker)
    if idx == -1:
        return ""
    return text[idx + len(marker) :].strip()
