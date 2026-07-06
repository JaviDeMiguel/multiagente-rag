"""Construcción del grafo multiagente y fachada de alto nivel (`AgentApp`).

Flujo del grafo:

    START → input_guard ─(rechazo)→ END
                   │(ok)
                   ▼
                planner → retriever → synthesizer → critic
                             ▲                         │
                             └────(no fundamentada)────┘   (bucle de reintento)
                                                       │(ok / agotado)
                                                       ▼
                                                 output_guard → END
"""

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from app.agents.nodes import AgentNodes
from app.agents.state import AgentState
from app.config import Settings
from app.llm.provider import build_chat_model
from app.models import AnswerResult
from app.rag.corpus import Retriever, build_retriever


def build_graph(nodes: AgentNodes):
    """Ensambla y compila el grafo de estado a partir de los nodos."""
    graph = StateGraph(AgentState)

    graph.add_node("input_guard", nodes.input_guard)
    graph.add_node("planner", nodes.planner)
    graph.add_node("retriever", nodes.retriever)
    graph.add_node("synthesizer", nodes.synthesizer)
    graph.add_node("critic", nodes.critic)
    graph.add_node("output_guard", nodes.output_guard)

    graph.add_edge(START, "input_guard")
    graph.add_conditional_edges(
        "input_guard",
        nodes.route_after_input,
        {"planner": "planner", "refuse": END},
    )
    graph.add_edge("planner", "retriever")
    graph.add_edge("retriever", "synthesizer")
    graph.add_edge("synthesizer", "critic")
    graph.add_conditional_edges(
        "critic",
        nodes.route_after_critic,
        {"retry": "retriever", "accept": "output_guard"},
    )
    graph.add_edge("output_guard", END)

    return graph.compile()


class AgentApp:
    """Fachada: construye el grafo y responde preguntas devolviendo `AnswerResult`."""

    def __init__(
        self,
        settings: Settings,
        model: BaseChatModel | None = None,
        retriever: Retriever | None = None,
    ) -> None:
        self._settings = settings
        model = model or build_chat_model(settings)
        retriever = retriever if retriever is not None else build_retriever(settings)
        self._nodes = AgentNodes(model, retriever, settings)
        self._graph = build_graph(self._nodes)

    def answer(self, question: str) -> AnswerResult:
        """Ejecuta el grafo completo para una pregunta."""
        final = self._graph.invoke(
            {"question": question, "trace": [], "attempts": 0}
        )
        return AnswerResult(
            question=question,
            answer=final.get("final_answer", ""),
            blocked=final.get("blocked", False),
            block_reason=final.get("block_reason", ""),
            sources=final.get("context", []),
            attempts=max(1, final.get("attempts", 1)),
            trace=final.get("trace", []),
        )
