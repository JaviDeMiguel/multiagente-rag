"""Métricas de evaluación específicas de RAG/GenAI (estilo RAGAS).

A diferencia de las métricas de ML clásico (accuracy, F1, RMSE...), estas miden
la calidad de un sistema RAG desde dos ángulos:

- **Recuperación** (determinista, con etiquetas de oro):
  `context_precision` y `context_recall`.
- **Generación**:
  `answer_relevancy` (semántica, por embeddings) y `faithfulness`
  (LLM-como-juez: ¿cada afirmación se apoya en el contexto?).
"""

import json
import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.models import RetrievedChunk
from app.rag.embeddings import LocalHashingEmbedding, cosine_similarity

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)

FAITHFULNESS_SYSTEM = (
    "[FAITHFULNESS] Eres un evaluador. Cuenta cuántas afirmaciones de la "
    "RESPUESTA están respaldadas por el CONTEXTO. Responde SOLO con JSON "
    'válido {"supported": <int>, "total": <int>}.'
)


def context_precision(retrieved_doc_ids: list[str], relevant_doc_ids: list[str]) -> float:
    """Proporción de documentos recuperados que son relevantes."""
    if not retrieved_doc_ids:
        return 0.0
    retrieved = set(retrieved_doc_ids)
    relevant = set(relevant_doc_ids)
    return len(retrieved & relevant) / len(retrieved)


def context_recall(retrieved_doc_ids: list[str], relevant_doc_ids: list[str]) -> float:
    """Proporción de documentos relevantes que se recuperaron."""
    relevant = set(relevant_doc_ids)
    if not relevant:
        return 1.0  # nada que recuperar -> recall perfecto por convención
    retrieved = set(retrieved_doc_ids)
    return len(retrieved & relevant) / len(relevant)


def answer_relevancy(
    question: str, answer: str, embedder: LocalHashingEmbedding
) -> float:
    """Similitud semántica (coseno) entre la pregunta y la respuesta.

    Aproxima si la respuesta va al grano de lo que se preguntó. Se acota a
    [0, 1] (los valores negativos de coseno se llevan a 0).
    """
    if not answer.strip():
        return 0.0
    score = cosine_similarity(embedder.embed(question), embedder.embed(answer))
    return max(0.0, min(1.0, score))


def faithfulness(
    answer: str, context: list[RetrievedChunk], model: BaseChatModel
) -> float:
    """Fracción de afirmaciones de la respuesta respaldadas por el contexto.

    Usa el modelo como juez (LLM-as-judge). Con el proveedor fake es
    determinista, de modo que la evaluación corre en tests sin coste.
    """
    if not answer.strip():
        return 0.0
    context_text = "\n\n".join(c.text for c in context) or "(sin contexto)"
    human = f"CONTEXTO:\n{context_text}\n\nRESPUESTA:\n{answer}"
    raw = model.invoke(
        [SystemMessage(content=FAITHFULNESS_SYSTEM), HumanMessage(content=human)]
    )
    data = _parse_json(str(getattr(raw, "content", "")))
    total = int(data.get("total", 0) or 0)
    supported = int(data.get("supported", 0) or 0)
    if total <= 0:
        return 0.0
    return max(0.0, min(1.0, supported / total))


def _parse_json(content: str) -> dict:
    match = _JSON_RE.search(content)
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}
