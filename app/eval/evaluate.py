"""Orquestación de la evaluación del sistema RAG sobre un dataset etiquetado."""

import json
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel

from app.agents.graph import AgentApp
from app.eval.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from app.models import EvalReport, EvalSample, SampleScores
from app.rag.embeddings import LocalHashingEmbedding


def load_dataset(path: str) -> list[EvalSample]:
    """Carga el dataset de evaluación desde un JSON."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EvalSample(**item) for item in raw]


class Evaluator:
    """Evalúa el sistema completo ejecutando el agente por cada ejemplo."""

    def __init__(
        self,
        app: AgentApp,
        model: BaseChatModel,
        embedder: LocalHashingEmbedding,
    ) -> None:
        self._app = app
        self._model = model
        self._embedder = embedder

    def evaluate_sample(self, sample: EvalSample) -> SampleScores:
        result = self._app.answer(sample.question)
        retrieved_doc_ids = [chunk.doc_id for chunk in result.sources]
        return SampleScores(
            question=sample.question,
            faithfulness=faithfulness(result.answer, result.sources, self._model),
            answer_relevancy=answer_relevancy(
                sample.question, result.answer, self._embedder
            ),
            context_precision=context_precision(
                retrieved_doc_ids, sample.relevant_doc_ids
            ),
            context_recall=context_recall(
                retrieved_doc_ids, sample.relevant_doc_ids
            ),
        )

    def evaluate(self, dataset: list[EvalSample]) -> EvalReport:
        per_sample = [self.evaluate_sample(s) for s in dataset]
        n = len(per_sample) or 1
        return EvalReport(
            n_samples=len(per_sample),
            faithfulness=sum(s.faithfulness for s in per_sample) / n,
            answer_relevancy=sum(s.answer_relevancy for s in per_sample) / n,
            context_precision=sum(s.context_precision for s in per_sample) / n,
            context_recall=sum(s.context_recall for s in per_sample) / n,
            per_sample=per_sample,
        )
