"""Modelos de datos (Pydantic) compartidos por toda la aplicación."""

from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    """Fragmento recuperado del corpus con su relevancia."""

    doc_id: str
    chunk_id: str
    text: str
    score: float


class GuardrailResult(BaseModel):
    """Veredicto de un guardrail (entrada o salida)."""

    allowed: bool
    reason: str = ""
    categories: list[str] = Field(default_factory=list)


class CriticVerdict(BaseModel):
    """Resultado del agente crítico sobre la respuesta redactada."""

    grounded: bool
    reason: str = ""


class AnswerResult(BaseModel):
    """Respuesta final del sistema junto con sus fuentes y trazas."""

    question: str
    answer: str
    blocked: bool = False
    block_reason: str = ""
    sources: list[RetrievedChunk] = Field(default_factory=list)
    attempts: int = 1
    trace: list[str] = Field(default_factory=list)


class EvalSample(BaseModel):
    """Ejemplo etiquetado del dataset de evaluación."""

    question: str
    ground_truth: str
    relevant_doc_ids: list[str] = Field(default_factory=list)


class SampleScores(BaseModel):
    """Métricas de un único ejemplo evaluado."""

    question: str
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float


class EvalReport(BaseModel):
    """Informe agregado de la evaluación sobre el dataset."""

    n_samples: int
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    per_sample: list[SampleScores] = Field(default_factory=list)
