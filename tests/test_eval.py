"""Tests del harness de evaluación y sus métricas."""

import pytest

from app.agents.graph import AgentApp
from app.eval.evaluate import Evaluator
from app.eval.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from app.models import EvalSample, RetrievedChunk
from app.rag.embeddings import LocalHashingEmbedding


@pytest.mark.parametrize(
    "recuperados, relevantes, esperado",
    [
        (["a", "b"], ["a"], 0.5),          # 1 de 2 recuperados es relevante
        (["a", "a"], ["a"], 1.0),          # set: {a} todo relevante
        ([], ["a"], 0.0),                  # nada recuperado
    ],
)
def test_context_precision(recuperados, relevantes, esperado):
    assert context_precision(recuperados, relevantes) == pytest.approx(esperado)


@pytest.mark.parametrize(
    "recuperados, relevantes, esperado",
    [
        (["a", "b"], ["a", "c"], 0.5),     # recupero 1 de 2 relevantes
        (["a"], ["a"], 1.0),
        (["x"], [], 1.0),                  # sin relevantes -> convención 1.0
    ],
)
def test_context_recall(recuperados, relevantes, esperado):
    assert context_recall(recuperados, relevantes) == pytest.approx(esperado)


def test_answer_relevancy_en_rango():
    emb = LocalHashingEmbedding(256)
    score = answer_relevancy("¿qué es MCP?", "MCP es un protocolo de contexto", emb)
    assert 0.0 <= score <= 1.0


def test_answer_relevancy_respuesta_vacia_es_cero():
    assert answer_relevancy("pregunta", "", LocalHashingEmbedding(64)) == 0.0


def test_faithfulness_con_modelo_fake(fake_model):
    chunks = [RetrievedChunk(doc_id="d", chunk_id="d#0", text="hola", score=1.0)]
    assert faithfulness("una afirmación", chunks, fake_model) == pytest.approx(1.0)


def test_evaluator_produce_informe(settings, fake_model, retriever):
    app = AgentApp(settings, model=fake_model, retriever=retriever)
    evaluator = Evaluator(app, fake_model, LocalHashingEmbedding(settings.embedding_dim))
    dataset = [
        EvalSample(question="¿Qué es RAG?", ground_truth="...", relevant_doc_ids=["rag"]),
        EvalSample(question="¿Qué es MCP?", ground_truth="...", relevant_doc_ids=["mcp"]),
    ]
    report = evaluator.evaluate(dataset)
    assert report.n_samples == 2
    assert len(report.per_sample) == 2
    assert 0.0 <= report.context_recall <= 1.0
    assert report.faithfulness == pytest.approx(1.0)
