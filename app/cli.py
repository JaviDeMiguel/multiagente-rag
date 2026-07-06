"""Interfaz de línea de comandos: preguntar al agente o evaluar el sistema.

Ejemplos:
    python -m app.cli ask "¿Qué es LangGraph?"
    python -m app.cli eval
"""

import argparse
import json

from app.agents.graph import AgentApp
from app.config import get_settings
from app.eval.evaluate import Evaluator, load_dataset
from app.llm.provider import build_chat_model
from app.rag.corpus import build_retriever
from app.rag.embeddings import LocalHashingEmbedding


def _cmd_ask(question: str) -> None:
    settings = get_settings()
    result = AgentApp(settings).answer(question)

    print(f"\nProveedor: {settings.llm_provider}\n")
    if result.blocked:
        print(f"⛔ {result.answer}")
    else:
        print(f"Respuesta:\n{result.answer}\n")
        print("Fuentes:")
        for src in result.sources:
            print(f"  - [{src.chunk_id}] (score={src.score:.3f})")
    print("\nTraza del grafo:")
    for step in result.trace:
        print(f"  → {step}")


def _cmd_eval(dataset_path: str) -> None:
    settings = get_settings()
    model = build_chat_model(settings)
    retriever = build_retriever(settings)
    app = AgentApp(settings, model=model, retriever=retriever)
    evaluator = Evaluator(app, model, LocalHashingEmbedding(settings.embedding_dim))

    report = evaluator.evaluate(load_dataset(dataset_path))
    print(json.dumps(report.model_dump(), indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Asistente multiagente RAG.")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="Hacer una pregunta al agente.")
    ask.add_argument("question", help="Pregunta en lenguaje natural.")

    ev = sub.add_parser("eval", help="Evaluar el sistema sobre un dataset.")
    ev.add_argument("--dataset", default="data/eval_dataset.json")

    args = parser.parse_args()
    if args.command == "ask":
        _cmd_ask(args.question)
    elif args.command == "eval":
        _cmd_eval(args.dataset)


if __name__ == "__main__":
    main()
