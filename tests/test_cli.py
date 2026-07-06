"""Tests de la CLI (con el proveedor fake por defecto)."""

from app.cli import _cmd_ask, _cmd_eval
from app.mcp_server import create_default_server


def test_cli_ask_imprime_respuesta_y_traza(capsys):
    _cmd_ask("¿Qué es LangGraph y para qué sirve?")
    out = capsys.readouterr().out
    assert "Respuesta" in out
    assert "Traza del grafo" in out


def test_cli_eval_imprime_metricas(capsys):
    _cmd_eval("data/eval_dataset.json")
    out = capsys.readouterr().out
    assert "faithfulness" in out
    assert "context_recall" in out


def test_create_default_server_desde_disco():
    server = create_default_server()
    assert server is not None
