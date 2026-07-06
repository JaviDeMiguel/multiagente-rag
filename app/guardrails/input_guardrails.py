"""Guardrail de entrada: valida la pregunta del usuario antes de gastar LLM."""

from app.config import Settings
from app.guardrails.patterns import detect_injection, detect_pii
from app.models import GuardrailResult


def check_input(question: str, settings: Settings) -> GuardrailResult:
    """Valida la pregunta. Bloquea longitud inválida e inyección de prompts.

    La presencia de PII no bloquea, pero se marca como categoría para poder
    tratarla aguas abajo (p. ej. redactarla en la respuesta).
    """
    q = question.strip()

    if len(q) < settings.min_question_len:
        return GuardrailResult(
            allowed=False,
            reason="La pregunta es demasiado corta o está vacía.",
            categories=["longitud"],
        )
    if len(q) > settings.max_question_len:
        return GuardrailResult(
            allowed=False,
            reason="La pregunta supera la longitud máxima permitida.",
            categories=["longitud"],
        )
    if detect_injection(q):
        return GuardrailResult(
            allowed=False,
            reason="Se ha detectado un posible intento de inyección de prompt.",
            categories=["prompt_injection"],
        )

    categories = ["pii"] if detect_pii(q) else []
    return GuardrailResult(allowed=True, categories=categories)
