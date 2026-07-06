"""Guardrail de salida: redacta PII y bloquea respuestas no fundamentadas."""

from app.guardrails.patterns import redact_pii
from app.models import GuardrailResult

# Mensaje de rechazo cuando la respuesta no supera la verificación.
SAFE_REFUSAL = (
    "No puedo dar una respuesta fiable: la información recuperada del corpus no "
    "fundamenta suficientemente una respuesta a esta pregunta."
)


def guard_output(answer: str, grounded: bool) -> tuple[str, GuardrailResult]:
    """Aplica el guardrail de salida sobre la respuesta redactada.

    Args:
        answer: Respuesta generada por el sintetizador.
        grounded: Si el crítico consideró la respuesta fundamentada.

    Returns:
        (texto_final, veredicto). Si no está fundamentada, devuelve un rechazo
        controlado; en otro caso, la respuesta con la PII redactada.
    """
    if not grounded:
        return SAFE_REFUSAL, GuardrailResult(
            allowed=False,
            reason="La respuesta no está fundamentada en el contexto recuperado.",
            categories=["no_fundamentada"],
        )

    redacted, found = redact_pii(answer)
    categories = ["pii_redactada"] if found else []
    return redacted, GuardrailResult(allowed=True, categories=categories)
