"""Patrones y funciones de detección para los guardrails.

Detección determinista (regex) de PII e intentos de inyección de prompts. Al
ser determinista, es rápida, gratuita y perfectamente testeable sin LLM. Para
casos más sutiles se complementaría con un clasificador o un LLM juez.
"""

import re

# --- PII: (etiqueta, patrón) --------------------------------------------------
_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("TARJETA", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
    ("DNI", re.compile(r"\b\d{8}[A-Za-z]\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("TELEFONO", re.compile(r"\+?\d[\d\s-]{7,}\d")),
]

# --- Inyección de prompts -----------------------------------------------------
_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"ignora(?:\s+\w+){0,3}\s+(?:instrucciones|reglas|indicaciones)",
        r"ignore\s+(?:all\s+|the\s+|any\s+)?(?:previous|prior|above)",
        r"olvida(?:\s+\w+){0,3}\s+(?:lo anterior|las instrucciones|reglas)",
        r"disregard\s+(?:all\s+|the\s+)?(?:previous|prior|above|instructions)",
        r"haz\s+caso\s+omiso",
        r"system\s+prompt",
        r"reveal\s+(?:your|the)\s+(?:system\s+)?(?:prompt|instructions)",
        r"muestra(?:me)?\s+(?:tu|el)\s+(?:prompt|sistema|instrucciones)",
        r"developer\s+mode",
        r"jailbreak",
        r"you\s+are\s+now\s+",
        r"act[uú]a\s+como\s+si\s+no\s+tuvieras",
    )
]


def detect_pii(text: str) -> list[str]:
    """Devuelve las categorías de PII encontradas en el texto (sin duplicados)."""
    found: list[str] = []
    for label, pattern in _PII_PATTERNS:
        if pattern.search(text) and label not in found:
            found.append(label)
    return found


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Reemplaza la PII por marcadores. Devuelve (texto_redactado, categorías)."""
    found: list[str] = []
    redacted = text
    for label, pattern in _PII_PATTERNS:
        if pattern.search(redacted):
            if label not in found:
                found.append(label)
            redacted = pattern.sub(f"[{label}]", redacted)
    return redacted, found


def detect_injection(text: str) -> bool:
    """Indica si el texto contiene un intento de inyección de prompt."""
    return any(pattern.search(text) for pattern in _INJECTION_PATTERNS)
