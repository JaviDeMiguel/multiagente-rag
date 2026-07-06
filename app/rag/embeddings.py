"""Embeddings locales y deterministas (feature hashing).

Sin claves de API ni descargas de modelos: el proyecto funciona y se testea
offline. Se proyecta cada texto a un vector de dimensión fija mediante hashing
de palabras y n-gramas de caracteres, y se normaliza a norma L2 = 1 para que la
similitud de coseno sea un simple producto escalar. En producción se
sustituiría por embeddings semánticos (Voyage, OpenAI, sentence-transformers)
implementando la misma interfaz.
"""

import hashlib
import math
import re

_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


class LocalHashingEmbedding:
    """Embedding determinista por feature hashing."""

    def __init__(self, dim: int = 512) -> None:
        if dim <= 0:
            raise ValueError("dim debe ser mayor que 0")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self._dim
        for token in _TOKEN_RE.findall(text.lower()):
            if len(token) < 2:
                continue
            self._add(vector, token, 1.0)
            for ngram in _char_ngrams(token, 3):
                self._add(vector, f"#{ngram}", 0.5)
        return _normalize(vector)

    def _add(self, vector: list[float], feature: str, weight: float) -> None:
        digest = hashlib.md5(feature.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % self._dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[index] += sign * weight


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Producto escalar (= coseno si ambos están normalizados)."""
    return sum(x * y for x, y in zip(a, b, strict=True))


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        return vector
    return [v / norm for v in vector]


def _char_ngrams(token: str, n: int) -> list[str]:
    padded = f"^{token}$"
    if len(padded) < n:
        return [padded]
    return [padded[i : i + n] for i in range(len(padded) - n + 1)]
