"""Deterministic, offline embedder for tests (and EMBED_BACKEND=fake).

Signed feature hashing of word tokens: texts sharing words get similar vectors,
so ranking tests are meaningful, with no model download.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class FakeEmbedder:
    def __init__(self, dim: int = 384, model_name: str = "fake-hash") -> None:
        self._dim = dim
        self._model_name = f"{model_name}-{dim}"
        self.calls: list[int] = []  # batch sizes seen, for tests

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dim(self) -> int:
        return self._dim

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        for token in _TOKEN_RE.findall(text.lower()):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            n = int.from_bytes(digest, "little")
            vec[n % self._dim] += 1.0 if (n >> 32) & 1 else -1.0
        norm = float(np.linalg.norm(vec))
        if norm == 0.0:  # empty text: a fixed unit vector, never a zero vector
            vec[0] = 1.0
            return vec
        return vec / norm

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.calls.append(len(texts))
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.stack([self._vector(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)
