"""sentence-transformers embedder (default: BAAI/bge-small-en-v1.5, 384 dims).

The model is loaded on first use, so importing this module or constructing the
embedder never touches torch or the network.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
# bge v1.5 retrieval: queries get this instruction, passages get nothing.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
KNOWN_DIMS = {
    "BAAI/bge-small-en-v1.5": 384,
    "BAAI/bge-base-en-v1.5": 768,
    "BAAI/bge-large-en-v1.5": 1024,
}


def _default_loader(model_name: str, device: str) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device=device)


def default_query_prefix(model_name: str) -> str:
    return BGE_QUERY_PREFIX if "bge-" in model_name.lower() and "-en" in model_name.lower() else ""


class LocalEmbedder:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        device: str = "cpu",
        encode_batch_size: int = 32,
        query_prefix: str | None = None,
        loader: Callable[[str, str], Any] = _default_loader,
    ) -> None:
        self._model_name = model_name
        self.device = device
        self.encode_batch_size = encode_batch_size
        self.query_prefix = default_query_prefix(model_name) if query_prefix is None else query_prefix
        self._loader = loader
        self._model: Any = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def model(self) -> Any:
        if self._model is None:
            self._model = self._loader(self._model_name, self.device)
        return self._model

    @property
    def dim(self) -> int:
        if self._model_name in KNOWN_DIMS and self._model is None:
            return KNOWN_DIMS[self._model_name]
        model = self.model
        # sentence-transformers >= 5.x renamed the method; keep both working.
        get_dim = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
        return int(get_dim())

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            batch_size=self.encode_batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._encode(list(texts))

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([self.query_prefix + text])[0]
