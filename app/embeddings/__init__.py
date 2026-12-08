from __future__ import annotations

from app.embeddings.base import Embedder
from app.embeddings.fake import FakeEmbedder
from app.embeddings.local import LocalEmbedder

__all__ = ["Embedder", "FakeEmbedder", "LocalEmbedder", "get_embedder"]


def get_embedder(settings=None) -> Embedder:
    """Embedder selected by EMBED_BACKEND (local | fake)."""
    if settings is None:
        from app.config import get_settings

        settings = get_settings()
    if settings.embed_backend == "fake":
        return FakeEmbedder()
    return LocalEmbedder(settings.embedding_model)
