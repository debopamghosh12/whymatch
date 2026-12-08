"""Embedders, offline. LocalEmbedder is exercised with a stub model."""

import numpy as np
import pytest
from pydantic import ValidationError

from app.config import Settings
from app.embeddings import Embedder, FakeEmbedder, LocalEmbedder, get_embedder
from app.embeddings.local import BGE_QUERY_PREFIX

# --- FakeEmbedder -------------------------------------------------------------


def _cos(a, b):
    return float(np.dot(a, b))


def test_fake_shape_dtype_and_unit_norm():
    emb = FakeEmbedder()
    vecs = emb.embed_documents(["Python backend engineer", "React frontend developer"])
    assert isinstance(emb, Embedder)
    assert vecs.shape == (2, 384) and vecs.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, rtol=1e-6)
    assert emb.embed_query("python").shape == (384,)


def test_fake_is_deterministic_across_instances():
    a = FakeEmbedder().embed_documents(["Senior Python Engineer, Bengaluru"])
    b = FakeEmbedder().embed_documents(["Senior Python Engineer, Bengaluru"])
    np.testing.assert_array_equal(a, b)


def test_fake_similarity_tracks_shared_words():
    emb = FakeEmbedder()
    q = emb.embed_query("python backend engineer")
    py, chef = emb.embed_documents(["Backend Engineer, Python and Postgres", "Pastry chef, bakery"])
    assert _cos(q, py) > _cos(q, chef)


def test_fake_empty_text_is_a_unit_vector():
    vec = FakeEmbedder().embed_documents([""])[0]
    assert np.linalg.norm(vec) == pytest.approx(1.0)


def test_fake_empty_batch():
    assert FakeEmbedder().embed_documents([]).shape == (0, 384)


# --- LocalEmbedder (stub model, no torch/network) -----------------------------


class StubModel:
    def __init__(self, dim=384):
        self.dim = dim
        self.encoded: list[tuple[list[str], dict]] = []

    def get_sentence_embedding_dimension(self):
        return self.dim

    def encode(self, texts, **kwargs):
        self.encoded.append((list(texts), kwargs))
        return np.ones((len(texts), self.dim), dtype=np.float64) / np.sqrt(self.dim)


def _local(model_name="BAAI/bge-small-en-v1.5", **kw):
    loads = []
    stub = StubModel(kw.pop("stub_dim", 384))

    def loader(name, device):
        loads.append((name, device))
        return stub

    return LocalEmbedder(model_name, loader=loader, **kw), stub, loads


def test_local_is_lazy():
    emb, _, loads = _local()
    assert emb.dim == 384 and emb.model_name == "BAAI/bge-small-en-v1.5"
    assert loads == []  # constructing / asking dim does not load the model
    emb.embed_documents(["x"])
    emb.embed_query("y")
    assert loads == [("BAAI/bge-small-en-v1.5", "cpu")]  # loaded once


def test_local_does_not_import_sentence_transformers_eagerly():
    import inspect

    import app.embeddings.local as local_mod

    LocalEmbedder()  # default loader, never called
    top_level = inspect.getsource(local_mod).split("def _default_loader")[0]
    assert "sentence_transformers" not in top_level  # imported only inside the loader


def test_local_prefixes_queries_only_and_normalises():
    emb, stub, _ = _local()
    emb.embed_documents(["Backend Engineer\nAcme"])
    emb.embed_query("python backend intern india")

    (doc_texts, doc_kw), (q_texts, q_kw) = stub.encoded
    assert doc_texts == ["Backend Engineer\nAcme"]
    assert q_texts == [BGE_QUERY_PREFIX + "python backend intern india"]
    assert doc_kw["normalize_embeddings"] is True and q_kw["normalize_embeddings"] is True


def test_local_returns_float32():
    emb, _, _ = _local()
    assert emb.embed_documents(["a", "b"]).dtype == np.float32
    assert emb.embed_query("a").dtype == np.float32


def test_non_bge_model_gets_no_prefix_and_dim_from_model():
    emb, stub, loads = _local("sentence-transformers/all-MiniLM-L6-v2", stub_dim=384)
    emb.embed_query("hello")
    assert stub.encoded[0][0] == ["hello"]
    emb2, _, loads2 = _local("some/unknown-model", stub_dim=512)
    assert emb2.dim == 512 and len(loads2) == 1


def test_local_empty_batch_does_not_load():
    emb, _, loads = _local()
    assert emb.embed_documents([]).shape == (0, 384)
    assert loads == []


# --- selection by config ------------------------------------------------------


def _settings(monkeypatch, backend):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@h/d")
    if backend is not None:
        monkeypatch.setenv("EMBED_BACKEND", backend)
    else:
        monkeypatch.delenv("EMBED_BACKEND", raising=False)
    return Settings(_env_file=None)


def test_get_embedder_by_backend(monkeypatch):
    assert isinstance(get_embedder(_settings(monkeypatch, "fake")), FakeEmbedder)
    local = get_embedder(_settings(monkeypatch, "local"))
    assert isinstance(local, LocalEmbedder) and local.model_name == "BAAI/bge-small-en-v1.5"
    assert isinstance(get_embedder(_settings(monkeypatch, None)), LocalEmbedder)  # default


def test_unknown_backend_rejected(monkeypatch):
    with pytest.raises(ValidationError):
        _settings(monkeypatch, "openai")
