"""Embedding indexer against a fresh DB, with FakeEmbedder (offline)."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from app.db import get_connection
from app.embeddings import FakeEmbedder
from app.embeddings.indexer import count_pending, embed_pending
from app.embeddings.job_text import embedding_tag, job_text
from app.ingest.pipeline import run_ingest
from app.migrate import migrate
from tests.fakes.fake_source import FakeJobSource, make_posting


def test_requires_autocommit():
    class NotAutocommit:
        autocommit = False

    with pytest.raises(ValueError, match="autocommit"):
        embed_pending(NotAutocommit(), FakeEmbedder())


@pytest.fixture
def conn(fresh_db):
    migrate(fresh_db)
    with get_connection(fresh_db, autocommit=True) as c:
        yield c


def _ingest(conn, src):
    return run_ingest(conn, [src], delay_s=0)


def _rows(conn):
    return {
        sjid: (emb, model, at)
        for sjid, emb, model, at in conn.execute(
            "SELECT source_job_id, embedding, embedding_model, embedded_at FROM jobs"
        ).fetchall()
    }


pytestmark = pytest.mark.db


def test_embeds_in_batches_with_progress(conn):
    _ingest(conn, FakeJobSource("a", [make_posting(str(i)) for i in range(5)]))
    emb, progress = FakeEmbedder(), []

    stats = embed_pending(conn, emb, batch_size=2, on_batch=progress.append)

    assert (stats.embedded, stats.batches) == (5, 3)
    assert emb.calls == [2, 2, 1] and progress == [2, 2, 1]
    assert stats.per_second > 0
    rows = _rows(conn)
    assert all(e is not None and m == embedding_tag(emb.model_name) and at is not None
               for e, m, at in rows.values())

    # Stored vector is exactly the embedding of job_text(...)
    title, company, location, desc = conn.execute(
        "SELECT title, company, location, description FROM jobs WHERE source_job_id = '0'"
    ).fetchone()
    expected = emb.embed_documents([job_text(title=title, company=company, location=location, description=desc)])[0]
    np.testing.assert_allclose(rows["0"][0], expected, rtol=1e-6)


def test_only_pending_rows_are_embedded(conn):
    src = FakeJobSource("a", [make_posting("1"), make_posting("2")])
    _ingest(conn, src)
    embed_pending(conn, FakeEmbedder())
    before = _rows(conn)

    assert embed_pending(conn, FakeEmbedder()).embedded == 0  # nothing new
    assert {k: v[2] for k, v in _rows(conn).items()} == {k: v[2] for k, v in before.items()}

    src.postings.append(make_posting("3"))
    _ingest(conn, src)
    emb = FakeEmbedder()
    assert count_pending(conn, emb) == 1
    assert embed_pending(conn, emb).embedded == 1
    assert _rows(conn)["1"][2] == before["1"][2]


def test_inactive_and_reposts_are_skipped(conn):
    now = datetime.now(UTC)
    old = make_posting("old", title="Backend Engineer", posted_at=now - timedelta(days=45))
    repost = replace(old, source_job_id="repost", posted_at=now - timedelta(days=1))
    src = FakeJobSource("a", [old, repost, make_posting("gone")])
    _ingest(conn, src)
    src.postings = [old, repost]  # "gone" is deactivated
    _ingest(conn, src)

    assert embed_pending(conn, FakeEmbedder()).embedded == 1
    rows = _rows(conn)
    assert rows["old"][0] is not None
    assert rows["repost"][0] is None  # duplicate_of set
    assert rows["gone"][0] is None  # inactive


def test_model_change_reembeds_everything(conn):
    _ingest(conn, FakeJobSource("a", [make_posting("1"), make_posting("2")]))
    embed_pending(conn, FakeEmbedder())

    other = FakeEmbedder(model_name="other-model")
    assert count_pending(conn, other) == 2
    assert embed_pending(conn, other).embedded == 2
    assert {m for _, m, _ in _rows(conn).values()} == {embedding_tag(other.model_name)}


def test_changed_jobs_get_reembedded(conn):
    src = FakeJobSource("a", [make_posting("desc"), make_posting("loc"), make_posting("same")])
    _ingest(conn, src)
    emb = FakeEmbedder()
    embed_pending(conn, emb)
    before = _rows(conn)

    src.postings = [
        make_posting("desc", description=make_posting().description + "\n- Also Rust"),
        make_posting("loc", location="Pune, India"),  # location is part of the embedded text
        make_posting("same"),
    ]
    _ingest(conn, src)

    after_ingest = _rows(conn)
    assert after_ingest["desc"] == (None, None, None)
    assert after_ingest["loc"] == (None, None, None)
    assert after_ingest["same"][2] == before["same"][2]

    assert embed_pending(conn, emb).embedded == 2
    assert not np.allclose(_rows(conn)["desc"][0], before["desc"][0])


def test_limit(conn):
    _ingest(conn, FakeJobSource("a", [make_posting(str(i)) for i in range(5)]))
    emb = FakeEmbedder()
    assert embed_pending(conn, emb, batch_size=2, limit=3).embedded == 3
    assert emb.calls == [2, 1]
    assert count_pending(conn, emb) == 2
