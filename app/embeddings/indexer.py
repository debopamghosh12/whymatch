"""Embed jobs that need it: active, not a repost, and no embedding from the
current model + job-text version. Each batch commits on its own, so an
interrupted run keeps its progress.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import psycopg

from app.embeddings.base import Embedder
from app.embeddings.job_text import embedding_tag, job_text

DEFAULT_BATCH_SIZE = 64

_NEEDS_EMBEDDING = """
    is_active AND duplicate_of IS NULL
    AND (embedding IS NULL OR embedding_model IS DISTINCT FROM %(tag)s)
"""


@dataclass
class EmbedStats:
    embedded: int = 0
    batches: int = 0
    seconds: float = 0.0

    @property
    def per_second(self) -> float:
        return self.embedded / self.seconds if self.seconds > 0 else 0.0


def count_pending(conn: psycopg.Connection, embedder: Embedder) -> int:
    tag = embedding_tag(embedder.model_name)
    return conn.execute(f"SELECT count(*) FROM jobs WHERE {_NEEDS_EMBEDDING}", {"tag": tag}).fetchone()[0]


def embed_pending(
    conn: psycopg.Connection,
    embedder: Embedder,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    limit: int | None = None,
    on_batch: Callable[[int], None] | None = None,
) -> EmbedStats:
    """Embed pending jobs in id order. `conn` must be autocommit (one txn per batch)."""
    if not conn.autocommit:
        raise ValueError("embed_pending needs an autocommit connection (it commits per batch)")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    tag = embedding_tag(embedder.model_name)
    stats = EmbedStats()
    started = time.perf_counter()
    last_id = 0
    while limit is None or stats.embedded < limit:
        take = batch_size if limit is None else min(batch_size, limit - stats.embedded)
        rows = conn.execute(
            f"""
            SELECT id, title, company, location, description FROM jobs
            WHERE {_NEEDS_EMBEDDING} AND id > %(last_id)s
            ORDER BY id LIMIT %(take)s
            """,
            {"tag": tag, "last_id": last_id, "take": take},
        ).fetchall()
        if not rows:
            break

        texts = [
            job_text(title=t, company=c, location=loc, description=d) for _, t, c, loc, d in rows
        ]
        vectors = embedder.embed_documents(texts)
        if vectors.shape != (len(rows), embedder.dim):
            raise ValueError(f"embedder returned shape {vectors.shape}, expected {(len(rows), embedder.dim)}")

        with conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                "UPDATE jobs SET embedding = %s, embedding_model = %s, embedded_at = now() WHERE id = %s",
                [(vec, tag, row[0]) for vec, row in zip(vectors, rows)],
            )

        last_id = rows[-1][0]
        stats.embedded += len(rows)
        stats.batches += 1
        if on_batch:
            on_batch(len(rows))

    stats.seconds = time.perf_counter() - started
    return stats
