"""Migrations against a real, freshly created Postgres database."""

import numpy as np
import psycopg
import pytest

from app import db
from app.migrate import DEFAULT_DIR, discover, migrate

pytestmark = pytest.mark.db

DIM = 384

INSERT_JOB = """
INSERT INTO jobs (source, source_job_id, company, title, location, is_remote, description,
                  url, content_hash, ghost_score, ghost_reasons, embedding)
VALUES (%(source)s, %(source_job_id)s, 'Acme', 'Senior Python Engineer', 'Berlin', TRUE,
        'Build FastAPI services on Postgres.', 'https://example.test/jobs/1', 'hash-1',
        %(ghost_score)s, %(ghost_reasons)s, %(embedding)s)
RETURNING id
"""


def _job(**overrides):
    params = {
        "source": "test",
        "source_job_id": "job-1",
        "ghost_score": 0.25,
        "ghost_reasons": ["no salary listed"],
        "embedding": np.linspace(-1, 1, DIM, dtype=np.float32),
    }
    params.update(overrides)
    return params


def test_migrations_are_idempotent(fresh_db):
    expected = [m.filename for m in discover(DEFAULT_DIR)]

    assert migrate(fresh_db) == expected
    assert migrate(fresh_db) == []  # second run: nothing to do

    # The SQL itself is also safe to re-execute (IF NOT EXISTS everywhere).
    with psycopg.connect(fresh_db, autocommit=True) as conn:
        for m in discover(DEFAULT_DIR):
            conn.execute(m.sql)
        versions = [r[0] for r in conn.execute("SELECT version FROM schema_migrations ORDER BY 1")]
        indexes = {r[0] for r in conn.execute("SELECT indexname FROM pg_indexes WHERE tablename = 'jobs'")}

    assert versions == [m.version for m in discover(DEFAULT_DIR)]
    assert {"jobs_tsv_gin", "jobs_embedding_hnsw", "jobs_content_hash", "jobs_active_source_seen"} <= indexes


def test_insert_and_read_back_job_with_embedding(fresh_db):
    migrate(fresh_db)
    params = _job()

    with db.get_connection(fresh_db) as conn:
        job_id = conn.execute(INSERT_JOB, params).fetchone()[0]
        row = conn.execute(
            """
            SELECT company, title, is_remote, is_active, ghost_score, ghost_reasons, embedding,
                   first_seen_at = last_seen_at,
                   tsv @@ to_tsquery('english', 'python:A'),
                   tsv @@ to_tsquery('english', 'fastapi:B'),
                   tsv @@ to_tsquery('english', 'fastapi:A'),
                   embedding <=> %s
            FROM jobs WHERE id = %s
            """,
            (params["embedding"], job_id),
        ).fetchone()

    (company, title, is_remote, is_active, ghost_score, ghost_reasons, embedding,
     same_seen, title_hit_a, desc_hit_b, desc_hit_a, cosine_dist) = row

    assert (company, title, is_remote, is_active) == ("Acme", "Senior Python Engineer", True, True)
    assert ghost_score == pytest.approx(0.25)
    assert ghost_reasons == ["no salary listed"]
    assert embedding.shape == (DIM,)
    np.testing.assert_allclose(embedding, params["embedding"], rtol=1e-6)
    assert same_seen
    assert title_hit_a and desc_hit_b and not desc_hit_a  # title weighted A, description B
    assert cosine_dist == pytest.approx(0.0, abs=1e-6)


def test_constraints(fresh_db):
    migrate(fresh_db)
    with db.get_connection(fresh_db) as conn:
        first = conn.execute(INSERT_JOB, _job()).fetchone()[0]

        # duplicate_of FK works
        dup = conn.execute(INSERT_JOB, _job(source="other")).fetchone()[0]
        conn.execute("UPDATE jobs SET duplicate_of = %s WHERE id = %s", (first, dup))

    with pytest.raises(psycopg.errors.UniqueViolation):
        with db.get_connection(fresh_db) as conn:
            conn.execute(INSERT_JOB, _job())

    with pytest.raises(psycopg.errors.CheckViolation):
        with db.get_connection(fresh_db) as conn:
            conn.execute(INSERT_JOB, _job(source_job_id="job-2", ghost_score=1.5))

    with pytest.raises(psycopg.errors.DataException):
        with db.get_connection(fresh_db) as conn:
            conn.execute(INSERT_JOB, _job(source_job_id="job-3", embedding=np.zeros(3, np.float32)))
