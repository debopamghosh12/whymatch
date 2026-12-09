"""LLM re-rank cache keyed by (profile_hash, job_id, prompt_version).

The job's content_hash is stored too: if the description changed since, the entry
is ignored (quotes may no longer match) and overwritten after the new call. With
`model`/`models`, only entries written by those models count (comparing models never mixes
answers; a re-rank fallback chain reads entries from any of its models).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

import psycopg
from psycopg.types.json import Jsonb
from pydantic import ValidationError

from app.matching.schemas import JobAssessment

logger = logging.getLogger(__name__)


def cache_get(
    conn: psycopg.Connection, profile_hash: str, prompt_version: str, jobs: dict[int, str],
    *, model: str | None = None, models: list[str] | None = None,
) -> dict[int, JobAssessment]:
    """`jobs`: job_id -> current content_hash. Returns the valid cached assessments.
    `model` / `models`: only entries written by that model / one of those models."""
    if not jobs:
        return {}
    if model is not None:
        models = [model]
    rows = conn.execute(
        """SELECT job_id, job_content_hash, result FROM llm_rerank_cache
           WHERE profile_hash = %s AND prompt_version = %s AND job_id = ANY(%s)
             AND (%s::text[] IS NULL OR model = ANY(%s::text[]))""",
        (profile_hash, prompt_version, list(jobs), models, models),
    ).fetchall()
    out: dict[int, JobAssessment] = {}
    for job_id, content_hash, result in rows:
        if content_hash != jobs.get(job_id):
            continue
        try:
            out[job_id] = JobAssessment.model_validate(result)
        except ValidationError:
            logger.warning("ignoring unreadable cache entry for job %s", job_id)
    return out


def cache_put(
    conn: psycopg.Connection,
    profile_hash: str,
    prompt_version: str,
    model: str,
    entries: Iterable[tuple[JobAssessment, str]],
) -> int:
    """entries: (assessment, job content_hash). Returns rows written."""
    rows = [(profile_hash, a.job_id, prompt_version, h, model, Jsonb(a.model_dump())) for a, h in entries]
    if not rows:
        return 0
    with conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO llm_rerank_cache
                   (profile_hash, job_id, prompt_version, job_content_hash, model, result)
               VALUES (%s, %s, %s, %s, %s, %s)
               ON CONFLICT (profile_hash, job_id, prompt_version) DO UPDATE SET
                   job_content_hash = EXCLUDED.job_content_hash, model = EXCLUDED.model,
                   result = EXCLUDED.result, created_at = now()""",
            rows,
        )
    return len(rows)
