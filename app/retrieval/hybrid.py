"""Hybrid retrieval: hard filters, then full-text + vector candidates fused with
Reciprocal Rank Fusion, in a single SQL query.

    score(job) = 1/(k + text_rank) + 1/(k + vector_rank)     (k = 60; a missing rank adds 0)

After fusion, a multi-location group (same listing in several cities) is shown
once, and at most `per_company` jobs per company are returned.

The query is cleaned first (app/retrieval/query.py): words a filter already
enforces are dropped, and the text arm only admits jobs matching a specific word.

Location semantics:
  countries      job.country must be one of these ...
  remote_ok      ... or the job is remote, not tied to another country (country IS NULL),
                 and names no region that excludes them ("Remote, EMEA" is out for IN;
                 "Remote, APAC", "Remote, Global" and plain "Remote" are in).
  remote_only    only remote jobs (combined with the above).

Seniority: `seniority` lists allowed levels; `include_unknown_seniority` adds
'unknown'; `include_stretch_roles` (with 'entry' requested) adds 'mid' jobs that ask
for at most STRETCH_MAX_YEARS of experience.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import psycopg

from app.embeddings.base import Embedder
from app.embeddings.job_text import embedding_tag
from app.ingest.companies import squash
from app.ingest.geo import regions_covering
from app.ingest.job_function import FUNCTIONS
from app.ingest.seniority import LEVELS
from app.retrieval.query import prepare_query, text_query

__all__ = ["SearchFilters", "SearchHit", "hybrid_search", "prepare_query", "text_query"]

Mode = Literal["hybrid", "text", "vector"]

DEFAULT_CANDIDATES = 200
DEFAULT_RRF_K = 60
DEFAULT_PER_COMPANY = 2
DEFAULT_MAX_GHOST = 0.5
STRETCH_MAX_YEARS = 1


@dataclass(frozen=True)
class SearchFilters:
    countries: Sequence[str] | None = None
    remote_ok: bool = False
    remote_only: bool = False
    seniority: Sequence[str] | None = None
    include_unknown_seniority: bool = False
    include_stretch_roles: bool = False
    functions: Sequence[str] | None = None
    max_years_exp: int | None = None
    max_age_days: int | None = None
    exclude_companies: Sequence[str] | None = None
    exclude_job_ids: Sequence[int] | None = None  # e.g. already delivered; their groups too
    max_ghost_score: float = DEFAULT_MAX_GHOST

    def __post_init__(self) -> None:
        bad = set(self.seniority or ()) - set(LEVELS)
        if bad:
            raise ValueError(f"unknown seniority level(s): {sorted(bad)}")
        bad = set(self.functions or ()) - set(FUNCTIONS)
        if bad:
            raise ValueError(f"unknown job function(s): {sorted(bad)}")


@dataclass(frozen=True)
class SearchHit:
    id: int
    title: str
    company: str
    location: str | None
    group_locations: str | None
    country: str | None
    is_remote: bool
    seniority: str
    min_years_exp: int | None
    job_function: str
    url: str | None
    posted_at: datetime | None
    ghost_score: float | None
    score: float
    text_rank: int | None
    vector_rank: int | None


_SQL = """
WITH filtered AS MATERIALIZED (
    SELECT j.id, j.tsv, j.embedding, j.embedding_model, j.company, j.group_id
    FROM jobs j
    WHERE j.is_active
      AND j.duplicate_of IS NULL
      AND COALESCE(j.ghost_score, 0) < %(max_ghost)s
      AND (NOT %(remote_only)s OR j.is_remote)
      AND (
            %(countries)s::text[] IS NULL
            OR j.country = ANY(%(countries)s::text[])
            OR (%(remote_ok)s AND j.is_remote AND j.country IS NULL
                AND (j.remote_regions IS NULL OR j.remote_regions && %(regions)s::text[]))
      )
      AND (
            %(seniority)s::text[] IS NULL
            OR j.seniority = ANY(%(seniority)s::text[])
            OR (%(include_unknown)s AND j.seniority = 'unknown')
            OR (%(stretch)s AND j.seniority = 'mid' AND j.min_years_exp <= %(stretch_years)s::int)
      )
      AND (%(functions)s::text[] IS NULL OR j.job_function = ANY(%(functions)s::text[]))
      AND (%(max_years)s::int IS NULL OR j.min_years_exp IS NULL OR j.min_years_exp <= %(max_years)s::int)
      AND (
            %(max_age_days)s::int IS NULL
            OR COALESCE(j.posted_at, j.first_seen_at) >= now() - make_interval(days => %(max_age_days)s::int)
      )
      AND (%(exclude)s::text[] IS NULL OR NOT (
            regexp_replace(lower(j.company), '[^a-z0-9]', '', 'g') = ANY(%(exclude)s::text[])
            OR regexp_replace(lower(COALESCE(j.company_display, '')), '[^a-z0-9]', '', 'g') = ANY(%(exclude)s::text[])))
      AND (%(exclude_ids)s::bigint[] IS NULL OR NOT (
            j.id = ANY(%(exclude_ids)s::bigint[])
            OR j.group_id IN (SELECT x.group_id FROM jobs x
                              WHERE x.id = ANY(%(exclude_ids)s::bigint[]) AND x.group_id IS NOT NULL)))
),
text_hits AS (
    -- specific terms decide the order; generic ones ("engineer") only break ties
    SELECT f.id, row_number() OVER (
               ORDER BY ts_rank_cd(f.tsv, q.required, 1) DESC, ts_rank_cd(f.tsv, q.ranked, 1) DESC, f.id
           ) AS rank
    FROM filtered f,
         (SELECT websearch_to_tsquery('english', %(text_all)s) AS ranked,
                 websearch_to_tsquery('english', %(text_required)s) AS required) q
    WHERE %(text_k)s::int > 0 AND f.tsv @@ q.required
    ORDER BY rank
    LIMIT %(text_k)s::int
),
vector_hits AS (
    SELECT f.id, row_number() OVER (ORDER BY f.embedding <=> %(qvec)s::vector, f.id) AS rank
    FROM filtered f
    WHERE %(vector_k)s::int > 0 AND f.embedding IS NOT NULL AND f.embedding_model = %(tag)s
    ORDER BY rank
    LIMIT %(vector_k)s::int
),
fused AS (
    SELECT COALESCE(t.id, v.id) AS id,
           t.rank AS text_rank,
           v.rank AS vector_rank,
           (COALESCE(1.0 / (%(rrf_k)s::int + t.rank), 0)
            + COALESCE(1.0 / (%(rrf_k)s::int + v.rank), 0))::float8 AS score
    FROM text_hits t
    FULL OUTER JOIN vector_hits v ON v.id = t.id
),
one_per_group AS (
    SELECT fu.*, f.company,
           row_number() OVER (PARTITION BY COALESCE(f.group_id, f.id) ORDER BY fu.score DESC, fu.id) AS group_pos
    FROM fused fu JOIN filtered f ON f.id = fu.id
),
capped AS (
    SELECT g.*,
           row_number() OVER (PARTITION BY lower(g.company) ORDER BY g.score DESC, g.id) AS company_pos
    FROM one_per_group g
    WHERE g.group_pos = 1
)
SELECT j.id, j.title, COALESCE(j.company_display, j.company) AS company, j.location,
       CASE WHEN j.group_id IS NOT NULL THEN (
           SELECT string_agg(DISTINCT m.location, ' / ')
           FROM jobs m WHERE m.group_id = j.group_id AND m.is_active
       ) END AS group_locations,
       j.country, j.is_remote, j.seniority, j.min_years_exp, j.job_function, j.url, j.posted_at, j.ghost_score,
       c.score, c.text_rank, c.vector_rank
FROM capped c
JOIN jobs j ON j.id = c.id
WHERE %(per_company)s::int IS NULL OR c.company_pos <= %(per_company)s::int
ORDER BY c.score DESC, c.id
LIMIT %(limit)s::int
"""


def _array(values: Sequence[str] | None, *, lower: bool = False, upper: bool = False) -> list[str] | None:
    if not values:
        return None
    out = [v.strip() for v in values if v and v.strip()]
    if lower:
        out = [v.lower() for v in out]
    if upper:
        out = [v.upper() for v in out]
    return out or None


def hybrid_search(
    conn: psycopg.Connection,
    embedder: Embedder,
    query: str,
    filters: SearchFilters = SearchFilters(),
    *,
    limit: int = 10,
    mode: Mode = "hybrid",
    candidates: int = DEFAULT_CANDIDATES,
    rrf_k: int = DEFAULT_RRF_K,
    per_company: int | None = DEFAULT_PER_COMPANY,
) -> list[SearchHit]:
    """`mode` text/vector disables the other arm (used by the bench to compare)."""
    if mode not in ("hybrid", "text", "vector"):
        raise ValueError(f"unknown mode {mode!r}")
    use_text = mode in ("hybrid", "text")
    use_vector = mode in ("hybrid", "vector")
    prepared = prepare_query(query, filters)
    countries = _array(filters.countries, upper=True)
    seniority = _array(filters.seniority)
    params = {
        "max_ghost": filters.max_ghost_score,
        "remote_only": filters.remote_only,
        "countries": countries,
        "remote_ok": filters.remote_ok,
        "regions": regions_covering(countries or []),
        "seniority": seniority,
        "include_unknown": filters.include_unknown_seniority,
        "stretch": bool(filters.include_stretch_roles and seniority and "entry" in seniority),
        "stretch_years": STRETCH_MAX_YEARS,
        "functions": _array(filters.functions),
        "max_years": filters.max_years_exp,
        "max_age_days": filters.max_age_days,
        "exclude": [squash(c) for c in filters.exclude_companies if squash(c)] or None
        if filters.exclude_companies else None,
        "exclude_ids": [int(i) for i in filters.exclude_job_ids] if filters.exclude_job_ids else None,
        "text_all": prepared.text_all,
        "text_required": prepared.text_required,
        "text_k": candidates if use_text else 0,
        "qvec": embedder.embed_query(prepared.semantic) if use_vector else None,
        "vector_k": candidates if use_vector else 0,
        "tag": embedding_tag(embedder.model_name),
        "rrf_k": rrf_k,
        "per_company": per_company,
        "limit": limit,
    }
    rows = conn.execute(_SQL, params).fetchall()
    return [SearchHit(*row) for row in rows]
