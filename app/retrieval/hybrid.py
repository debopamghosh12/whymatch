"""Hybrid retrieval: hard filters, then full-text + vector candidates fused with
Reciprocal Rank Fusion, in a single SQL query.

    score(job) = 1/(k + text_rank) + 1/(k + vector_rank)     (k = 60; a missing rank adds 0)

After fusion, a multi-location group (same listing in several cities) is shown
once, and at most `per_company` jobs per company are returned.

Location semantics:
  countries      job.country must be one of these ...
  remote_ok      ... or the job is remote and not tied to another country (country IS NULL).
                 A "Remote - US" job has country US, so it does not leak into an India search.
  remote_only    only remote jobs (combined with the above).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import psycopg

from app.embeddings.base import Embedder
from app.embeddings.job_text import embedding_tag
from app.ingest.seniority import LEVELS

Mode = Literal["hybrid", "text", "vector"]

DEFAULT_CANDIDATES = 200
DEFAULT_RRF_K = 60
DEFAULT_PER_COMPANY = 2
DEFAULT_MAX_GHOST = 0.5


@dataclass(frozen=True)
class SearchFilters:
    countries: Sequence[str] | None = None
    remote_ok: bool = False
    remote_only: bool = False
    seniority: Sequence[str] | None = None
    include_unknown_seniority: bool = False
    max_years_exp: int | None = None
    max_age_days: int | None = None
    exclude_companies: Sequence[str] | None = None
    max_ghost_score: float = DEFAULT_MAX_GHOST

    def __post_init__(self) -> None:
        bad = set(self.seniority or ()) - set(LEVELS)
        if bad:
            raise ValueError(f"unknown seniority level(s): {sorted(bad)}")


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
    url: str | None
    posted_at: datetime | None
    ghost_score: float | None
    score: float
    text_rank: int | None
    vector_rank: int | None


_OPERATORS = re.compile(r'["]|(?:^|\s)-\S|\bor\b', re.I)
_WORD = re.compile(r"[\w+#.]+")


def text_query(query: str) -> str:
    """Input for websearch_to_tsquery.

    Plain queries become "a or b or c", so a job need not contain every word
    (ts_rank_cd still rewards jobs matching more of them, closer together).
    Queries using web-search syntax (quotes, -exclusions, or) pass through as-is.
    """
    if _OPERATORS.search(query):
        return query
    words = [w for w in _WORD.findall(query) if w.lower() not in {"or", "and"}]
    return " or ".join(words)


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
            OR (%(remote_ok)s AND j.is_remote AND j.country IS NULL)
      )
      AND (
            %(seniority)s::text[] IS NULL
            OR j.seniority = ANY(%(seniority)s::text[])
            OR (%(include_unknown)s AND j.seniority = 'unknown')
      )
      AND (%(max_years)s::int IS NULL OR j.min_years_exp IS NULL OR j.min_years_exp <= %(max_years)s::int)
      AND (
            %(max_age_days)s::int IS NULL
            OR COALESCE(j.posted_at, j.first_seen_at) >= now() - make_interval(days => %(max_age_days)s::int)
      )
      AND (%(exclude)s::text[] IS NULL OR NOT (lower(j.company) = ANY(%(exclude)s::text[])))
),
text_hits AS (
    SELECT f.id, row_number() OVER (ORDER BY ts_rank_cd(f.tsv, q.q, 1) DESC, f.id) AS rank
    FROM filtered f, (SELECT websearch_to_tsquery('english', %(text_query)s) AS q) q
    WHERE %(text_k)s::int > 0 AND f.tsv @@ q.q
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
SELECT j.id, j.title, j.company, j.location,
       CASE WHEN j.group_id IS NOT NULL THEN (
           SELECT string_agg(DISTINCT m.location, ' / ')
           FROM jobs m WHERE m.group_id = j.group_id AND m.is_active
       ) END AS group_locations,
       j.country, j.is_remote, j.seniority, j.min_years_exp, j.url, j.posted_at, j.ghost_score,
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
    params = {
        "max_ghost": filters.max_ghost_score,
        "remote_only": filters.remote_only,
        "countries": _array(filters.countries, upper=True),
        "remote_ok": filters.remote_ok,
        "seniority": _array(filters.seniority),
        "include_unknown": filters.include_unknown_seniority,
        "max_years": filters.max_years_exp,
        "max_age_days": filters.max_age_days,
        "exclude": _array(filters.exclude_companies, lower=True),
        "text_query": text_query(query),
        "text_k": candidates if use_text else 0,
        "qvec": embedder.embed_query(query) if use_vector else None,
        "vector_k": candidates if use_vector else 0,
        "tag": embedding_tag(embedder.model_name),
        "rrf_k": rrf_k,
        "per_company": per_company,
        "limit": limit,
    }
    rows = conn.execute(_SQL, params).fetchall()
    return [SearchHit(*row) for row in rows]
