"""POST /match: profile in, top 3 jobs with grounded reasons out."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from functools import lru_cache

import psycopg
from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.api.search import get_search_embedder
from app.config import get_settings
from app.db import get_connection
from app.embeddings import Embedder
from app.llm import LLMClient, get_llm
from app.matching.engine import match_profile
from app.profile import Profile

router = APIRouter()

LOW_CONFIDENCE_LABEL = "low confidence: shown because fewer than 3 confident matches"


class MatchReason(BaseModel):
    claim: str
    quote: str
    match: str  # exact | fuzzy
    similarity: float
    profile_match: str | None  # the profile item this reason uses (rerank_v2+)


class MatchedJob(BaseModel):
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
    fit_score: float
    retrieval_score: float
    text_rank: int | None
    vector_rank: int | None
    reasons: list[MatchReason]
    concerns: list[str]
    from_cache: bool
    reasked: bool
    low_confidence: bool
    label: str  # "match" | "low confidence: shown because fewer than 3 confident matches"


class MatchResponse(BaseModel):
    run_id: int | None
    profile_hash: str
    prompt_version: str
    model: str
    query: str
    searched_as: str
    min_pay_enforced: bool = False  # pay is not ingested yet; the re-ranker only sees it
    matches: list[MatchedJob]
    stats: dict


@lru_cache
def _app_llm() -> LLMClient:
    return get_llm(step="rerank")


def get_llm_client() -> LLMClient:
    """Dependency; tests override it with FakeLLM."""
    return _app_llm()


def get_match_db() -> Iterator[psycopg.Connection]:
    """Autocommit connection (the engine writes cache and run rows); tests override it."""
    with get_connection(autocommit=True) as conn:
        yield conn


@router.post("/match", response_model=MatchResponse)
def match(
    profile: Profile,
    conn: psycopg.Connection = Depends(get_match_db),
    embedder: Embedder = Depends(get_search_embedder),
    llm: LLMClient = Depends(get_llm_client),
) -> MatchResponse:
    settings = get_settings()
    result = match_profile(conn, embedder, llm, profile, rerank_n=settings.rerank_n,
                           batch_size=settings.rerank_batch_size)
    return MatchResponse(
        run_id=result.run_id,
        profile_hash=result.profile_hash,
        prompt_version=result.prompt_version,
        model=result.model,
        query=result.query_text,
        searched_as=result.searched_as,
        matches=[
            MatchedJob(
                **{k: getattr(m.hit, k) for k in (
                    "id", "title", "company", "location", "group_locations", "country", "is_remote",
                    "seniority", "min_years_exp", "job_function", "url", "posted_at",
                    "text_rank", "vector_rank")},
                fit_score=m.fit_score,
                retrieval_score=m.hit.score,
                reasons=[MatchReason(claim=r.claim, quote=r.quote, match=r.match, similarity=r.similarity,
                                     profile_match=r.profile_match)
                         for r in m.reasons],
                concerns=m.concerns,
                from_cache=m.from_cache,
                reasked=m.reasked,
                low_confidence=m.low_confidence,
                label=LOW_CONFIDENCE_LABEL if m.low_confidence else "match",
            )
            for m in result.matches
        ],
        stats=result.stats.as_dict(),
    )
