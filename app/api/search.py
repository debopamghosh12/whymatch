"""POST /search: hybrid retrieval over active jobs."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from functools import lru_cache
from typing import Literal

import psycopg
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, field_validator

from app.db import get_connection
from app.embeddings import Embedder, get_embedder
from app.retrieval.hybrid import (
    DEFAULT_CANDIDATES,
    DEFAULT_MAX_GHOST,
    DEFAULT_PER_COMPANY,
    DEFAULT_RRF_K,
    SearchFilters,
    hybrid_search,
)

router = APIRouter()

Seniority = Literal["intern", "entry", "mid", "senior", "staff_plus", "unknown"]


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    countries: list[str] | None = Field(default=None, max_length=50, description="ISO 3166-1 alpha-2")
    remote_ok: bool = Field(default=False, description="also include remote jobs not tied to another country")
    remote_only: bool = False
    seniority: list[Seniority] | None = None
    include_unknown_seniority: bool = False
    max_years_exp: int | None = Field(default=None, ge=0, le=30)
    max_age_days: int | None = Field(default=None, ge=1, le=3650)
    exclude_companies: list[str] | None = Field(default=None, max_length=100)
    max_ghost_score: float = Field(default=DEFAULT_MAX_GHOST, gt=0, le=1)
    limit: int = Field(default=10, ge=1, le=50)
    per_company: int | None = Field(default=DEFAULT_PER_COMPANY, ge=1, le=50)
    mode: Literal["hybrid", "text", "vector"] = "hybrid"

    @field_validator("countries")
    @classmethod
    def _iso2(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        out = [v.strip().upper() for v in value]
        bad = [v for v in out if len(v) != 2 or not v.isalpha()]
        if bad:
            raise ValueError(f"countries must be ISO 3166-1 alpha-2 codes, got {bad}")
        return out

    def filters(self) -> SearchFilters:
        return SearchFilters(
            countries=self.countries,
            remote_ok=self.remote_ok,
            remote_only=self.remote_only,
            seniority=self.seniority,
            include_unknown_seniority=self.include_unknown_seniority,
            max_years_exp=self.max_years_exp,
            max_age_days=self.max_age_days,
            exclude_companies=self.exclude_companies,
            max_ghost_score=self.max_ghost_score,
        )


class SearchResult(BaseModel):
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


class SearchResponse(BaseModel):
    query: str
    mode: str
    count: int
    results: list[SearchResult]


@lru_cache
def _app_embedder() -> Embedder:
    return get_embedder()  # LocalEmbedder loads the model on the first query


def get_search_embedder() -> Embedder:
    """Dependency; tests override it with FakeEmbedder."""
    return _app_embedder()


def get_db() -> Iterator[psycopg.Connection]:
    """Dependency; tests override it to point at a throwaway DB."""
    with get_connection() as conn:
        yield conn


@router.post("/search", response_model=SearchResponse)
def search(
    req: SearchRequest,
    conn: psycopg.Connection = Depends(get_db),
    embedder: Embedder = Depends(get_search_embedder),
) -> SearchResponse:
    hits = hybrid_search(
        conn,
        embedder,
        req.query,
        req.filters(),
        limit=req.limit,
        mode=req.mode,
        candidates=DEFAULT_CANDIDATES,
        rrf_k=DEFAULT_RRF_K,
        per_company=req.per_company,
    )
    return SearchResponse(
        query=req.query,
        mode=req.mode,
        count=len(hits),
        results=[SearchResult(**hit.__dict__) for hit in hits],
    )
