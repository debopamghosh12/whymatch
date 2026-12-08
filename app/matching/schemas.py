"""The JSON the re-rank prompt asks for (validated by LLMClient.generate_json)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Reason(BaseModel):
    claim: str = Field(min_length=1, max_length=500)
    quote: str = Field(max_length=1000)


class JobAssessment(BaseModel):
    job_id: int
    fit_score: float = Field(ge=0, le=10)
    reasons: list[Reason] = Field(default_factory=list, max_length=8)
    concerns: list[str] = Field(default_factory=list, max_length=8)


class RerankBatch(BaseModel):
    results: list[JobAssessment]
