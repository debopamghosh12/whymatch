"""The JSON the re-rank prompts ask for (validated by LLMClient.generate_json)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator


class Reason(BaseModel):
    claim: str = Field(min_length=1, max_length=500)
    quote: str = Field(max_length=1000)
    profile_match: str | None = Field(default=None, max_length=200)  # rerank_v2+


class JobAssessment(BaseModel):
    job_id: int  # lax mode: "5541" is accepted as 5541
    fit_score: float = Field(ge=0, le=10)
    low_confidence: bool = False  # rerank_v2+; the engine also derives it from fit_score
    reasons: list[Reason] = Field(default_factory=list, max_length=8)
    concerns: list[str] = Field(default_factory=list, max_length=8)


class RerankBatch(BaseModel):
    results: list[JobAssessment]

    @model_validator(mode="before")
    @classmethod
    def _unwrap_list(cls, data: Any) -> Any:
        """Models sometimes wrap the object in a list: [{"results": [...]}] or [{job}, ...]."""
        if isinstance(data, list):
            if len(data) == 1 and isinstance(data[0], dict) and "results" in data[0]:
                return data[0]
            return {"results": data}
        # double-wrapped: {"results": [{"results": [...]}]}
        if isinstance(data, dict):
            inner = data.get("results")
            if (isinstance(inner, list) and len(inner) == 1 and isinstance(inner[0], dict)
                    and "results" in inner[0] and "job_id" not in inner[0]):
                return inner[0]
        return data
