"""What a user wants. Stored per Telegram user in profiles.profile (app/bot/store.py)."""

from __future__ import annotations

import hashlib
import math
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.retrieval.hybrid import SearchFilters

Seniority = Literal["intern", "entry", "mid", "senior", "staff_plus", "unknown"]
JobFunction = Literal["engineering", "data_ml", "product", "design", "recruiting",
                      "sales", "marketing", "ops", "support", "other"]

YEARS_SLACK = 2
_ADDED_LATER = ("remote_only",)  # a job asking for up to years_exp + 2 years is still worth showing


class MinPay(BaseModel):
    amount: float = Field(gt=0)
    currency: str = Field(default="INR", min_length=3, max_length=3)
    period: Literal["year", "month", "hour"] = "year"

    def describe(self) -> str:
        return f"{self.currency.upper()} {self.amount:,.0f} per {self.period}"


class Profile(BaseModel):
    name: str | None = Field(default=None, max_length=100)
    target_roles: list[str] = Field(min_length=1, max_length=10)
    skills: list[str] = Field(default_factory=list, max_length=40)
    years_exp: float = Field(default=0, ge=0, le=50)
    countries: list[str] = Field(default_factory=list, max_length=20, description="ISO 3166-1 alpha-2")
    remote_ok: bool = False
    remote_only: bool = False  # "no onsite/hybrid jobs"
    seniority: list[Seniority] = Field(default_factory=list)
    include_unknown_seniority: bool = False
    functions: list[JobFunction] = Field(default_factory=lambda: ["engineering", "data_ml"])
    min_pay: MinPay | None = Field(
        default=None, description="shown to the re-ranker; not a hard filter yet (pay is not ingested)")
    dealbreakers: list[str] = Field(
        default_factory=list, max_length=30,
        description='phrases; "company:X" excludes a company, "title:X" matches the title only')
    notes: str = Field(default="", max_length=2000)

    @field_validator("countries")
    @classmethod
    def _iso2(cls, value: list[str]) -> list[str]:
        out = [v.strip().upper() for v in value]
        bad = [v for v in out if len(v) != 2 or not v.isalpha()]
        if bad:
            raise ValueError(f"countries must be ISO 3166-1 alpha-2 codes, got {bad}")
        return out

    @field_validator("target_roles", "skills", "dealbreakers")
    @classmethod
    def _strip(cls, value: list[str]) -> list[str]:
        return [v.strip() for v in value if v and v.strip()]

    def profile_hash(self) -> str:
        """Stable across field order; any change to the profile gives a new hash."""
        # fields added later are left out while at their default, so hashes (and the rerank
        # cache keyed by them) of profiles from before the field existed stay the same
        exclude = {name for name in _ADDED_LATER if getattr(self, name) == type(self).model_fields[name].default}
        return hashlib.sha256(self.model_dump_json(exclude=exclude).encode("utf-8")).hexdigest()[:32]

    def query_text(self, max_skills: int = 6) -> str:
        return " ".join([*self.target_roles, *self.skills[:max_skills]])

    def excluded_companies(self) -> list[str]:
        return [d.split(":", 1)[1].strip() for d in self.dealbreakers
                if d.lower().startswith("company:") and d.split(":", 1)[1].strip()]

    def search_filters(self, exclude_job_ids: list[int] | None = None) -> SearchFilters:
        return SearchFilters(
            countries=self.countries or None,
            remote_ok=self.remote_ok or self.remote_only,
            remote_only=self.remote_only,
            exclude_job_ids=exclude_job_ids or None,
            seniority=self.seniority or None,
            include_unknown_seniority=self.include_unknown_seniority,
            include_stretch_roles="entry" in self.seniority,
            functions=self.functions or None,
            max_years_exp=math.floor(self.years_exp) + YEARS_SLACK,
            exclude_companies=self.excluded_companies() or None,
        )

    def plain_dealbreakers(self) -> list[str]:
        from app.matching.dealbreakers import describe_dealbreaker  # local import: avoids a cycle

        return [describe_dealbreaker(d) for d in self.dealbreakers]

    def describe(self) -> str:
        """Plain-text profile for the re-rank prompt."""
        lines = [
            f"Target roles: {', '.join(self.target_roles)}",
            f"Skills: {', '.join(self.skills) or '(none given)'}",
            f"Years of experience: {self.years_exp:g}",
            f"Seniority wanted: {', '.join(self.seniority) or 'any'}",
            f"Locations: {', '.join(self.countries) or 'any'}" + (
                " (remote only, no onsite or hybrid)" if self.remote_only
                else " (remote also OK)" if self.remote_ok else ""),
        ]
        if self.min_pay:
            lines.append(f"Minimum pay: {self.min_pay.describe()}")
        if self.dealbreakers:
            lines.append(f"Dealbreakers: {'; '.join(self.plain_dealbreakers())}")
        if self.notes:
            lines.append(f"Notes: {self.notes}")
        return "\n".join(lines)
