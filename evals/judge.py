"""LLM judge for shown reasons: does the quote support the claim, is it relevant to the profile.

One call per (profile, variant): all shown reasons in a batch. The judge must be a different
model from the re-ranker it judges (run.py enforces it and records which model judged).
"""

from __future__ import annotations

import hashlib
import html
from pathlib import Path
from string import Template
from typing import Literal

from pydantic import BaseModel, Field

from app.profile import Profile

PROMPT_VERSION = "judge_reasons_v1"
PROMPT = Path(__file__).resolve().parent.parent / "prompts" / f"{PROMPT_VERSION}.txt"


class ReasonVerdict(BaseModel):
    id: int
    supports: Literal["yes", "partial", "no"]
    relevant: Literal["yes", "no"]
    why: str = ""


class JudgeBatch(BaseModel):
    verdicts: list[ReasonVerdict] = Field(max_length=60)


def reason_id(profile_id: str, job_id: int, claim: str, quote: str) -> str:
    return hashlib.sha1(f"{profile_id}|{job_id}|{claim}|{quote}".encode()).hexdigest()[:12]


def build_prompt(profile: Profile, reasons: list[dict]) -> str:
    """reasons: {"title", "company", "claim", "quote", "profile_match"}; ids are list positions."""
    blocks = []
    for i, r in enumerate(reasons):
        blocks.append("\n".join([
            f'<reason id="{i}" job="{html.escape(r["title"])} at {html.escape(r["company"])}">',
            f"claim: {r['claim']}",
            f'quote: "{r["quote"]}"',
            *( [f"profile item it cites: {r['profile_match']}"] if r.get("profile_match") else []),
            "</reason>",
        ]))
    return Template(PROMPT.read_text(encoding="utf-8")).substitute(
        profile=profile.describe(), count=len(reasons), reasons="\n\n".join(blocks),
        ids=", ".join(str(i) for i in range(len(reasons))))


def judge_reasons(llm, profile: Profile, reasons: list[dict]) -> list[ReasonVerdict | None]:
    """One verdict per reason (None where the judge skipped one)."""
    if not reasons:
        return []
    out = llm.generate_json(build_prompt(profile, reasons), JudgeBatch)
    by_id = {v.id: v for v in out.verdicts}
    return [by_id.get(i) for i in range(len(reasons))]
