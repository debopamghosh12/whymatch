"""Free-text messages: one LLM call decides on a reply and at most one tool.

Token budget: the prompt carries the profile summary, the last few delivered matches,
a rolling summary and the last MAX_TURNS turns (each cut to TURN_CHARS). When turns
would overflow, the oldest are folded into the summary by the same call (the reply's
"summary" field), so a message costs exactly one LLM call. Tools run in code, without
a second call: explain_match answers from the stored, already-grounded reasons.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from string import Template
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.bot.questions import parse_country
from app.llm.base import LLMClient, LLMError
from app.matching.dealbreakers import describe_dealbreaker
from app.matching.engine import PROMPTS_DIR
from app.profile import MinPay, Profile, Seniority

logger = logging.getLogger(__name__)

PROMPT_VERSION = "agent_v2"  # v2: city:/title: dealbreaker forms
MAX_TURNS = 10
TURN_CHARS = 300
SUMMARY_CHARS = 600
MATCHES_SHOWN = 8

ToolName = Literal["update_preferences", "find_matches", "explain_match", "give_feedback"]


class ToolCall(BaseModel):
    name: ToolName
    args: dict[str, Any] = Field(default_factory=dict)


class AgentDecision(BaseModel):
    reply: str = Field(default="", max_length=2000)
    tool: ToolCall | None = None
    summary: str | None = Field(default=None, max_length=4000)


class PreferenceChanges(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_roles: list[str] | None = None
    add_skills: list[str] | None = None
    remove_skills: list[str] | None = None
    years_exp: float | None = Field(default=None, ge=0, le=50)
    countries: list[str] | None = None
    remote_ok: bool | None = None
    remote_only: bool | None = None
    add_dealbreakers: list[str] | None = None
    remove_dealbreakers: list[str] | None = None
    seniority: list[Seniority] | None = None
    min_pay: MinPay | None = None
    clear_min_pay: bool = False

    def apply(self, profile: Profile) -> tuple[Profile, list[str]]:
        """New profile + a human-readable line per change (empty list: nothing changed)."""
        data = profile.model_dump()
        notes: list[str] = []

        def merge(field: str, add: list[str] | None, remove: list[str] | None, label: str,
                  show=lambda v: v) -> None:
            current = list(data[field])
            lowered = {v.lower() for v in current}
            for v in add or []:
                if v.strip() and v.strip().lower() not in lowered:
                    current.append(v.strip())
                    lowered.add(v.strip().lower())
                    notes.append(f"added {label}: {show(v.strip())}")
            drop = {v.strip().lower() for v in remove or []}
            if drop:
                kept = [v for v in current if v.lower() not in drop]
                notes.extend(f"removed {label}: {show(v)}" for v in current if v.lower() in drop)
                current = kept
            data[field] = current

        if self.target_roles:
            data["target_roles"] = self.target_roles
            notes.append(f"roles: {', '.join(self.target_roles)}")
        merge("skills", self.add_skills, self.remove_skills, "skill")
        merge("dealbreakers", self.add_dealbreakers, self.remove_dealbreakers, "dealbreaker", describe_dealbreaker)
        if self.years_exp is not None:
            data["years_exp"] = self.years_exp
            notes.append(f"experience: {self.years_exp:g} years")
        if self.countries is not None:
            codes = [parse_country(c) or c for c in self.countries]  # "India" -> "IN"
            data["countries"] = codes
            notes.append(f"countries: {', '.join(codes) or 'any'}")
        if self.remote_only is not None:
            data["remote_only"] = self.remote_only
            if self.remote_only:
                data["remote_ok"] = True
            notes.append("remote jobs only (no onsite or hybrid)" if self.remote_only else "onsite jobs allowed again")
        if self.remote_ok is not None and not self.remote_only:
            data["remote_ok"] = self.remote_ok
            notes.append(f"remote jobs {'welcome' if self.remote_ok else 'not wanted'}")
        if self.seniority:
            data["seniority"] = self.seniority
            notes.append(f"level: {', '.join(self.seniority)}")
        if self.min_pay is not None:
            data["min_pay"] = self.min_pay.model_dump()
            notes.append(f"minimum pay: {self.min_pay.describe()}")
        elif self.clear_min_pay:
            data["min_pay"] = None
            notes.append("no minimum pay")
        new = Profile.model_validate(data)
        return new, (notes if new != profile else [])


@dataclass(frozen=True)
class AgentContext:
    profile: Profile
    matches: list[dict[str, Any]]  # recent deliveries: {"job_id", "details", "feedback"}
    turns: list[dict[str, str]]
    summary: str


@dataclass(frozen=True)
class AgentStep:
    decision: AgentDecision
    turns: list[dict[str, str]]  # memory to store (this exchange added by the caller)
    summary: str


def _cut(text: str, n: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[:n - 1] + "…"


def _matches_block(matches: list[dict[str, Any]]) -> str:
    if not matches:
        return "(none sent yet)"
    lines = []
    for m in matches[:MATCHES_SHOWN]:
        d = m["details"]
        fb = f", feedback {m['feedback']}" if m.get("feedback") else ""
        lines.append(f"- job_id {m['job_id']}: {d.get('title')} at {d.get('company')} (fit {d.get('fit_score')}{fb})")
    return "\n".join(lines)


def build_prompt(ctx: AgentContext, message: str, fold: list[dict[str, str]]) -> str:
    template = Template((PROMPTS_DIR / f"{PROMPT_VERSION}.txt").read_text(encoding="utf-8"))
    turns = "\n".join(f"{t['role']}: {t['text']}" for t in ctx.turns) or "(no earlier messages)"
    fold_text = ""
    if fold:
        fold_text = ("\nMEMORY: these oldest messages are being dropped. Write a new summary (max 80 words) "
                     "that merges the old summary with them, keeping facts about the user's wishes:\n"
                     + "\n".join(f"{t['role']}: {t['text']}" for t in fold) + "\n")
    return template.substitute(
        profile=ctx.profile.describe(),
        matches=_matches_block(ctx.matches),
        summary=ctx.summary or "(none)",
        turns=turns,
        message=_cut(message, 1000),
        fold=fold_text,
        summary_spec='"<new summary>"' if fold else "null",
    )


def decide(llm: LLMClient, ctx: AgentContext, message: str) -> AgentStep:
    """One LLM call. Raises LLMError if the provider fails."""
    keep = MAX_TURNS - 2  # room for this exchange
    fold = ctx.turns[:-keep] if len(ctx.turns) > keep else []
    kept = ctx.turns[len(fold):]
    decision = llm.generate_json(build_prompt(ctx, message, fold), AgentDecision)
    summary = ctx.summary
    if fold:
        summary = decision.summary or " ".join(
            [ctx.summary, *(f"{t['role']}: {t['text']}" for t in fold)]).strip()
    return AgentStep(decision, kept, _cut(summary, SUMMARY_CHARS))


def add_turns(turns: list[dict[str, str]], user_text: str, bot_text: str) -> list[dict[str, str]]:
    return [*turns, {"role": "user", "text": _cut(user_text, TURN_CHARS)},
            {"role": "bot", "text": _cut(bot_text, TURN_CHARS)}][-MAX_TURNS:]


def parse_changes(args: dict[str, Any]) -> PreferenceChanges:
    """Tool args -> validated changes (ValidationError if the LLM sent something odd)."""
    raw = args.get("changes", args)
    return PreferenceChanges.model_validate(raw)


__all__ = ["AgentContext", "AgentDecision", "AgentStep", "LLMError", "PreferenceChanges", "ToolCall",
           "ValidationError", "add_turns", "build_prompt", "decide", "parse_changes"]
