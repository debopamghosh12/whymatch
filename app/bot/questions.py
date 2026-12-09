"""The 5 onboarding questions, also used by /edit to change one field.

Each question turns an answer (typed text, or a button value) into updates for a
profile dict. Pure functions: no DB, no Telegram.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.ingest.geo import lookup_place, normalize_country_value
from app.ingest.job_function import job_function
from app.profile import Profile

DEFAULT_FUNCTIONS = ["engineering", "data_ml"]
_SPLIT = re.compile(r"\s*[,;\n]\s*")  # not "/" or "and": "CI/CD", "Data structures and algorithms"


class AnswerError(ValueError):
    """Shown to the user as is; they answer again."""


@dataclass(frozen=True)
class Question:
    key: str
    label: str  # field name on /edit
    prompt: str  # Telegram HTML
    options: tuple[tuple[str, str], ...] = ()  # (button text, value)


QUESTIONS: tuple[Question, ...] = (
    Question("roles", "Target role", "1/5 What role are you looking for?\n"
             "e.g. <i>Backend developer</i> or <i>Data scientist, ML engineer</i>"),
    Question("skills", "Skills", "2/5 Your top skills, comma-separated.\n"
             "e.g. <i>Python, FastAPI, React, SQL</i>"),
    Question("years", "Experience", "3/5 Years of work experience (internships count as 0)?",
             (("0 (student / fresher)", "0"), ("1-2", "1"), ("3-5", "3"), ("6+", "6"))),
    Question("locations", "Locations", "4/5 Where can you work? Tap one, or type countries/cities "
             "(add <i>remote</i> if remote jobs are fine, <i>remote only</i> for no onsite).",
             (("India", "IN"), ("India + remote", "IN,remote"), ("Remote only", "IN,remote only"))),
    Question("dealbreakers", "Dealbreakers", "5/5 Anything you won't accept? Comma-separated, e.g. "
             "<i>night shift, unpaid, company:Acme</i>.", (("None", "none"),)),
)
BY_KEY = {q.key: q for q in QUESTIONS}


def split_list(text: str) -> list[str]:
    return [part.strip(" .") for part in _SPLIT.split(text or "") if part.strip(" .")]


def seniority_for(years: float, student: bool = False) -> list[str]:
    if student or years < 1:
        return ["intern", "entry"]
    if years < 3:
        return ["entry", "mid"]
    if years < 6:
        return ["mid", "senior"]
    return ["senior", "staff_plus"]


def functions_for(roles: list[str]) -> list[str]:
    found = []
    for role in roles:
        f = job_function(role)
        if f != "other" and f not in found:
            found.append(f)
    return found or list(DEFAULT_FUNCTIONS)


def parse_country(token: str) -> str | None:
    return lookup_place(token) or normalize_country_value(token)


def answer(key: str, text: str) -> dict[str, Any]:
    """Profile-dict updates for an answer to question `key`; AnswerError if unusable."""
    text = (text or "").strip()
    if key == "roles":
        roles = split_list(text)[:5]
        if not roles:
            raise AnswerError("Please name at least one role, e.g. <i>Backend developer</i>.")
        return {"target_roles": roles, "functions": functions_for(roles)}
    if key == "skills":
        skills = split_list(text)[:20]
        if not skills:
            raise AnswerError("Please list a few skills, e.g. <i>Python, SQL</i>.")
        return {"skills": skills}
    if key == "years":
        match = re.search(r"\d+(?:\.\d+)?", text)
        if not match or float(match.group()) > 50:
            raise AnswerError("Please send a number of years, e.g. <i>2</i>, or tap a button.")
        years = float(match.group())
        return {"years_exp": years, "seniority": seniority_for(years)}
    if key == "locations":
        countries: list[str] = []
        remote_ok = remote_only = False
        unknown = []
        for token in split_list(text):
            low = token.lower()
            if low in ("remote only", "only remote", "fully remote"):
                remote_ok = remote_only = True
            elif low in ("remote", "wfh"):
                remote_ok = True
            elif low in ("anywhere", "any"):
                continue
            elif (code := parse_country(token)) is not None:
                if code not in countries:
                    countries.append(code)
            else:
                unknown.append(token)
        if unknown:
            raise AnswerError(f"I don't know where <i>{', '.join(unknown)}</i> is. "
                              "Try a country or a big city, e.g. <i>India, Germany, remote</i>.")
        if not countries and not remote_ok:
            raise AnswerError("Please name a country or city, or say <i>remote</i>.")
        return {"countries": countries, "remote_ok": remote_ok, "remote_only": remote_only}
    if key == "dealbreakers":
        if text.lower() in ("none", "no", "nothing", "-", "n/a"):
            return {"dealbreakers": []}
        return {"dealbreakers": split_list(text)[:20]}
    raise KeyError(key)


def build_profile(draft: dict[str, Any]) -> Profile:
    """A finished draft -> Profile (raises pydantic ValidationError if incomplete)."""
    data = {k: v for k, v in draft.items() if v is not None}  # e.g. remote_ok not answered yet
    data.setdefault("functions", functions_for(data.get("target_roles", [])))
    data.setdefault("seniority", seniority_for(float(data.get("years_exp", 0))))
    return Profile.model_validate(data)
