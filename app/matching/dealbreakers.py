"""Keyword dealbreakers, applied after retrieval and before the LLM.

Rule forms (case-insensitive, whole words):
  "night shift"     the phrase in the title or any description line
  "title:sales"     the phrase in the title only
  "company:Acme"    that company (also excluded in SQL by Profile.search_filters);
                    compared loosely ("company:hevodata" = "Hevo Data")
  "city:Pune"       jobs only in that place; a remote job, or one also offered
                    elsewhere ("Pune / Bengaluru"), is kept

A description line that negates the phrase ("no night shifts", "not required to
relocate") does not count.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.ingest.companies import squash

_NEGATION = re.compile(r"\b(no|not|never|without|don't|do not|won't|isn't|aren't|non)\b", re.I)


@dataclass(frozen=True)
class DealbreakerHit:
    rule: str
    evidence: str


def _phrase(text: str) -> re.Pattern[str]:
    words = [re.escape(w) for w in text.split()]
    # allow simple plurals / hyphen-or-space between words
    return re.compile(r"(?<![\w-])" + r"[\s-]+".join(words) + r"s?(?![\w-])", re.I)


LOCATION_KINDS = ("city", "location", "place")


def describe_dealbreaker(rule: str) -> str:
    """Plain words for a rule: "city:Pune" -> "Not in Pune", "night shift" -> "No night shift"."""
    kind, sep, value = rule.partition(":")
    kind, value = kind.strip().lower(), value.strip()
    if sep and value:
        if kind == "company":
            return f"Not at {value}"
        if kind in LOCATION_KINDS:
            return f"Not in {value}"
        if kind == "title":
            return f"No “{value}” in the job title"
    phrase = rule.strip()
    if re.match(r"(?i)^(no|not|never|avoid)\b", phrase):
        return phrase[0].upper() + phrase[1:]
    return f"No {phrase}"


def find_dealbreaker(rules: list[str], *, title: str, company: str, description: str,
                     location: str | None = None, is_remote: bool = False) -> DealbreakerHit | None:
    for rule in rules:
        kind, sep, value = rule.partition(":")
        kind = kind.strip().lower()
        if sep and kind == "company":
            if squash(value) and squash(company) == squash(value):
                return DealbreakerHit(rule, company)
            continue
        if sep and kind in LOCATION_KINDS:
            places = [p for p in re.split(r"\s*/\s*", location or "") if p.strip()]
            pattern = _phrase(value.strip()) if value.strip() else None
            if pattern and places and not is_remote and all(pattern.search(p) for p in places):
                return DealbreakerHit(rule, location or "")
            continue
        if sep and kind == "title":
            if value.strip() and _phrase(value.strip()).search(title or ""):
                return DealbreakerHit(rule, title)
            continue
        pattern = _phrase(rule.strip())
        if pattern.search(title or ""):
            return DealbreakerHit(rule, title)
        for line in (description or "").splitlines():
            if pattern.search(line) and not _NEGATION.search(line):
                return DealbreakerHit(rule, line.strip()[:200])
    return None
