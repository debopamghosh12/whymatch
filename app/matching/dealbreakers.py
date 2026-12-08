"""Keyword dealbreakers, applied after retrieval and before the LLM.

Rule forms (case-insensitive, whole words):
  "night shift"     the phrase in the title or any description line
  "title:sales"     the phrase in the title only
  "company:Acme"    that company (also excluded in SQL by Profile.search_filters)

A description line that negates the phrase ("no night shifts", "not required to
relocate") does not count.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_NEGATION = re.compile(r"\b(no|not|never|without|don't|do not|won't|isn't|aren't|non)\b", re.I)


@dataclass(frozen=True)
class DealbreakerHit:
    rule: str
    evidence: str


def _phrase(text: str) -> re.Pattern[str]:
    words = [re.escape(w) for w in text.split()]
    # allow simple plurals / hyphen-or-space between words
    return re.compile(r"(?<![\w-])" + r"[\s-]+".join(words) + r"s?(?![\w-])", re.I)


def find_dealbreaker(rules: list[str], *, title: str, company: str, description: str) -> DealbreakerHit | None:
    for rule in rules:
        kind, sep, value = rule.partition(":")
        kind = kind.strip().lower()
        if sep and kind == "company":
            if value.strip() and company.strip().lower() == value.strip().lower():
                return DealbreakerHit(rule, company)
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
