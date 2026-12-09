"""Seniority level and minimum years of experience from a job's title and description.

Title rules, first match wins:
  1. intern      intern, internship, trainee, apprentice, co-op  ("Senior Intern" is an intern)
  2. staff_plus  staff, principal, distinguished, fellow, architect, director, head of, VP, chief
                 ("Associate Director" is staff_plus, not entry)
  3. senior      senior, sr, lead
  4. numbered    "Engineer I/1" -> entry, "II/2" -> mid, "III/3", "IV/4" -> senior, "V/5" -> staff_plus
                 (also SDE-1, SDE-III, Analyst II, ...)
  5. mid         "Associate Manager" (one step below manager, not an entry role)
  6. entry       junior, jr, graduate, new grad, entry level, associate, fresher, early career
  7. senior      manager  (weak: "Associate Product Manager" stays entry via rule 6)
  8. mid         mid-level, intermediate
If the title says nothing, fall back to the years of experience asked for in the description.
A job asking for 3+ years is never intern or entry, whatever the title says: the years decide
(3-4 mid, 5-9 senior, 10+ staff_plus), e.g. "Associate Commercial Counsel" with 4+ years is mid.
"""

from __future__ import annotations

import re

LEVELS = ("intern", "entry", "mid", "senior", "staff_plus", "unknown")
MAX_YEARS = 20  # larger numbers are company history, not requirements
JUNIOR_MAX_YEARS = 2  # intern/entry jobs asking for more years are re-levelled by the years

_INTERN = re.compile(r"\b(intern|interns|internship|trainee|apprentice(ship)?|co-?op)\b", re.I)
_STAFF = re.compile(
    r"\b(staff|principal|distinguished|fellow|architect|director|head of|vp|vice president|chief)\b",
    re.I,
)
_SENIOR = re.compile(r"\b(senior|sr|lead)\b", re.I)
_NUMBERED = re.compile(
    r"\b(?:engineer|developer|sde|swe|sdet|scientist|analyst|programmer)\s*[-–]?\s*(iii|ii|iv|v|i|[1-5])\b(?![./])",
    re.I,
)
_ENTRY = re.compile(
    r"\b(junior|jr|graduate|new grad|grad|entry[- ]level|associate|fresher|early[- ]career|university)\b",
    re.I,
)
_MANAGER = re.compile(r"\bmanager\b", re.I)
_ASSOCIATE_MANAGER = re.compile(r"\bassociate[\s,-]+manager\b", re.I)
_MID = re.compile(r"\b(mid[- ]level|mid[- ]senior|intermediate)\b", re.I)

_NUMBER_LEVEL = {"i": "entry", "1": "entry", "ii": "mid", "2": "mid", "iii": "senior", "3": "senior",
                 "iv": "senior", "4": "senior", "v": "staff_plus", "5": "staff_plus"}

# "5+ years", "3-5 years", "3 to 5 yrs", "at least 4 years", "minimum of 2 years"
_YEARS = re.compile(
    r"(?<![\d.])(\d{1,2})\s*(?:\+|plus)?\s*(?:(?:-|–|to)\s*\d{1,2}\s*\+?\s*)?(?:years?|yrs?)\b",
    re.I,
)
_EXPERIENCE = re.compile(r"\b(experience|exp|experienced)\b", re.I)
_SENTENCE_SPLIT = re.compile(r"(?<=[.;])\s+|\n")


def seniority_from_title(title: str | None) -> str:
    if not title:
        return "unknown"
    if _INTERN.search(title):
        return "intern"
    if _STAFF.search(title):
        return "staff_plus"
    if _SENIOR.search(title):
        return "senior"
    numbered = _NUMBERED.search(title)
    if numbered:
        return _NUMBER_LEVEL[numbered.group(1).lower()]
    if _ASSOCIATE_MANAGER.search(title):
        return "mid"
    if _ENTRY.search(title):
        return "entry"
    if _MANAGER.search(title):
        return "senior"
    if _MID.search(title):
        return "mid"
    return "unknown"


def min_years_from_text(text: str | None) -> int | None:
    """Largest lower bound of "N years ... experience" asked for (the binding requirement)."""
    best: int | None = None
    for sentence in _SENTENCE_SPLIT.split(text or ""):
        if not _EXPERIENCE.search(sentence):
            continue
        for match in _YEARS.finditer(sentence):
            years = int(match.group(1))
            if years <= MAX_YEARS and (best is None or years > best):
                best = years
    return best


def level_from_years(years: int) -> str:
    if years <= 1:
        return "entry"
    if years <= 4:
        return "mid"
    if years <= 9:
        return "senior"
    return "staff_plus"


def classify(title: str | None, description: str | None) -> tuple[str, int | None]:
    """(seniority level, min years of experience or None)."""
    years = min_years_from_text(description)
    level = seniority_from_title(title)
    if years is not None and (level == "unknown" or (level in ("intern", "entry") and years > JUNIOR_MAX_YEARS)):
        level = level_from_years(years)
    return level, years
