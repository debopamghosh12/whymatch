"""Turn a user query into the strings each retrieval arm actually searches with.

1. Words that an active filter already enforces are removed from both arms:
   places in the requested countries ("india", "bengaluru") when `countries` is set,
   "remote"/"wfh" when remote_ok/remote_only is set, and seniority words ("intern",
   "junior", "new grad") when a seniority filter is set. Left in, they dominate
   matching: "intern india" matched recruiting internships, and "remote" pulled in
   any remote job because the embedded text starts with the job's location.
   Words that always carry no signal ("jobs", "role", "opening") are removed too.
   If nothing is left, the original query is used.

2. Full-text: plain queries become "a or b or c" (a job need not contain every
   word). Known phrases are quoted, so "machine learning" does not match
   "Learning & Development". Generic role words ("engineer", "developer") still
   count for rank but cannot qualify a job on their own: a job must contain at
   least one specific word. Queries using web-search syntax (quotes, -word, or)
   pass through unchanged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from app.ingest.geo import lookup_place

if TYPE_CHECKING:
    from app.retrieval.hybrid import SearchFilters

_OPERATORS = re.compile(r'["]|(?:^|\s)-\S|\bor\b', re.I)
_TOKEN = re.compile(r"[\w+#][\w+#.]*(?<!\.)")

REMOTE_PHRASES = ("work from home", "work from anywhere", "fully remote", "remote first", "remote-first",
                  "remote", "wfh", "anywhere")
SENIORITY_PHRASES = ("new grad", "new graduate", "fresh graduate", "entry level", "entry-level",
                     "early career", "mid level", "mid-level", "internships", "internship", "interns",
                     "intern", "trainee", "freshers", "fresher", "graduate", "junior", "jr", "senior",
                     "sr", "staff", "principal")
NOISE_WORDS = {"job", "jobs", "role", "roles", "position", "positions", "opening", "openings",
               "vacancy", "vacancies", "hiring", "career", "careers", "opportunity", "opportunities",
               "in", "at", "near", "based", "for", "a", "an", "the", "and", "with"}
GENERIC_WORDS = {"engineer", "engineers", "engineering", "developer", "developers", "development",
                 "dev", "software", "programmer", "work", "team", "experience", "specialist"}
PHRASES = ("machine learning", "deep learning", "computer vision", "data science", "data scientist",
           "data engineer", "data engineering", "data analyst", "full stack", "front end", "back end",
           "react native", "product manager", "product designer", "site reliability",
           "distributed systems", "natural language processing", "large language models",
           "spring boot", "ruby on rails", "node js", "next js", "test automation")


@dataclass(frozen=True)
class PreparedQuery:
    original: str
    semantic: str  # embedded for the vector arm
    text_all: str  # websearch_to_tsquery input used for ranking
    text_required: str  # websearch_to_tsquery input a job must match
    removed: list[str] = field(default_factory=list)


def _strip_phrases(text: str, phrases: tuple[str, ...], removed: list[str]) -> str:
    for phrase in sorted(phrases, key=len, reverse=True):
        pattern = re.compile(r"(?<![\w-])" + re.escape(phrase) + r"(?![\w-])", re.I)
        if pattern.search(text):
            removed.append(phrase)
            text = pattern.sub(" ", text)
    return text


def _strip_places(text: str, countries: set[str], removed: list[str]) -> str:
    words = text.split()
    out: list[str] = []
    i = 0
    while i < len(words):
        for n in (3, 2, 1):  # longest place name first ("new delhi")
            chunk = " ".join(words[i:i + n]).strip(",.;()")
            if i + n <= len(words) and chunk and lookup_place(chunk) in countries:
                removed.append(chunk)
                i += n
                break
        else:
            out.append(words[i])
            i += 1
    return " ".join(out)


def _clean(query: str, filters: SearchFilters | None, removed: list[str]) -> str:
    text = query
    if filters is not None:
        if filters.countries:
            text = _strip_places(text, {c.upper() for c in filters.countries}, removed)
        if filters.remote_ok or filters.remote_only:
            text = _strip_phrases(text, REMOTE_PHRASES, removed)
        if filters.seniority:
            text = _strip_phrases(text, SENIORITY_PHRASES, removed)
    kept = []
    for word in text.split():
        if word.lower().strip(",.;()") in NOISE_WORDS:
            removed.append(word)
        else:
            kept.append(word)
    return " ".join(kept)


def _text_terms(query: str) -> tuple[list[str], list[str]]:
    """(all terms, specific terms); phrases are returned quoted."""
    lowered = " ".join(_TOKEN.findall(query.lower()))
    terms: list[str] = []
    for phrase in sorted(PHRASES, key=len, reverse=True):
        pattern = re.compile(r"(?<![\w-])" + re.escape(phrase) + r"(?![\w-])")
        if pattern.search(lowered):
            terms.append(f'"{phrase}"')
            lowered = pattern.sub(" ", lowered)
    terms += [w for w in lowered.split() if w not in {"or", "and"}]
    terms = list(dict.fromkeys(terms))
    specific = [t for t in terms if t.strip('"') not in GENERIC_WORDS]
    return terms, specific


def text_query(query: str) -> str:
    """websearch_to_tsquery input ranking on every term (see module docstring)."""
    if _OPERATORS.search(query):
        return query
    return " or ".join(_text_terms(query)[0])


def prepare_query(query: str, filters: SearchFilters | None = None) -> PreparedQuery:
    removed: list[str] = []
    cleaned = _clean(query, filters, removed).strip() or query.strip()
    if cleaned == query.strip():
        removed = []
    if _OPERATORS.search(cleaned):
        return PreparedQuery(query, cleaned, cleaned, cleaned, removed)
    terms, specific = _text_terms(cleaned)
    text_all = " or ".join(terms)
    return PreparedQuery(query, cleaned, text_all, " or ".join(specific) or text_all, removed)
