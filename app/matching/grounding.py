"""Grounding: every quoted line must come from the job description.

The LLM's quote is compared to the description line by line, on normalised words
(NFKC, case-folded, curly quotes/dashes made plain, punctuation stripped). A quote
passes if some window of words in one line equals it ("exact") or is at least
FUZZY_MIN similar ("fuzzy", for a dropped comma or a typo). The kept reason's
quote is replaced by the source text itself, so what we show is verbatim.

Rejected: quotes not found, shorter than MIN_QUOTE_WORDS (too thin to be
evidence), repeats of a quote already used for the same job, and quotes of
boilerplate that says nothing about the work: location/office/work-mode lines,
benefits and perks, company background, equal-opportunity text (BOILERPLATE),
and section headings (is_heading: ends with ':', or a short line with no verb).
With require_profile_match (rerank_v2+), a reason must name the profile item it uses.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher

FUZZY_MIN = 0.9
MIN_QUOTE_WORDS = 3

# Lines that are true but are not evidence of fit (they belong in concerns, if anywhere).
BOILERPLATE = re.compile(
    r"|".join([
        # location / office / work mode
        r"^\s*(job |work |office )?location\b", r"\boffice\b(?!-)", r"\bon-?site\b", r"\bin-office\b",
        # "hybrid" only as a work mode, not "hybrid patterns" / "hybrid cloud"
        r"^\W*hybrid\b", r"\bhybrid (role|work|working|mode|model|set-?up|position|schedule|arrangement|in|from)\b",
        r"\b(is|a|this|be) hybrid\b", r"\bhybrid\W*$", r"\bwork from (home|office|anywhere)\b", r"\brelocat", r"\bbased (in|out of)\b",
        # benefits / perks / pay
        r"\bbenefits?\b", r"\binsurance\b", r"\bpaid (time off|leave)\b", r"\bpto\b",
        r"\b(parental|maternity|paternity) leave\b", r"\bwellness\b", r"\bperks?\b", r"\b401\(?k",
        r"\besops?\b", r"\bstock options?\b", r"\bcompetitive (salary|pay|compensation)",
        r"\blearning budget\b", r"\bfree (lunch|meals|food)\b",
        # company background
        r"\bfounded (in|by)\b", r"\bbacked by\b", r"\bheadquartered\b", r"\bseries [a-e]\b",
        r"\bis a leading\b", r"\bour mission\b", r"\bunicorn\b", r"\btrusted by\b",
        # equal opportunity
        r"\bequal (employment )?opportunit", r"\bwithout regard to\b", r"\bregardless of\b",
        r"\bdiscriminat", r"\baffirmative action\b", r"\breasonable accommodation",
    ]),
    re.I,
)

# Section headings ("What You'll Own:", "About the role") are not evidence.
HEADING_MAX_WORDS = 6  # a line shorter than this with no verb is a heading
_VERBS = frozenset("""
    am is are was were be been being has have had do does did will would can could should must may might
    shall own build builds write writes design designs develop develops work works lead leads use uses
    create creates manage manages run runs ship ships drive drives deliver delivers make makes help helps
    join joins collaborate collaborates partner partners support supports maintain maintains improve
    improves implement implements solve solves learn learns know knows need needs want wants define
    defines scale scales test tests deploy deploys debug debugs analyse analyze analyses analyzes code
    codes architect contribute contributes mentor mentors operate operates monitor monitors automate
    automates research researches prototype prototypes explore explores report reports review reviews
    ll re ve
""".split())
_HAS_DIGIT = re.compile(r"\d")


def is_heading(line: str) -> bool:
    """A section heading: ends with ':' or is a short line with no verb.

    Short lines with a digit ("3+ years of Java") or a comma list ("Python, Go, Kafka")
    are requirements, not headings.
    """
    text = _BULLET.sub("", line or "").strip()
    if text.endswith(":"):
        return True
    words = [w for w in (normalize_word(x) for x in re.split(r"[\s'’]+", text)) if w]
    if len(words) >= HEADING_MAX_WORDS or _HAS_DIGIT.search(text) or "," in text:
        return False
    return not any(w in _VERBS or (len(w) > 4 and w.endswith(("ing", "ed"))) for w in words)


_TRANSLATE = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                            "–": "-", "—": "-", "−": "-", " ": " "})
_PUNCT = re.compile(r"[^\w+#]+")  # keep c++ / c#
_BULLET = re.compile(r"^\s*(?:[-*•●▪]|\d+[.)])\s+")


def normalize_word(word: str) -> str:
    word = unicodedata.normalize("NFKC", word).translate(_TRANSLATE).casefold()
    return _PUNCT.sub("", word)


def normalize_text(text: str) -> str:
    return " ".join(w for w in (normalize_word(x) for x in text.split()) if w)


@dataclass(frozen=True)
class QuoteCheck:
    ok: bool
    method: str  # "exact" | "fuzzy" | "not_found" | "too_short"
    similarity: float
    source: str | None  # the matching span of the description, verbatim
    line: str | None = None  # the whole description line the span is in


@dataclass
class _Line:
    words: list[str]  # original words (bullet marker removed)
    norm: list[str]  # normalised, aligned with words ('' for pure punctuation)


class JobText:
    """A description prepared once, then checked against many quotes."""

    def __init__(self, description: str) -> None:
        self.lines: list[_Line] = []
        for raw in (description or "").splitlines():
            words = _BULLET.sub("", raw).split()
            if words:
                self.lines.append(_Line(words, [normalize_word(w) for w in words]))

    def check(self, quote: str) -> QuoteCheck:
        q_words = [w for w in (normalize_word(x) for x in _BULLET.sub("", quote or "").split()) if w]
        if len(q_words) < MIN_QUOTE_WORDS:
            return QuoteCheck(False, "too_short", 0.0, None)
        target = " ".join(q_words)
        n = len(q_words)
        # exact pass first (cheap), then fuzzy
        for line in self.lines:
            idx = [i for i, w in enumerate(line.norm) if w]
            kept = [line.norm[i] for i in idx]
            for start in range(len(kept) - n + 1):
                if kept[start:start + n] == q_words:
                    return QuoteCheck(True, "exact", 1.0, _span(line, idx, start, n), " ".join(line.words))
        matcher = SequenceMatcher(None, autojunk=False)
        matcher.set_seq2(target)  # difflib caches analysis of seq2
        max_len_gap = len(target) * (1 - FUZZY_MIN) * 2
        best = (0.0, None, None)
        for line in self.lines:
            idx = [i for i, w in enumerate(line.norm) if w]  # positions of real words
            kept = [line.norm[i] for i in idx]
            for size in (n, n - 1, n + 1, n - 2, n + 2):
                if size < 1 or size > len(kept):
                    continue
                for start in range(len(kept) - size + 1):
                    cand = " ".join(kept[start:start + size])
                    if abs(len(cand) - len(target)) > max_len_gap:
                        continue
                    matcher.set_seq1(cand)
                    if matcher.real_quick_ratio() < FUZZY_MIN or matcher.quick_ratio() < FUZZY_MIN:
                        continue
                    ratio = matcher.ratio()
                    if ratio > best[0]:
                        best = (ratio, _span(line, idx, start, size), " ".join(line.words))
        if best[0] >= FUZZY_MIN:
            return QuoteCheck(True, "fuzzy", round(best[0], 3), best[1], best[2])
        return QuoteCheck(False, "not_found", round(best[0], 3), None)


def _span(line: _Line, idx: list[int], start: int, size: int) -> str:
    first, last = idx[start], idx[start + size - 1]
    return " ".join(line.words[first:last + 1])


@dataclass
class GroundingStats:
    proposed: int = 0
    kept_exact: int = 0
    kept_fuzzy: int = 0
    dropped_not_found: int = 0
    dropped_too_short: int = 0
    dropped_duplicate: int = 0
    dropped_over_limit: int = 0  # grounded, but beyond the 3 reasons we show
    dropped_boilerplate: int = 0  # found, but a location/benefits/company/EEO line
    dropped_no_profile_match: int = 0  # rerank_v2+: reason names no profile item
    dropped_heading: int = 0  # found, but a section heading ("What You'll Own:")
    jobs_reasked: int = 0
    jobs_recovered: int = 0  # re-ask brought the job to >= 2 grounded reasons
    examples_dropped: list[str] = field(default_factory=list)

    @property
    def kept(self) -> int:
        return self.kept_exact + self.kept_fuzzy

    @property
    def dropped(self) -> int:
        return (self.dropped_not_found + self.dropped_too_short + self.dropped_duplicate
                + self.dropped_over_limit + self.dropped_boilerplate + self.dropped_no_profile_match + self.dropped_heading)

    def add(self, other: GroundingStats) -> None:
        for name in ("proposed", "kept_exact", "kept_fuzzy", "dropped_not_found", "dropped_too_short",
                     "dropped_duplicate", "dropped_over_limit", "dropped_boilerplate",
                     "dropped_no_profile_match", "dropped_heading", "jobs_reasked", "jobs_recovered"):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        self.examples_dropped = (self.examples_dropped + other.examples_dropped)[:10]

    def as_dict(self) -> dict:
        return {
            "proposed": self.proposed, "kept": self.kept, "kept_exact": self.kept_exact,
            "kept_fuzzy": self.kept_fuzzy, "dropped": self.dropped,
            "dropped_not_found": self.dropped_not_found, "dropped_too_short": self.dropped_too_short,
            "dropped_duplicate": self.dropped_duplicate, "dropped_over_limit": self.dropped_over_limit,
            "dropped_boilerplate": self.dropped_boilerplate,
            "dropped_no_profile_match": self.dropped_no_profile_match,
            "dropped_heading": self.dropped_heading,
            "jobs_reasked": self.jobs_reasked, "jobs_recovered": self.jobs_recovered,
            "kept_rate": round(self.kept / self.proposed, 3) if self.proposed else None,
            "examples_dropped": self.examples_dropped,
        }


@dataclass(frozen=True)
class GroundedReason:
    claim: str
    quote: str  # verbatim from the description
    match: str  # "exact" | "fuzzy"
    similarity: float
    profile_match: str | None = None


MAX_REASONS = 3


def ground_reasons(description: str | JobText, reasons, stats: GroundingStats | None = None, *,
                   require_profile_match: bool = False) -> tuple[list[GroundedReason], GroundingStats]:
    """Keep reasons whose quote is in the description (at most MAX_REASONS)."""
    text = description if isinstance(description, JobText) else JobText(description)
    stats = stats if stats is not None else GroundingStats()
    kept: list[GroundedReason] = []
    seen: set[str] = set()
    for reason in reasons:
        stats.proposed += 1
        profile_match = (getattr(reason, "profile_match", None) or "").strip() or None
        if require_profile_match and not profile_match:
            stats.dropped_no_profile_match += 1
            continue
        check = text.check(reason.quote)
        if not check.ok:
            if check.method == "too_short":
                stats.dropped_too_short += 1
            else:
                stats.dropped_not_found += 1
            stats.examples_dropped = (stats.examples_dropped + [f"{check.method}: {reason.quote[:120]}"])[:10]
            continue
        if BOILERPLATE.search(check.source or ""):
            stats.dropped_boilerplate += 1
            stats.examples_dropped = (stats.examples_dropped + [f"boilerplate: {check.source[:120]}"])[:10]
            continue
        if (check.source or "").rstrip().endswith(":") or is_heading(check.line or ""):
            stats.dropped_heading += 1
            stats.examples_dropped = (stats.examples_dropped + [f"heading: {check.source[:120]}"])[:10]
            continue
        key = normalize_text(check.source or "")
        if key in seen:
            stats.dropped_duplicate += 1
            continue
        if len(kept) >= MAX_REASONS:
            stats.dropped_over_limit += 1
            continue
        seen.add(key)
        if check.method == "exact":
            stats.kept_exact += 1
        else:
            stats.kept_fuzzy += 1
        kept.append(GroundedReason(reason.claim.strip(), check.source or reason.quote, check.method,
                                   check.similarity, profile_match))
    return kept, stats
