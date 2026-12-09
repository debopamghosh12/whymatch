"""What the re-ranker sees of a job description: the useful part, within a token budget.

Sections whose heading is about the company, benefits, perks, compensation or equal
opportunity are dropped, as are single boilerplate lines (grounding.BOILERPLATE).
Requirement / responsibility lines go in first, up to the budget (~4 characters per
token); other lines (role intro, headings) only top up a text shorter than half of it. The original line order is kept, so quotes stay
copyable. Grounding still checks quotes against the full description.
"""

from __future__ import annotations

import re

from app.matching.grounding import BOILERPLATE, is_heading

MAX_JOB_TOKENS = 800
CHARS_PER_TOKEN = 4

_SKIP_SECTION = re.compile(
    r"\b(about (us|the company|[a-z]+$)|who we are|our (story|mission|values|culture|team)|why (join|work)"
    r"|life at|benefits|perks|what we offer|we offer|compensation|salary|pay range|equal (employment )?opportunit"
    r"|eeo|diversity|inclusion|accommodation|privacy|how to apply|hiring process|interview process)\b",
    re.I,
)
_KEEP_SECTION = re.compile(
    r"\b(responsibilit|requirement|qualification|what you('ll| will)|you will|you'll|skills|experience"
    r"|must[- ]have|nice[- ]to[- ]have|preferred|bonus|about the role|the role|role overview|what we're looking"
    r"|what we are looking|who you are|you have|you bring|day[- ]to[- ]day|in this role|the job|job description"
    r"|key (areas|duties)|duties|tech stack|stack)",
    re.I,
)
_REQUIREMENT_LINE = re.compile(
    r"\b(experience|proficien|knowledge|familiar|skills?|years?|degree|understanding|ability|expert"
    r"|build|design|develop|own|implement|write|work (with|on|closely)|collaborate|maintain|debug|deploy|ship"
    r"|python|java|go|sql|react|aws|kubernetes|api)\b",
    re.I,
)
# Who may apply (v5 keeps these wherever they are, so the LLM can flag a mismatch as a concern)
_ELIGIBILITY = re.compile(
    r"\b(graduat\w*|enrolled|pursuing|working towards|currently (a |an )?(student|studying)|bachelor['’]?s"
    r"|master['’]?s|ph\.?\s?d|mba|undergraduate|degree program|class of 20\d\d|final[- ]year|penultimate"
    r"|eligib\w*)\b",
    re.I,
)
_BULLET = re.compile(r"^\s*(?:[-*•●▪]|\d+[.)])\s+")


def focus_description(text: str, max_tokens: int = MAX_JOB_TOKENS, keep_eligibility: bool = False) -> str:
    budget = max_tokens * CHARS_PER_TOKEN
    # (position, line, priority): -1 = who may apply (keep_eligibility), 0 = requirement, 1 = other
    lines: list[tuple[int, str, int]] = []
    section = "intro"  # intro | keep | skip | other
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        if _section_heading(line):
            if _SKIP_SECTION.search(line) and not _KEEP_SECTION.search(line):
                section = "skip"
                continue
            section = "keep" if _KEEP_SECTION.search(line) else "other"
            lines.append((len(lines), line, 1))  # headings: context, not evidence
            continue
        eligibility = keep_eligibility and bool(_ELIGIBILITY.search(line))
        if (section == "skip" and not eligibility) or BOILERPLATE.search(line):
            continue
        requirement = section == "keep" or bool(_BULLET.match(line) and _REQUIREMENT_LINE.search(line))
        lines.append((len(lines), line, -1 if eligibility else 0 if requirement else 1))

    chosen: list[tuple[int, str]] = []
    used = 0
    for priority in (-1, 0, 1):
        limit = budget if priority < 1 else budget // 2  # other lines only top up a short text
        for pos, line, p in lines:
            if p != priority:
                continue
            cost = len(line) + 1
            if used + cost > limit:
                continue
            chosen.append((pos, line))
            used += cost
    if not any(not _section_heading(line) for _, line in chosen):
        body = [(pos, line) for pos, line, _ in lines if not _section_heading(line)]
        if body:  # only over-long lines: cut the first rather than send nothing
            chosen = [(body[0][0], body[0][1][:budget])]
    # drop headings left with nothing under them
    chosen.sort()
    out = []
    for i, (_, line) in enumerate(chosen):
        nxt = chosen[i + 1][1] if i + 1 < len(chosen) else None
        if _section_heading(line) and (nxt is None or _section_heading(nxt)):
            continue
        out.append(line)
    return "\n".join(out)


def _section_heading(line: str) -> bool:
    """A line that opens a section: not a bullet, and ends with ':' or names a known section.
    (A short bullet like "- Kubernetes" is a requirement, not a heading.)"""
    if _BULLET.match(line) or len(line) > 80 or not is_heading(line):
        return False
    return line.endswith(":") or bool(_SKIP_SECTION.search(line) or _KEEP_SECTION.search(line))
