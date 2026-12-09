"""Resume PDF -> text -> Profile draft (one LLM call).

Emails, phone numbers and links are removed before the text is sent to the LLM or
stored: they are not needed for matching.
"""

from __future__ import annotations

import io
import re
from string import Template
from typing import Any

from pydantic import BaseModel, Field

from app.llm.base import LLMClient
from app.bot.questions import functions_for, parse_country, seniority_for
from app.matching.engine import PROMPTS_DIR

PROMPT_VERSION = "resume_extract_v2"  # v2: remote_ok null when not stated
MAX_PDF_BYTES = 5 * 1024 * 1024
MAX_PAGES = 10
MAX_RESUME_CHARS = 8000  # ~2k tokens: enough for a 2-page resume

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(r"\b(?:https?://|www\.)\S+|\b(?:linkedin|github)\.com/\S*", re.I)
_PHONE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{8,}\d(?!\w)")


class ResumeError(Exception):
    """Shown to the user (e.g. not a PDF, no text in it)."""


class ResumeExtract(BaseModel):
    target_roles: list[str] = Field(default_factory=list, max_length=10)
    skills: list[str] = Field(default_factory=list, max_length=40)
    years_exp: float = Field(default=0, ge=0, le=50)
    student: bool = False
    countries: list[str] = Field(default_factory=list, max_length=20)
    remote_ok: bool | None = None  # None: the resume doesn't say; the bot asks


def pdf_to_text(data: bytes) -> str:
    from pypdf import PdfReader  # imported here: only the bot needs it
    from pypdf.errors import PdfReadError

    if len(data) > MAX_PDF_BYTES:
        raise ResumeError("That file is over 5 MB. Please send a smaller PDF.")
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages[:MAX_PAGES]]
    except (PdfReadError, ValueError, KeyError) as exc:
        raise ResumeError("I couldn't open that PDF. Is it a normal (not password-protected) PDF?") from exc
    return "\n".join(pages)


def redact(text: str) -> str:
    text = _EMAIL.sub("[email]", text)
    text = _URL.sub("[link]", text)
    return _PHONE.sub("[phone]", text)


def clean_resume(text: str) -> str:
    lines = [" ".join(line.split()) for line in (text or "").splitlines()]
    return redact("\n".join(line for line in lines if line))[:MAX_RESUME_CHARS]


def extract_profile(llm: LLMClient, resume_text: str) -> dict[str, Any]:
    """A profile draft (dict for app.profile.Profile) from cleaned resume text."""
    if len(resume_text.split()) < 30:
        raise ResumeError("I couldn't find much text in that PDF (is it a scanned image?). "
                          "Try another file, or answer 5 quick questions instead.")
    template = Template((PROMPTS_DIR / f"{PROMPT_VERSION}.txt").read_text(encoding="utf-8"))
    got = llm.generate_json(template.substitute(resume=resume_text), ResumeExtract)
    roles = [r.strip() for r in got.target_roles if r.strip()][:3] or ["Software engineer"]
    countries = []
    for c in got.countries:
        code = parse_country(c)
        if code and code not in countries:
            countries.append(code)
    return {
        "target_roles": roles,
        "skills": [s.strip() for s in got.skills if s.strip()][:12],
        "years_exp": got.years_exp,
        "seniority": seniority_for(got.years_exp, student=got.student),
        "functions": functions_for(roles),
        "countries": countries,
        "remote_ok": got.remote_ok,
    }
