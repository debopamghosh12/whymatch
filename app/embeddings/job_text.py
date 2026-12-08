"""The exact text we embed for a job. One function, so evals can compare variants.

Bump JOB_TEXT_VERSION whenever the output changes: it is part of the stored
embedding_model tag, so every job gets re-embedded with the new text.
"""

from __future__ import annotations

JOB_TEXT_VERSION = "jt1"
MAX_DESCRIPTION_CHARS = 2000


def trim_text(text: str, limit: int) -> str:
    """Cut to <= limit chars, preferring a line break, then a space, near the end."""
    text = text.strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    for sep in ("\n", " "):
        pos = cut.rfind(sep)
        if pos >= limit * 0.6:
            return cut[:pos].rstrip()
    return cut.rstrip()


def job_text(
    *,
    title: str | None,
    company: str | None,
    location: str | None,
    description: str | None,
    max_description_chars: int = MAX_DESCRIPTION_CHARS,
) -> str:
    """title / company / location header, blank line, then the trimmed description."""
    header = "\n".join(part.strip() for part in (title, company, location) if part and part.strip())
    body = trim_text(description or "", max_description_chars) if max_description_chars > 0 else ""
    return f"{header}\n\n{body}".strip()


def embedding_tag(model_name: str) -> str:
    """Value stored in jobs.embedding_model: model + job-text version."""
    return f"{model_name}+{JOB_TEXT_VERSION}"
