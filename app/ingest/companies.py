"""Company display names (jobs.company_display).

jobs.company stays what the source gave us (it feeds content_hash, so renaming it
would re-embed jobs and miss the rerank cache). For display:
  1. OVERRIDES, keyed by the name squashed to lowercase letters/digits
     ("Hevodata" / "hevo-data" -> "hevodata"), for slugs and odd ATS names;
  2. otherwise the stored name with board-name suffixes removed
     ("Rubrik Job Board" -> "Rubrik", "HackerRank Careers" -> "HackerRank").
Stored names are already the ATS company name where the source has one, else the
title-cased board slug (normalize.company_from_slug).
"""

from __future__ import annotations

import re

OVERRIDES = {
    "aiprise": "AiPrise",
    "clickhouse": "ClickHouse",
    "cred": "CRED",
    "elevenlabs": "ElevenLabs",
    "hevodata": "Hevo Data",
    "openai": "OpenAI",
    "posthog": "PostHog",
    "zoominfotechnologiesllc": "ZoomInfo",
}

_SUFFIX = re.compile(
    r"[\s,-]+(job board|jobs board|careers?|jobs|hiring|recruiting|inc\.?|llc|ltd\.?|limited|pvt\.? ltd\.?)$",
    re.I,
)


def squash(name: str) -> str:
    """Lowercase letters and digits only: compare company names loosely."""
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def display_company(name: str) -> str:
    name = " ".join((name or "").split())
    if (override := OVERRIDES.get(squash(name))) is not None:
        return override
    previous = None
    while previous != name:  # "Acme Careers Inc" -> "Acme"
        previous, name = name, _SUFFIX.sub("", name).strip()
    return name or previous
