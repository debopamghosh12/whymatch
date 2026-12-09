"""Small display helpers for job fields."""

from __future__ import annotations

import re

from app.ingest.geo import lookup_place

_TRAILING_PARENS = re.compile(r"\s*[(\[]([^()\[\]]+)[)\]]\s*$")


def display_title(title: str, location: str | None, country: str | None = None) -> str:
    """Drop a trailing "(City, Country)" from a title when it only repeats the job's location.

    "Software Engineer I, Frontend (Bangalore, India)" at "Bengaluru" -> "Software Engineer I, Frontend".
    Kept when the parentheses say something else ("(Remote)", "(Payments)") or name another place.
    """
    title = (title or "").strip()
    m = _TRAILING_PARENS.search(title)
    if not m or not location:
        return title
    parts = [p.strip() for p in m.group(1).split(",") if p.strip()]
    loc = location.lower()
    loc_countries = {c for c in (lookup_place(p) for p in re.split(r"[,/]", location)) if c} | ({country} if country else set())
    for part in parts:
        place_country = lookup_place(part)
        if place_country is None:
            return title  # not a place: meaningful, keep
        if part.lower() not in loc and place_country not in loc_countries:
            return title  # a different place than the job's
    stripped = title[:m.start()].rstrip(" -–,")
    return stripped or title
