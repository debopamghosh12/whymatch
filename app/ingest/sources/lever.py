from __future__ import annotations

import html
from typing import Any

from app.ingest.geo import resolve_country
from app.ingest.normalize import (
    JobPosting,
    clean_str,
    join_departments,
    company_from_slug,
    detect_remote,
    html_to_text,
    parse_datetime,
)
from app.ingest.sources.http import FetchError, HttpFetcher
from app.ingest.sources.parsing import parse_items

URL = "https://api.lever.co/v0/postings/{company}"

_WORKPLACE_HINT = {"remote": True, "onsite": False, "on-site": False, "hybrid": False}


def _lever_html(job: dict[str, Any]) -> str:
    """Lever splits the JD into description, titled lists, and closing text."""
    parts = [job.get("description") or ""]
    for lst in job.get("lists") or []:
        heading = html.escape(lst.get("text") or "")
        parts.append(f"<h3>{heading}</h3><ul>{lst.get('content') or ''}</ul>")
    parts.append(job.get("additional") or "")
    return "".join(parts)


def parse_lever_job(job: dict[str, Any], company: str) -> JobPosting:
    title = clean_str(job["text"]) or ""
    cats = job.get("categories") or {}
    location = clean_str(cats.get("location")) or clean_str(", ".join(cats.get("allLocations") or []))
    description = html_to_text(_lever_html(job)) or (job.get("descriptionPlain") or "").strip()
    hint = _WORKPLACE_HINT.get((job.get("workplaceType") or "").lower())
    return JobPosting(
        source="lever",
        source_job_id=str(job["id"]),
        company=company_from_slug(company),
        title=title,
        location=location,
        is_remote=detect_remote(location, title, description, hint=hint),
        description=description,
        url=job.get("hostedUrl"),
        posted_at=parse_datetime(job.get("createdAt")),
        country=resolve_country(location, structured=job.get("country")),
        department=join_departments(cats.get("department"), cats.get("team")),
    )


class LeverSource:
    source = "lever"

    def __init__(self, company: str, fetcher: HttpFetcher) -> None:
        self.company = company
        self.fetcher = fetcher

    @property
    def name(self) -> str:
        return f"lever:{self.company}"

    def fetch(self) -> list[JobPosting]:
        data = self.fetcher.get_json(URL.format(company=self.company), params={"mode": "json"})
        if not isinstance(data, list):
            raise FetchError(f"{self.name}: unexpected response shape")
        return parse_items(data, lambda j: parse_lever_job(j, self.company), self.name)
