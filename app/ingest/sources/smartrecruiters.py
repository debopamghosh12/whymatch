"""SmartRecruiters public Posting API (api.smartrecruiters.com/v1/companies/{id}/postings).

The list pages 100 at a time and has no description; each posting needs a detail
GET, whose jobAd.sections hold the JD as HTML.
"""

from __future__ import annotations

import html
import time
from collections.abc import Callable
from typing import Any

from app.ingest.geo import resolve_country
from app.ingest.normalize import (
    JobPosting,
    clean_str,
    company_from_slug,
    detect_remote,
    html_to_text,
    join_departments,
    parse_datetime,
)
from app.ingest.sources.http import BoardNotFound, FetchError, HttpFetcher
from app.ingest.sources.parsing import parse_items

LIST_URL = "https://api.smartrecruiters.com/v1/companies/{company}/postings"
DETAIL_URL = "https://api.smartrecruiters.com/v1/companies/{company}/postings/{id}"
PAGE_SIZE = 100
MAX_JOBS = 2000  # a safety stop

# companyDescription is employer boilerplate shared by every posting; leave it out.
_SECTIONS = ("jobDescription", "qualifications", "additionalInformation")


def _location_text(loc: dict[str, Any]) -> str | None:
    full = loc.get("fullLocation")
    if full:
        return clean_str(", ".join(p.strip() for p in full.split(",") if p.strip()))
    return clean_str(", ".join(p for p in (loc.get("city"), loc.get("region"), loc.get("country")) if p))


def parse_smartrecruiters_job(job: dict[str, Any], company: str) -> JobPosting:
    title = clean_str(job["name"]) or ""
    loc = job.get("location") or {}
    location = _location_text(loc)
    if loc.get("remote") and not location:
        location = "Remote"
    sections = ((job.get("jobAd") or {}).get("sections")) or {}
    parts = []
    for key in _SECTIONS:
        sec = sections.get(key) or {}
        if sec.get("text"):
            heading = html.escape(sec.get("title") or "")
            parts.append((f"<h3>{heading}</h3>" if key != "jobDescription" and heading else "") + sec["text"])
    description = html_to_text("".join(parts))
    hint = True if loc.get("remote") else (False if loc.get("hybrid") else None)
    function = (job.get("function") or {}).get("label")
    department = join_departments((job.get("department") or {}).get("label"),
                                   function if function and function.lower() != "other" else None)
    return JobPosting(
        source="smartrecruiters",
        source_job_id=str(job["id"]),
        company=clean_str((job.get("company") or {}).get("name")) or company_from_slug(company),
        title=title,
        location=location,
        is_remote=detect_remote(location, title, description, hint=hint),
        description=description,
        url=job.get("postingUrl") or f"https://jobs.smartrecruiters.com/{company}/{job['id']}",
        posted_at=parse_datetime(job.get("releasedDate")),
        country=resolve_country(location, structured=loc.get("country")),
        department=department,
    )


class SmartRecruitersSource:
    source = "smartrecruiters"

    def __init__(self, company: str, fetcher: HttpFetcher, *, detail_delay_s: float = 0.2,
                 sleep: Callable[[float], None] | None = None) -> None:
        self.company = company
        self.fetcher = fetcher
        self.detail_delay_s = detail_delay_s
        self._sleep = sleep or getattr(fetcher, "sleep", time.sleep)

    @property
    def name(self) -> str:
        return f"smartrecruiters:{self.company}"

    def _list(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        while True:
            data = self.fetcher.get_json(LIST_URL.format(company=self.company),
                                         params={"limit": PAGE_SIZE, "offset": len(items)})
            if not isinstance(data, dict) or not isinstance(data.get("content"), list):
                raise FetchError(f"{self.name}: unexpected response shape")
            items.extend(data["content"])
            total = int(data.get("totalFound") or 0)
            if not data["content"] or len(items) >= total:
                return items
            if len(items) >= MAX_JOBS:
                raise FetchError(f"{self.name}: more than {MAX_JOBS} postings")

    def fetch(self) -> list[JobPosting]:
        # An unknown company returns 200 with no postings, not 404; that is
        # indistinguishable from a company with no openings.
        details: list[dict[str, Any]] = []
        for i, item in enumerate(self._list()):
            if i and self.detail_delay_s > 0:
                self._sleep(self.detail_delay_s)
            try:
                detail = self.fetcher.get_json(DETAIL_URL.format(company=self.company, id=item["id"]))
            except BoardNotFound:
                continue
            details.append({**item, **(detail if isinstance(detail, dict) else {})})
        return parse_items(details, lambda j: parse_smartrecruiters_job(j, self.company), self.name)
