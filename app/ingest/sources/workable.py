"""Workable public careers API (apply.workable.com).

The v3 list endpoint pages 10 jobs at a time (POST, `nextPage` token) and has no
description, so each job also needs one v2 detail GET.
"""

from __future__ import annotations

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

LIST_URL = "https://apply.workable.com/api/v3/accounts/{account}/jobs"
DETAIL_URL = "https://apply.workable.com/api/v2/accounts/{account}/jobs/{shortcode}"
JOB_URL = "https://apply.workable.com/{account}/j/{shortcode}/"
MAX_PAGES = 100  # 1,000 jobs; a safety stop if nextPage never ends

_WORKPLACE_HINT = {"remote": True, "on_site": False, "onsite": False, "hybrid": False}


def _location_text(job: dict[str, Any]) -> str | None:
    places = []
    for loc in job.get("locations") or [job.get("location") or {}]:
        if (loc or {}).get("hidden"):
            continue
        parts = [loc.get("city"), loc.get("region"), loc.get("country")]
        text = ", ".join(dict.fromkeys(p for p in parts if p))
        if text:
            places.append(text)
    return clean_str("; ".join(dict.fromkeys(places)))


def parse_workable_job(job: dict[str, Any], account: str) -> JobPosting | None:
    if job.get("state", "published") != "published" or job.get("isInternal"):
        return None
    title = clean_str(job["title"]) or ""
    location = _location_text(job)
    if job.get("remote") and not location:
        location = "Remote"
    sections = [("", job.get("description")), ("Requirements", job.get("requirements")),
                ("Benefits", job.get("benefits"))]
    description = html_to_text("".join(
        (f"<h3>{heading}</h3>" if heading else "") + body for heading, body in sections if body
    ))
    workplace = str(job.get("workplace") or "").lower()
    hint = _WORKPLACE_HINT.get(workplace, job.get("remote"))
    codes = [(loc or {}).get("countryCode") for loc in job.get("locations") or [job.get("location") or {}]]
    department = job.get("department")
    if isinstance(department, list):
        department = join_departments(*department)
    return JobPosting(
        source="workable",
        source_job_id=str(job["shortcode"]),
        company=company_from_slug(account),
        title=title,
        location=location,
        is_remote=detect_remote(location, title, description, hint=hint),
        description=description,
        url=JOB_URL.format(account=account, shortcode=job["shortcode"]),
        posted_at=parse_datetime(job.get("published")),
        country=resolve_country(location, structured=next((c for c in codes if c), None)),
        department=clean_str(department) if isinstance(department, str) else None,
    )


class WorkableSource:
    source = "workable"

    def __init__(self, account: str, fetcher: HttpFetcher, *, detail_delay_s: float = 0.2,
                 sleep: Callable[[float], None] | None = None) -> None:
        self.account = account
        self.fetcher = fetcher
        self.detail_delay_s = detail_delay_s
        self._sleep = sleep or getattr(fetcher, "sleep", time.sleep)

    @property
    def name(self) -> str:
        return f"workable:{self.account}"

    def _list(self) -> list[dict[str, Any]]:
        jobs: list[dict[str, Any]] = []
        body: dict[str, Any] = {"query": "", "location": [], "department": [], "worktype": [], "remote": []}
        for _ in range(MAX_PAGES):
            data = self.fetcher.post_json(LIST_URL.format(account=self.account), body)
            if not isinstance(data, dict) or not isinstance(data.get("results"), list):
                raise FetchError(f"{self.name}: unexpected response shape")
            jobs.extend(data["results"])
            token = data.get("nextPage")
            if not token or not data["results"]:
                return jobs
            body = {**body, "token": token}
        raise FetchError(f"{self.name}: more than {MAX_PAGES} pages")

    def fetch(self) -> list[JobPosting]:
        details: list[dict[str, Any]] = []
        for i, item in enumerate(self._list()):
            if i and self.detail_delay_s > 0:
                self._sleep(self.detail_delay_s)
            try:
                detail = self.fetcher.get_json(
                    DETAIL_URL.format(account=self.account, shortcode=item["shortcode"])
                )
            except BoardNotFound:
                continue  # unpublished between list and detail
            details.append({**item, **(detail if isinstance(detail, dict) else {})})
        return parse_items(details, lambda j: parse_workable_job(j, self.account), self.name)
