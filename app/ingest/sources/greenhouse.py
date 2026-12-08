from __future__ import annotations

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

URL = "https://boards-api.greenhouse.io/v1/boards/{token}/jobs"


def parse_greenhouse_job(job: dict[str, Any], token: str) -> JobPosting:
    title = clean_str(job["title"]) or ""
    location = clean_str((job.get("location") or {}).get("name"))
    description = html_to_text(job.get("content"), escaped=True)
    offices = [(o or {}).get("location") or (o or {}).get("name") for o in job.get("offices") or []]
    return JobPosting(
        source="greenhouse",
        source_job_id=str(job["id"]),
        company=clean_str(job.get("company_name")) or company_from_slug(token),
        title=title,
        location=location,
        is_remote=detect_remote(location, title, description),
        description=description,
        url=job.get("absolute_url"),
        posted_at=parse_datetime(job.get("first_published") or job.get("updated_at")),
        country=resolve_country(location, fallback_texts=offices),
        department=join_departments(*((d or {}).get("name") for d in job.get("departments") or [])),
    )


class GreenhouseSource:
    source = "greenhouse"

    def __init__(self, token: str, fetcher: HttpFetcher) -> None:
        self.token = token
        self.fetcher = fetcher

    @property
    def name(self) -> str:
        return f"greenhouse:{self.token}"

    def fetch(self) -> list[JobPosting]:
        data = self.fetcher.get_json(URL.format(token=self.token), params={"content": "true"})
        if not isinstance(data, dict) or not isinstance(data.get("jobs"), list):
            raise FetchError(f"{self.name}: unexpected response shape")
        return parse_items(data["jobs"], lambda j: parse_greenhouse_job(j, self.token), self.name)
