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

URL = "https://api.ashbyhq.com/posting-api/job-board/{org}"


def parse_ashby_job(job: dict[str, Any], org: str) -> JobPosting | None:
    if job.get("isListed") is False:
        return None
    title = clean_str(job["title"]) or ""
    locations = [job.get("location")] + [
        (s or {}).get("location") for s in job.get("secondaryLocations") or []
    ]
    location = clean_str(", ".join(dict.fromkeys(l for l in locations if l)))
    description = html_to_text(job.get("descriptionHtml")) or (job.get("descriptionPlain") or "").strip()
    # workplaceType is authoritative: Ashby sets isRemote=true on many Hybrid jobs.
    workplace = str(job.get("workplaceType") or "").lower()
    hint = {"remote": True, "onsite": False, "hybrid": False}.get(workplace, job.get("isRemote"))
    return JobPosting(
        source="ashby",
        source_job_id=str(job["id"]),
        company=company_from_slug(org),
        title=title,
        location=location,
        is_remote=detect_remote(location, title, description, hint=hint),
        description=description,
        url=job.get("jobUrl"),
        posted_at=parse_datetime(job.get("publishedAt")),
        country=resolve_country(location, structured=_address_country(job)),
        department=join_departments(job.get("department"), job.get("team")),
    )


def _address_country(job: dict[str, Any]) -> str | None:
    address = (job.get("address") or {}).get("postalAddress") or {}
    return address.get("addressCountry")


class AshbySource:
    source = "ashby"

    def __init__(self, org: str, fetcher: HttpFetcher) -> None:
        self.org = org
        self.fetcher = fetcher

    @property
    def name(self) -> str:
        return f"ashby:{self.org}"

    def fetch(self) -> list[JobPosting]:
        data = self.fetcher.get_json(
            URL.format(org=self.org), params={"includeCompensation": "true"}
        )
        if not isinstance(data, dict) or not isinstance(data.get("jobs"), list):
            raise FetchError(f"{self.name}: unexpected response shape")
        return parse_items(data["jobs"], lambda j: parse_ashby_job(j, self.org), self.name)
