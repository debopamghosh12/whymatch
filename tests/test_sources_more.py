"""Workable and SmartRecruiters adapters (two-step list + detail APIs), and the
department field on the original three, via httpx.MockTransport (offline)."""

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from app.ingest.sources import BoardSpec, FetchError, HttpFetcher, JobSource, build_source
from app.ingest.sources.ashby import parse_ashby_job
from app.ingest.sources.greenhouse import parse_greenhouse_job
from app.ingest.sources.lever import parse_lever_job
from app.ingest.sources.smartrecruiters import SmartRecruitersSource
from app.ingest.sources.workable import WorkableSource

FIXTURES = Path(__file__).parent / "fixtures"


def _load(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _fetcher(handler, sleeps=None):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return HttpFetcher(client, sleep=(sleeps.append if sleeps is not None else lambda s: None))


# --- Workable -----------------------------------------------------------------------


def _workable_handler(seen):
    data = _load("workable_jobs.json")

    def handler(request):
        seen.append(request)
        if request.method == "POST":
            body = json.loads(request.content)
            page = 1 if body.get("token") else 0
            return httpx.Response(200, json=data["pages"][page])
        shortcode = request.url.path.rsplit("/", 1)[-1]
        if shortcode not in data["details"]:
            return httpx.Response(404)
        return httpx.Response(200, json=data["details"][shortcode])

    return handler


def test_workable_pages_fetches_details_and_parses():
    seen, sleeps = [], []
    src = WorkableSource("exampleco", _fetcher(_workable_handler(seen), sleeps), detail_delay_s=0.2)
    jobs = src.fetch()

    assert isinstance(src, JobSource) and src.name == "workable:exampleco"
    posts = [r for r in seen if r.method == "POST"]
    assert [str(r.url) for r in posts] == ["https://apply.workable.com/api/v3/accounts/exampleco/jobs"] * 2
    assert json.loads(posts[1].content)["token"] == "WzE3OTM5MjMyMDAwMDAsNjI1MTA5OF0="
    assert sleeps == [0.2, 0.2]  # between the three detail calls
    # GONE000001 404s on detail (unpublished meanwhile): skipped, not fatal
    assert [j.source_job_id for j in jobs] == ["52006B3D0B", "A1B2C3D4E5"]

    swe = jobs[0]
    assert swe.source == "workable" and swe.company == "Exampleco"
    assert swe.title == "Software Engineer I - Backend"
    assert swe.location == "Bengaluru, Karnataka, India" and swe.country == "IN"
    assert swe.is_remote is False and swe.department == "Engineering"
    assert swe.url == "https://apply.workable.com/exampleco/j/52006B3D0B/"
    assert swe.posted_at == datetime(2026, 12, 1, tzinfo=UTC)
    assert "Build payment APIs in Python and Go." in swe.description.splitlines()
    assert "- 0-1 years of experience with Python" in swe.description.splitlines()
    assert "Requirements" in swe.description and "Health insurance" in swe.description
    assert jobs[1].department == "People"


def test_workable_unexpected_shape():
    src = WorkableSource("x", _fetcher(lambda r: httpx.Response(200, json={"jobs": []})))
    with pytest.raises(FetchError, match="unexpected"):
        src.fetch()


# --- SmartRecruiters ----------------------------------------------------------------


def _sr_handler(seen):
    data = _load("smartrecruiters_postings.json")

    def handler(request):
        seen.append(request)
        tail = request.url.path.rsplit("/", 1)[-1]
        if tail == "postings":
            return httpx.Response(200, json=data["list"])
        if tail not in data["details"]:
            return httpx.Response(404)
        return httpx.Response(200, json=data["details"][tail])

    return handler


def test_smartrecruiters_fetches_details_and_parses():
    seen = []
    src = SmartRecruitersSource("Exampleco", _fetcher(_sr_handler(seen)), detail_delay_s=0)
    jobs = src.fetch()

    assert src.name == "smartrecruiters:Exampleco"
    assert str(seen[0].url) == "https://api.smartrecruiters.com/v1/companies/Exampleco/postings?limit=100&offset=0"
    assert [j.source_job_id for j in jobs] == ["744000165908179", "744000165908200"]

    ase, sa = jobs
    assert ase.company == "Example Co" and ase.title == "Associate Software Engineer"
    assert ase.location == "Hyderabad, India" and ase.country == "IN"
    assert ase.is_remote is False  # hybrid
    assert ase.department == "Information Technology"
    assert ase.url.endswith("744000165908179-associate-software-engineer")
    lines = ase.description.splitlines()
    assert "Write Java services for our billing platform." in lines
    assert "- 0-2 years of experience in Java" in lines
    assert "Boilerplate" not in ase.description  # company description left out

    assert sa.country == "US" and sa.is_remote is True
    assert sa.department == "Field Engineering"  # function "Other" dropped


def test_smartrecruiters_paginates():
    pages = []

    def handler(request):
        offset = int(request.url.params["offset"])
        pages.append(offset)
        if request.url.path.endswith("/postings"):
            content = [{"id": str(offset + i), "name": "Engineer"} for i in range(100 if offset < 200 else 5)]
            return httpx.Response(200, json={"offset": offset, "totalFound": 205, "content": content})
        return httpx.Response(200, json={})

    # list only (details would be 205 calls): check paging via _list
    src = SmartRecruitersSource("x", _fetcher(handler), detail_delay_s=0)
    assert len(src._list()) == 205
    assert pages == [0, 100, 200]


def test_build_source_for_new_kinds():
    fetcher = _fetcher(lambda r: httpx.Response(200, json={}))
    assert isinstance(build_source(BoardSpec("workable", "acme"), fetcher), WorkableSource)
    assert isinstance(build_source(BoardSpec("smartrecruiters", "Acme"), fetcher), SmartRecruitersSource)


# --- department on the original sources ----------------------------------------------


def test_department_from_greenhouse_lever_ashby():
    gh = _load("greenhouse_jobs.json")["jobs"][0]
    assert parse_greenhouse_job(gh, "x").department == "Engineering"
    assert parse_greenhouse_job({**gh, "departments": []}, "x").department is None

    lv = _load("lever_postings.json")[0]
    assert parse_lever_job(lv, "x").department == "Engineering / Platform"

    ab = _load("ashby_jobs.json")["jobs"][0]
    assert parse_ashby_job(ab, "x").department == "Engineering / Product Engineering"
    assert parse_ashby_job({**ab, "team": "Engineering"}, "x").department == "Engineering"  # deduped
