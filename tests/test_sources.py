"""Source adapters against saved API fixtures, via httpx.MockTransport (offline)."""

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from app.ingest.sources import (
    DEFAULT_BOARDS_FILE,
    BoardNotFound,
    BoardSpec,
    FetchError,
    HttpFetcher,
    JobSource,
    build_source,
    load_boards,
    parse_board_line,
    remove_boards,
)
from app.ingest.sources.ashby import AshbySource, parse_ashby_job
from app.ingest.sources.greenhouse import GreenhouseSource
from app.ingest.sources.lever import LeverSource, parse_lever_job

FIXTURES = Path(__file__).parent / "fixtures"


def _load(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _fetcher(handler, sleeps=None):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return HttpFetcher(client, sleep=(sleeps.append if sleeps is not None else lambda s: None))


def _serve(payload, seen=None):
    def handler(request):
        if seen is not None:
            seen.append(request)
        return httpx.Response(200, json=payload)

    return handler


# --- Greenhouse ---------------------------------------------------------------


def test_greenhouse_fetch_and_parse():
    seen = []
    src = GreenhouseSource("examplecorp", _fetcher(_serve(_load("greenhouse_jobs.json"), seen)))
    jobs = src.fetch()

    assert isinstance(src, JobSource) and src.name == "greenhouse:examplecorp"
    assert str(seen[0].url) == "https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs?content=true"
    assert [j.source_job_id for j in jobs] == ["4012345", "4012399", "3900001"]  # malformed skipped

    first = jobs[0]
    assert first.source == "greenhouse"
    assert first.company == "ExampleCorp"
    assert first.title == "Senior Backend Engineer, Payments"
    assert first.location == "Bengaluru, India"
    assert first.is_remote is False
    assert first.url == "https://boards.greenhouse.io/examplecorp/jobs/4012345"
    assert first.posted_at == datetime(2026, 11, 2, 15, 0, tzinfo=UTC)  # first_published
    assert first.description == (
        "About ExampleCorp\n"
        "\n"
        "We build payment rails for India’s small businesses.\n"
        "\n"
        "What you'll do\n"
        "\n"
        "- Design and run Python services on Postgres\n"
        "- Own on-call for the ledger service\n"
        "\n"
        "Compensation: ₹40L–₹60L\n"
        "Hybrid, 3 days in office."
    )

    assert first.country == "IN"
    assert [j.country for j in jobs] == ["IN", "IN", "US"]

    sre = jobs[1]
    assert sre.is_remote is True
    assert sre.description == "Keep our Kubernetes fleet healthy.\n\n1. Terraform\n2. Prometheus"

    pipeline = jobs[2]
    assert pipeline.company == "Examplecorp"  # no company_name -> from token
    assert pipeline.posted_at == datetime(2026, 8, 1, tzinfo=UTC)  # falls back to updated_at


# --- Lever ----------------------------------------------------------------------


def test_lever_fetch_and_parse():
    seen = []
    src = LeverSource("examplelever", _fetcher(_serve(_load("lever_postings.json"), seen)))
    jobs = src.fetch()

    assert str(seen[0].url) == "https://api.lever.co/v0/postings/examplelever?mode=json"
    assert len(jobs) == 2

    platform, data = jobs
    assert platform.source == "lever"
    assert platform.source_job_id == "5b1c2d3e-0000-4a5b-8c9d-111111111111"
    assert platform.title == "Platform Engineer"
    assert platform.company == "Examplelever"
    assert platform.location == "Bangalore"
    assert platform.is_remote is False
    assert platform.url.startswith("https://jobs.lever.co/examplelever/")
    assert platform.posted_at == datetime.fromtimestamp(1763971200, UTC)
    assert platform.description == (
        "We are hiring a platform engineer to scale our APIs.\n"
        "This role is on-site only.\n"
        "\n"
        "Requirements\n"
        "\n"
        "- 4+ years with Go or Python\n"
        "- Experience with Kafka & Postgres\n"
        "\n"
        "Nice to have\n"
        "\n"
        "- Kubernetes\n"
        "\n"
        "Perks\n"
        "- Health insurance for family\n"
        "- Learning budget"
    )

    assert data.is_remote is True  # workplaceType=remote
    assert data.location == "India"
    assert platform.country == data.country == "IN"


def test_lever_country_field_used_when_location_is_vague():
    job = {"id": "1", "text": "Engineer", "categories": {"location": "Remote"}, "country": "IN",
           "description": "<p>x</p>", "workplaceType": "remote"}
    posting = parse_lever_job(job, "acme")
    assert posting.country == "IN" and posting.is_remote is True


# --- Ashby ----------------------------------------------------------------------


def test_ashby_fetch_and_parse():
    seen = []
    src = AshbySource("exampleashby", _fetcher(_serve(_load("ashby_jobs.json"), seen)))
    jobs = src.fetch()

    assert str(seen[0].url) == (
        "https://api.ashbyhq.com/posting-api/job-board/exampleashby?includeCompensation=true"
    )
    assert [j.title for j in jobs] == ["Software Engineer, Product", "Founding ML Engineer"]  # unlisted skipped

    swe, ml = jobs
    assert swe.source == "ashby"
    assert swe.is_remote is True
    assert swe.location == "Remote (India), Bengaluru"
    assert swe.posted_at == datetime(2026, 11, 15, 6, 0, tzinfo=UTC)
    assert swe.description == (
        "About the role\n"
        "\n"
        "You will ship features end to end in TypeScript and React.\n"
        "\n"
        "- Own projects from spec to launch\n"
        "- Pair with design"
    )
    assert ml.is_remote is False  # isRemote=false beats loose JD text
    assert swe.country == "IN"  # "Remote (India)" -> IN + remote
    assert ml.country == "US"


@pytest.mark.parametrize(
    ("location", "address_country", "expected"),
    [("Remote", "India", "IN"), ("Remote (India)", "United States", "IN"),
     ("Remote", "United States", "US"), ("Remote", None, None)],
)
def test_ashby_country_from_address(location, address_country, expected):
    job = {"id": "1", "title": "Engineer", "location": location, "descriptionHtml": "<p>x</p>",
           "address": {"postalAddress": {"addressCountry": address_country}}}
    assert parse_ashby_job(job, "acme").country == expected


@pytest.mark.parametrize(
    ("workplace", "is_remote_flag", "expected"),
    [("Hybrid", True, False), ("OnSite", True, False), ("Remote", False, True),
     (None, True, True), (None, None, False)],
)
def test_ashby_workplace_type_beats_is_remote(workplace, is_remote_flag, expected):
    job = {"id": "1", "title": "Engineer", "location": "San Francisco", "descriptionHtml": "<p>x</p>",
           "workplaceType": workplace, "isRemote": is_remote_flag}
    assert parse_ashby_job(job, "acme").is_remote is expected


# --- HTTP behaviour -------------------------------------------------------------


def test_404_raises_board_not_found_without_retry():
    calls, sleeps = [], []

    def handler(request):
        calls.append(request)
        return httpx.Response(404, json={"ok": False, "error": "Document not found"})

    with pytest.raises(BoardNotFound):
        LeverSource("nope", _fetcher(handler, sleeps)).fetch()
    assert len(calls) == 1 and sleeps == []


def test_5xx_retried_with_backoff_then_succeeds():
    responses = iter([httpx.Response(503), httpx.Response(502), httpx.Response(200, json=[])])
    sleeps = []
    assert LeverSource("x", _fetcher(lambda r: next(responses), sleeps)).fetch() == []
    assert sleeps == [1.0, 2.0]


def test_gives_up_after_two_retries():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(500)

    with pytest.raises(FetchError, match="HTTP 500"):
        LeverSource("x", _fetcher(handler)).fetch()
    assert len(calls) == 3


def test_transport_errors_are_retried():
    attempts = []

    def handler(request):
        attempts.append(request)
        if len(attempts) == 1:
            raise httpx.ConnectTimeout("timed out", request=request)
        return httpx.Response(200, json=[])

    assert LeverSource("x", _fetcher(handler)).fetch() == []
    assert len(attempts) == 2


def test_retry_after_is_honoured_and_capped():
    responses = iter([
        httpx.Response(429, headers={"Retry-After": "5"}),
        httpx.Response(429, headers={"Retry-After": "999"}),
        httpx.Response(200, json=[]),
    ])
    sleeps = []
    LeverSource("x", _fetcher(lambda r: next(responses), sleeps)).fetch()
    assert sleeps == [5.0, 30.0]


def test_client_error_not_retried():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(403)

    with pytest.raises(FetchError, match="HTTP 403"):
        GreenhouseSource("x", _fetcher(handler)).fetch()
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("source_cls", "payload"),
    [(GreenhouseSource, []), (LeverSource, {"jobs": []}), (AshbySource, {"error": "x"})],
)
def test_unexpected_shape_is_an_error(source_cls, payload):
    with pytest.raises(FetchError, match="unexpected response shape"):
        source_cls("x", _fetcher(_serve(payload))).fetch()


def test_invalid_json_is_an_error():
    with pytest.raises(FetchError, match="invalid JSON"):
        LeverSource("x", _fetcher(lambda r: httpx.Response(200, text="<html>"))).fetch()


# --- board config ---------------------------------------------------------------


def test_parse_board_line():
    assert parse_board_line("greenhouse:stripe") == BoardSpec("greenhouse", "stripe")
    assert parse_board_line("  Lever:acme-inc  # comment") == BoardSpec("lever", "acme-inc")
    assert parse_board_line("# just a comment") is None
    assert parse_board_line("   ") is None
    for bad in ("workday:x", "greenhouse:", "stripe", "ashby:a/b", "lever:../etc"):
        with pytest.raises(ValueError):
            parse_board_line(bad)


def test_load_boards_dedupes_and_reports_line(tmp_path):
    f = tmp_path / "boards.txt"
    f.write_text("# x\ngreenhouse:a\nlever:b\ngreenhouse:a\n", encoding="utf-8")
    assert [s.name for s in load_boards(f)] == ["greenhouse:a", "lever:b"]

    f.write_text("greenhouse:a\nnope\n", encoding="utf-8")
    with pytest.raises(ValueError, match="boards.txt:2"):
        load_boards(f)


def test_remove_boards_keeps_comments(tmp_path):
    f = tmp_path / "boards.txt"
    f.write_text("# header\ngreenhouse:a\nlever:gone\n\nashby:c\n", encoding="utf-8")
    assert remove_boards(f, {"lever:gone"}) == 1
    assert f.read_text(encoding="utf-8") == "# header\ngreenhouse:a\n\nashby:c\n"


def test_build_source_for_each_kind():
    fetcher = _fetcher(_serve([]))
    for kind, cls in (("greenhouse", GreenhouseSource), ("lever", LeverSource), ("ashby", AshbySource)):
        src = build_source(BoardSpec(kind, "acme"), fetcher)
        assert isinstance(src, cls) and src.name == f"{kind}:acme"


def test_repo_board_list_is_valid():
    specs = load_boards(DEFAULT_BOARDS_FILE)
    assert len(specs) >= 30
