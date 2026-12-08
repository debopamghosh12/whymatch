from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

from app.ingest.normalize import JobPosting

LONG_DESCRIPTION = "\n".join(
    [
        "About the role",
        "",
        "We are looking for a backend engineer to build Python services on Postgres.",
        "",
        "- Design and own FastAPI services used by millions of users",
        "- Work with pgvector, Kafka and Kubernetes in production",
        "- Mentor engineers and review designs across the platform team",
        "- Hybrid in Bengaluru or remote within India",
    ]
)
assert len(LONG_DESCRIPTION) >= 300

# Fixed per test session so re-creating "the same" posting really is identical.
DEFAULT_POSTED_AT = datetime.now(UTC).replace(microsecond=0) - timedelta(days=3)


def make_posting(source_job_id: str = "1", **overrides) -> JobPosting:
    base = JobPosting(
        source="fake",
        source_job_id=source_job_id,
        company="Acme",
        title=f"Backend Engineer {source_job_id}",
        location="Bengaluru, India",
        is_remote=False,
        description=LONG_DESCRIPTION,
        url=f"https://example.test/jobs/{source_job_id}",
        posted_at=DEFAULT_POSTED_AT,
        country="IN",
    )
    return replace(base, **overrides)


class FakeJobSource:
    """In-memory JobSource. Mutate `postings` / `error` between runs."""

    source = "fake"

    def __init__(self, board: str = "board-a", postings=(), error: Exception | None = None):
        self.board = board
        self.postings = list(postings)
        self.error = error
        self.fetch_calls = 0

    @property
    def name(self) -> str:
        return f"fake:{self.board}"

    def fetch(self) -> list[JobPosting]:
        self.fetch_calls += 1
        if self.error is not None:
            raise self.error
        return list(self.postings)
