from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.ingest.normalize import JobPosting


@runtime_checkable
class JobSource(Protocol):
    """One job board. `fetch()` raises on failure; the pipeline logs and skips it."""

    @property
    def source(self) -> str:
        """ATS name, e.g. "greenhouse". Matches JobPosting.source."""
        ...

    @property
    def name(self) -> str:
        """Board id, e.g. "greenhouse:stripe". Stored in jobs.board."""
        ...

    def fetch(self) -> list[JobPosting]: ...
