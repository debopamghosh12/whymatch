from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from typing import Any

from app.ingest.normalize import JobPosting

logger = logging.getLogger(__name__)


def parse_items(
    items: Iterable[Any], parse: Callable[[Any], JobPosting | None], board: str
) -> list[JobPosting]:
    """Parse each raw job; a malformed job is logged and skipped, not fatal for the board."""
    out: list[JobPosting] = []
    for item in items:
        try:
            posting = parse(item)
        except (KeyError, TypeError, ValueError) as exc:
            ident = item.get("id") if isinstance(item, dict) else None
            logger.warning("%s: skipping malformed job %s: %r", board, ident, exc)
            continue
        if posting is not None and posting.source_job_id and posting.title:
            out.append(posting)
    return out
