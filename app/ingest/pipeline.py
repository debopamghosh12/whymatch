"""Ingest run: fetch each board, upsert jobs, deactivate missing ones, flag
reposts, score ghost jobs, and record an ingest_runs row.

Each board is stored in its own transaction, so one bad board never rolls back
another. A board whose fetch fails is skipped entirely (its jobs are NOT
deactivated).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

import psycopg

from app.ingest.ghost import score_ghost
from app.ingest.normalize import JobPosting
from app.ingest.sources.base import JobSource

logger = logging.getLogger(__name__)

# Columns compared to decide whether an existing row actually changed.
_TRACKED = ("company", "title", "location", "is_remote", "description", "url", "posted_at", "content_hash")

_SELECT_EXISTING = f"""
SELECT source_job_id, id, board, is_active, {", ".join(_TRACKED)}
FROM jobs WHERE source = %s AND source_job_id = ANY(%s)
"""

_INSERT = f"""
INSERT INTO jobs (source, board, source_job_id, {", ".join(_TRACKED)})
VALUES (%(source)s, %(board)s, %(source_job_id)s, {", ".join(f"%({c})s" for c in _TRACKED)})
"""

# RHS expressions see the OLD row, so the embedding is kept only if content is unchanged.
_UPDATE = f"""
UPDATE jobs SET
    board = %(board)s,
    {", ".join(f"{c} = %({c})s" for c in _TRACKED if c != "content_hash")},
    embedding = CASE WHEN content_hash = %(content_hash)s THEN embedding END,
    content_hash = %(content_hash)s,
    is_active = TRUE,
    last_seen_at = now()
WHERE id = %(id)s
"""

_DEACTIVATE = """
UPDATE jobs SET is_active = FALSE
WHERE board = %s AND is_active AND last_seen_at < %s
"""

# Canonical row per content_hash = the oldest listing; every other row points at it.
_MARK_DUPLICATES = """
WITH ranked AS (
    SELECT id,
           first_value(id) OVER (
               PARTITION BY content_hash
               ORDER BY COALESCE(posted_at, first_seen_at), first_seen_at, id
           ) AS canon
    FROM jobs
)
UPDATE jobs j SET duplicate_of = NULLIF(r.canon, r.id)
FROM ranked r
WHERE j.id = r.id AND j.duplicate_of IS DISTINCT FROM NULLIF(r.canon, r.id)
RETURNING j.duplicate_of
"""


@dataclass
class BoardReport:
    name: str
    ok: bool = False
    fetched: int = 0
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    deactivated: int = 0
    error: str | None = None


@dataclass
class IngestSummary:
    run_id: int
    boards: list[BoardReport] = field(default_factory=list)
    duplicates: int = 0  # rows newly marked as reposts this run
    ghost_flagged: int = 0  # jobs seen this run with ghost_score > 0
    fatal_errors: list[str] = field(default_factory=list)

    def _sum(self, attr: str) -> int:
        return sum(getattr(b, attr) for b in self.boards)

    @property
    def boards_ok(self) -> int:
        return sum(b.ok for b in self.boards)

    @property
    def boards_failed(self) -> int:
        return sum(not b.ok for b in self.boards)

    @property
    def fetched(self) -> int:
        return self._sum("fetched")

    @property
    def inserted(self) -> int:
        return self._sum("inserted")

    @property
    def updated(self) -> int:
        return self._sum("updated")

    @property
    def unchanged(self) -> int:
        return self._sum("unchanged")

    @property
    def deactivated(self) -> int:
        return self._sum("deactivated")

    @property
    def errors(self) -> list[str]:
        return [f"{b.name}: {b.error}" for b in self.boards if b.error] + self.fatal_errors


def run_ingest(
    conn: psycopg.Connection,
    sources: Sequence[JobSource],
    *,
    delay_s: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
    now: datetime | None = None,
) -> IngestSummary:
    """Run one ingest over `sources`. `conn` must be in autocommit mode."""
    if not conn.autocommit:
        raise ValueError("run_ingest needs an autocommit connection (it manages its own transactions)")

    run_id, run_started = conn.execute(
        "INSERT INTO ingest_runs DEFAULT VALUES RETURNING id, started_at"
    ).fetchone()
    summary = IngestSummary(run_id=run_id)
    try:
        for i, src in enumerate(sources):
            if i and delay_s > 0:
                sleep(delay_s)  # be polite between boards
            summary.boards.append(_ingest_board(conn, src, run_started))
        summary.duplicates = _mark_duplicates(conn)
        summary.ghost_flagged = _score_ghosts(conn, run_started, now or datetime.now(UTC))
    except Exception as exc:
        summary.fatal_errors.append(f"fatal: {type(exc).__name__}: {exc}")
        raise
    finally:
        _finish_run(conn, summary)
    return summary


def _ingest_board(conn: psycopg.Connection, src: JobSource, run_started: datetime) -> BoardReport:
    report = BoardReport(src.name)
    try:
        postings = src.fetch()
    except Exception as exc:
        report.error = f"{type(exc).__name__}: {exc}"
        logger.warning("board %s failed, skipping: %s", src.name, report.error)
        return report

    report.fetched = len(postings)
    try:
        with conn.transaction():
            _store_board(conn, src, postings, run_started, report)
    except Exception as exc:
        logger.exception("board %s: storing failed, rolled back", src.name)
        report.inserted = report.updated = report.unchanged = report.deactivated = 0
        report.error = f"store: {type(exc).__name__}: {exc}"
        return report

    report.ok = True
    logger.info(
        "board %s: fetched=%d inserted=%d updated=%d unchanged=%d deactivated=%d",
        src.name, report.fetched, report.inserted, report.updated, report.unchanged, report.deactivated,
    )
    return report


def _store_board(
    conn: psycopg.Connection,
    src: JobSource,
    postings: list[JobPosting],
    run_started: datetime,
    report: BoardReport,
) -> None:
    by_id: dict[str, JobPosting] = {}
    for p in postings:
        if p.source != src.source:
            raise ValueError(f"posting source {p.source!r} does not match board {src.name!r}")
        by_id[p.source_job_id] = p  # last one wins if a board lists a job twice

    existing = {
        row[0]: row
        for row in conn.execute(_SELECT_EXISTING, (src.source, list(by_id))).fetchall()
    }

    touch: list[int] = []
    for p in by_id.values():
        values = {c: getattr(p, c) for c in _TRACKED}
        row = existing.get(p.source_job_id)
        if row is None:
            conn.execute(_INSERT, {**values, "source": p.source, "board": src.name,
                                   "source_job_id": p.source_job_id})
            report.inserted += 1
            continue
        job_id, board, is_active, *old = row[1:]
        if tuple(old) != tuple(values.values()) or not is_active or board != src.name:
            conn.execute(_UPDATE, {**values, "id": job_id, "board": src.name})
            report.updated += 1
        else:
            touch.append(job_id)
            report.unchanged += 1

    if touch:
        conn.execute("UPDATE jobs SET last_seen_at = now() WHERE id = ANY(%s)", (touch,))

    report.deactivated = conn.execute(_DEACTIVATE, (src.name, run_started)).rowcount


def _mark_duplicates(conn: psycopg.Connection) -> int:
    with conn.transaction():
        rows = conn.execute(_MARK_DUPLICATES).fetchall()
    return sum(1 for (dup_of,) in rows if dup_of is not None)


def _score_ghosts(conn: psycopg.Connection, run_started: datetime, now: datetime) -> int:
    rows = conn.execute(
        """
        SELECT id, posted_at, duplicate_of, char_length(description), ghost_score, ghost_reasons
        FROM jobs WHERE last_seen_at >= %s
        """,
        (run_started,),
    ).fetchall()

    updates, flagged = [], 0
    for job_id, posted_at, duplicate_of, n_chars, old_score, old_reasons in rows:
        score, reasons = score_ghost(
            posted_at=posted_at, now=now, duplicate_of=duplicate_of, description_chars=n_chars
        )
        flagged += score > 0
        if old_score is None or abs(old_score - score) > 1e-6 or list(old_reasons or []) != reasons:
            updates.append((score, reasons, job_id))

    if updates:
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                "UPDATE jobs SET ghost_score = %s, ghost_reasons = %s WHERE id = %s", updates
            )
    return flagged


def _finish_run(conn: psycopg.Connection, s: IngestSummary) -> None:
    try:
        conn.execute(
            """
            UPDATE ingest_runs SET
                finished_at = now(), fetched = %s, inserted = %s, updated = %s,
                deactivated = %s, embedded = 0, errors = %s,
                boards_ok = %s, boards_failed = %s, duplicates = %s
            WHERE id = %s
            """,
            (s.fetched, s.inserted, s.updated, s.deactivated, s.errors,
             s.boards_ok, s.boards_failed, s.duplicates, s.run_id),
        )
    except psycopg.Error:
        logger.exception("could not record ingest run %s", s.run_id)
