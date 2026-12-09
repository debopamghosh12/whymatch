"""Ingest run: fetch each board, upsert jobs, deactivate missing ones, link
multi-location listings and reposts, score ghost jobs, and record an ingest_runs row.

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

from app.ingest.companies import display_company
from app.ingest.geo import infer_country, infer_regions
from app.ingest.ghost import score_ghost
from app.ingest.listings import Link, ListingRow, link_listings
from app.ingest.job_function import job_function
from app.ingest.seniority import classify
from app.ingest.normalize import JobPosting
from app.ingest.sources.base import JobSource

logger = logging.getLogger(__name__)

# Columns compared to decide whether an existing row actually changed.
_TRACKED = (
    "company", "title", "location", "country", "is_remote", "description", "url", "posted_at",
    "department", "content_hash",
)

_SELECT_EXISTING = f"""
SELECT source_job_id, id, board, is_active, {", ".join(_TRACKED)}
FROM jobs WHERE source = %s AND source_job_id = ANY(%s)
"""

_INSERT = f"""
INSERT INTO jobs (source, board, source_job_id, {", ".join(_TRACKED)})
VALUES (%(source)s, %(board)s, %(source_job_id)s, {", ".join(f"%({c})s" for c in _TRACKED)})
"""

# RHS expressions see the OLD row. The embedding (built from title, company,
# location and description; see app/embeddings/job_text.py) is kept only if none
# of those changed. company/title/description are covered by content_hash.
_KEEP_EMBEDDING = "content_hash = %(content_hash)s AND location IS NOT DISTINCT FROM %(location)s"
_UPDATE = f"""
UPDATE jobs SET
    board = %(board)s,
    embedding       = CASE WHEN {_KEEP_EMBEDDING} THEN embedding END,
    embedding_model = CASE WHEN {_KEEP_EMBEDDING} THEN embedding_model END,
    embedded_at     = CASE WHEN {_KEEP_EMBEDDING} THEN embedded_at END,
    {", ".join(f"{c} = %({c})s" for c in _TRACKED if c != "content_hash")},
    content_hash = %(content_hash)s,
    is_active = TRUE,
    last_seen_at = now()
WHERE id = %(id)s
"""

_DEACTIVATE = """
UPDATE jobs SET is_active = FALSE
WHERE board = %s AND is_active AND last_seen_at < %s
"""

# Rows whose links may need (re)computing: shared hashes, plus rows that are linked
# now but whose hash may have become unique.
_SELECT_LINKABLE = """
SELECT id, content_hash, is_active, COALESCE(posted_at, first_seen_at), first_seen_at, last_seen_at,
       group_id, duplicate_of
FROM jobs
WHERE content_hash IN (SELECT content_hash FROM jobs GROUP BY content_hash HAVING count(*) > 1)
   OR group_id IS NOT NULL
   OR duplicate_of IS NOT NULL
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
    grouped: int = 0  # rows newly linked into a multi-location group this run
    ghost_flagged: int = 0  # active jobs with ghost_score > 0 after this run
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
        derived = refresh_derived(conn, now=now)
        summary.duplicates, summary.grouped, summary.ghost_flagged = (
            derived.new_reposts, derived.new_grouped, derived.ghost_flagged,
        )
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


@dataclass
class DerivedStats:
    new_reposts: int = 0
    new_grouped: int = 0
    ghost_flagged: int = 0
    ghost_rescored: int = 0
    classified: int = 0  # rows whose seniority/years/function/regions changed
    renamed: int = 0  # rows whose company_display changed


def refresh_derived(conn: psycopg.Connection, *, now: datetime | None = None) -> DerivedStats:
    """Recompute repost/group links and ghost scores for the whole table.

    Runs at the end of every ingest; also used by scripts/backfill.py.
    """
    stats = DerivedStats()
    stats.classified = _classify_jobs(conn)
    stats.renamed = _display_names(conn)
    stats.new_reposts, stats.new_grouped = _link_listings(conn)
    stats.ghost_flagged, stats.ghost_rescored = _score_ghosts(conn, now or datetime.now(UTC))
    return stats


def backfill_countries(conn: psycopg.Connection) -> int:
    """Fill jobs.country from the location text where it is NULL. Returns rows set."""
    rows = conn.execute("SELECT id, location FROM jobs WHERE country IS NULL").fetchall()
    updates = [(code, job_id) for job_id, loc in rows if (code := infer_country(loc))]
    if updates:
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany("UPDATE jobs SET country = %s WHERE id = %s", updates)
    return len(updates)


def _classify_jobs(conn: psycopg.Connection) -> int:
    """(Re)derive seniority, min_years_exp, job_function and remote_regions for every row.

    Cheap (regex only), so it runs over the whole table and picks up rule changes.
    """
    rows = conn.execute(
        """SELECT id, title, description, department, location,
                  seniority, min_years_exp, job_function, remote_regions FROM jobs"""
    ).fetchall()
    updates = []
    for job_id, title, description, department, location, *old in rows:
        level, years = classify(title, description)
        new = (level, years, job_function(title, department), infer_regions(location) or None)
        if new != (old[0], old[1], old[2], old[3]):
            updates.append((*new, job_id))
    if updates:
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                """UPDATE jobs SET seniority = %s, min_years_exp = %s, job_function = %s,
                                  remote_regions = %s WHERE id = %s""",
                updates,
            )
    return len(updates)


def _display_names(conn: psycopg.Connection) -> int:
    """Set jobs.company_display from jobs.company (one row per distinct name)."""
    rows = conn.execute("SELECT DISTINCT company FROM jobs").fetchall()
    changed = 0
    with conn.transaction():
        for (company,) in rows:
            changed += conn.execute(
                """UPDATE jobs SET company_display = %s
                   WHERE company = %s AND company_display IS DISTINCT FROM %s""",
                (display_company(company), company, display_company(company)),
            ).rowcount
    return changed


def _link_listings(conn: psycopg.Connection) -> tuple[int, int]:
    rows = conn.execute(_SELECT_LINKABLE).fetchall()
    links = link_listings(
        ListingRow(id=r[0], content_hash=r[1], is_active=r[2], posted=r[3], first_seen=r[4], last_seen=r[5])
        for r in rows
    )
    updates, new_reposts, new_grouped = [], 0, 0
    for job_id, *_, old_group, old_dup in rows:
        link = links.get(job_id, Link())
        if (old_group, old_dup) == (link.group_id, link.duplicate_of):
            continue
        updates.append((link.group_id, link.duplicate_of, job_id))
        new_reposts += link.duplicate_of is not None and link.duplicate_of != old_dup
        new_grouped += link.group_id is not None and old_group is None
    if updates:
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany("UPDATE jobs SET group_id = %s, duplicate_of = %s WHERE id = %s", updates)
    return new_reposts, new_grouped


def _score_ghosts(conn: psycopg.Connection, now: datetime) -> tuple[int, int]:
    """Re-score every job (links can change for rows not seen this run)."""
    rows = conn.execute(
        """
        SELECT id, is_active, posted_at, duplicate_of, char_length(description),
               ghost_score, ghost_reasons
        FROM jobs
        """
    ).fetchall()

    updates, flagged = [], 0
    for job_id, is_active, posted_at, duplicate_of, n_chars, old_score, old_reasons in rows:
        score, reasons = score_ghost(
            posted_at=posted_at, now=now, duplicate_of=duplicate_of, description_chars=n_chars
        )
        flagged += is_active and score > 0
        if old_score is None or abs(old_score - score) > 1e-6 or list(old_reasons or []) != reasons:
            updates.append((score, reasons, job_id))

    if updates:
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                "UPDATE jobs SET ghost_score = %s, ghost_reasons = %s WHERE id = %s", updates
            )
    return flagged, len(updates)


def _finish_run(conn: psycopg.Connection, s: IngestSummary) -> None:
    try:
        conn.execute(
            """
            UPDATE ingest_runs SET
                finished_at = now(), fetched = %s, inserted = %s, updated = %s,
                deactivated = %s, embedded = 0, errors = %s,
                boards_ok = %s, boards_failed = %s, duplicates = %s, grouped = %s
            WHERE id = %s
            """,
            (s.fetched, s.inserted, s.updated, s.deactivated, s.errors,
             s.boards_ok, s.boards_failed, s.duplicates, s.grouped, s.run_id),
        )
    except psycopg.Error:
        logger.exception("could not record ingest run %s", s.run_id)
