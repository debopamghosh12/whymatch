"""Pipeline tests. Offline guard checks first; the rest run against a fresh DB."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from app.db import get_connection
from app.ingest.ghost import GHOST_WEIGHTS
from app.ingest.pipeline import backfill_countries, refresh_derived, run_ingest
from app.migrate import migrate
from tests.fakes.fake_source import FakeJobSource, make_posting


def test_requires_autocommit_connection():
    class NotAutocommit:
        autocommit = False

    with pytest.raises(ValueError, match="autocommit"):
        run_ingest(NotAutocommit(), [])


# --- DB-backed ------------------------------------------------------------------


@pytest.fixture
def conn(fresh_db):
    migrate(fresh_db)
    with get_connection(fresh_db, autocommit=True) as c:
        yield c


def _run(conn, *sources, **kw):
    return run_ingest(conn, list(sources), delay_s=0, **kw)


def _job(conn, source_job_id, source="fake"):
    row = conn.execute(
        """SELECT id, board, is_active, first_seen_at, last_seen_at, duplicate_of,
                  ghost_score, ghost_reasons, content_hash, embedding, description, group_id
           FROM jobs WHERE source = %s AND source_job_id = %s""",
        (source, source_job_id),
    ).fetchone()
    assert row is not None, f"job {source_job_id} not found"
    keys = ("id", "board", "is_active", "first_seen_at", "last_seen_at", "duplicate_of",
            "ghost_score", "ghost_reasons", "content_hash", "embedding", "description", "group_id")
    return dict(zip(keys, row))


@pytest.mark.db
def test_first_run_inserts_and_records_run(conn):
    a = FakeJobSource("a", [make_posting("1"), make_posting("2")])
    b = FakeJobSource("b", [make_posting("3")])

    s = _run(conn, a, b)

    assert (s.boards_ok, s.boards_failed) == (2, 0)
    assert (s.fetched, s.inserted, s.updated, s.deactivated, s.duplicates) == (3, 3, 0, 0, 0)
    assert _job(conn, "1")["board"] == "fake:a"
    assert _job(conn, "3")["board"] == "fake:b"

    run = conn.execute(
        """SELECT finished_at IS NOT NULL, fetched, inserted, updated, deactivated, embedded,
                  errors, boards_ok, boards_failed, duplicates
           FROM ingest_runs WHERE id = %s""",
        (s.run_id,),
    ).fetchone()
    assert run == (True, 3, 3, 0, 0, 0, [], 2, 0, 0)


@pytest.mark.db
def test_rerun_without_changes_only_refreshes_last_seen(conn):
    src = FakeJobSource("a", [make_posting("1"), make_posting("2")])
    _run(conn, src)
    before = _job(conn, "1")

    s = _run(conn, src)

    assert (s.inserted, s.updated, s.unchanged, s.deactivated, s.duplicates) == (0, 0, 2, 0, 0)
    after = _job(conn, "1")
    assert after["first_seen_at"] == before["first_seen_at"]
    assert after["last_seen_at"] > before["last_seen_at"]
    assert after["is_active"]
    assert conn.execute("SELECT count(*) FROM jobs").fetchone()[0] == 2


@pytest.mark.db
def test_duplicate_ids_within_a_board_are_collapsed(conn):
    s = _run(conn, FakeJobSource("a", [make_posting("1"), make_posting("1", title="Renamed")]))
    assert s.inserted == 1
    assert conn.execute("SELECT title FROM jobs").fetchone()[0] == "Renamed"


@pytest.mark.db
def test_missing_job_is_deactivated_and_reactivated(conn):
    a = FakeJobSource("a", [make_posting("1"), make_posting("2")])
    b = FakeJobSource("b", [make_posting("3")])
    _run(conn, a, b)

    a.postings = [make_posting("1")]
    s = _run(conn, a, b)
    assert s.deactivated == 1
    assert _job(conn, "2")["is_active"] is False
    assert _job(conn, "1")["is_active"] and _job(conn, "3")["is_active"]

    a.postings = [make_posting("1"), make_posting("2")]
    s = _run(conn, a, b)
    assert (s.updated, s.deactivated) == (1, 0)
    assert _job(conn, "2")["is_active"] is True


@pytest.mark.db
def test_failed_board_is_skipped_not_deactivated(conn):
    a = FakeJobSource("a", [make_posting("1")])
    b = FakeJobSource("b", [make_posting("2")])
    _run(conn, a, b)

    a.error = ConnectionError("boom")
    b.postings = [make_posting("2"), make_posting("3")]
    s = _run(conn, a, b)

    assert (s.boards_ok, s.boards_failed) == (1, 1)
    assert s.inserted == 1 and s.deactivated == 0  # board b still processed
    assert _job(conn, "1")["is_active"] is True  # a's jobs untouched
    assert s.errors == ["fake:a: ConnectionError: boom"]
    errors, failed = conn.execute(
        "SELECT errors, boards_failed FROM ingest_runs WHERE id = %s", (s.run_id,)
    ).fetchone()
    assert errors == ["fake:a: ConnectionError: boom"] and failed == 1


@pytest.mark.db
def test_content_change_updates_and_clears_embedding(conn):
    src = FakeJobSource("a", [make_posting("1")])
    _run(conn, src)
    conn.execute("UPDATE jobs SET embedding = %s", (np.ones(384, dtype=np.float32),))

    _run(conn, src)  # unchanged -> embedding kept
    assert _job(conn, "1")["embedding"] is not None

    old_hash = _job(conn, "1")["content_hash"]
    src.postings = [make_posting("1", description=make_posting().description + "\n- Also Rust")]
    s = _run(conn, src)

    job = _job(conn, "1")
    assert s.updated == 1
    assert job["content_hash"] != old_hash
    assert job["embedding"] is None
    assert job["description"].endswith("- Also Rust")


@pytest.mark.db
def test_repost_gets_duplicate_of_oldest(conn):
    now = datetime.now(UTC)
    original = make_posting("100", title="Backend Engineer", posted_at=now - timedelta(days=20))
    src = FakeJobSource("a", [original])
    _run(conn, src)

    repost = replace(original, source_job_id="200", url="https://example.test/jobs/200",
                     posted_at=now - timedelta(days=1))
    third = replace(original, source_job_id="300", posted_at=now)
    src.postings = [repost, third]  # original taken down, reposted twice
    s = _run(conn, src)

    orig_row, repost_row, third_row = _job(conn, "100"), _job(conn, "200"), _job(conn, "300")
    assert s.duplicates == 2
    assert orig_row["duplicate_of"] is None and orig_row["is_active"] is False
    assert repost_row["duplicate_of"] == orig_row["id"]
    assert third_row["duplicate_of"] == orig_row["id"]
    # The two re-listings are themselves one multi-location card.
    assert s.grouped == 2
    assert repost_row["group_id"] == third_row["group_id"] == repost_row["id"]
    assert repost_row["ghost_score"] == pytest.approx(GHOST_WEIGHTS["repost"])
    assert repost_row["ghost_reasons"] == [f"repost of earlier listing (job {orig_row['id']})"]

    again = _run(conn, src)
    assert (again.duplicates, again.grouped) == (0, 0)  # already linked


@pytest.mark.db
def test_multi_location_listing_is_grouped_without_penalty(conn):
    now = datetime.now(UTC)
    blr = make_posting("blr", title="Backend Engineer", location="Bengaluru", posted_at=now - timedelta(days=5))
    hyd = replace(blr, source_job_id="hyd", location="Hyderabad", posted_at=now - timedelta(days=3))
    src = FakeJobSource("a", [blr, hyd])

    s = _run(conn, src)

    b, h = _job(conn, "blr"), _job(conn, "hyd")
    assert (s.duplicates, s.grouped) == (0, 2)
    assert b["group_id"] == h["group_id"] == b["id"]
    assert b["duplicate_of"] is None and h["duplicate_of"] is None
    assert b["ghost_score"] == h["ghost_score"] == 0.0

    # Bengaluru fills and is taken down: Hyderabad is NOT a repost, just ungrouped.
    src.postings = [hyd]
    s = _run(conn, src)
    h = _job(conn, "hyd")
    assert s.duplicates == 0
    assert h["group_id"] is None and h["duplicate_of"] is None and h["ghost_score"] == 0.0


@pytest.mark.db
def test_same_content_30_days_apart_is_repost(conn):
    now = datetime.now(UTC)
    old = make_posting("old", title="Backend Engineer", posted_at=now - timedelta(days=45))
    new = replace(old, source_job_id="new", posted_at=now - timedelta(days=2))
    s = _run(conn, FakeJobSource("a", [old, new]), now=now)

    assert (s.duplicates, s.grouped) == (1, 0)
    assert _job(conn, "new")["duplicate_of"] == _job(conn, "old")["id"]


@pytest.mark.db
def test_country_is_stored_and_tracked(conn):
    src = FakeJobSource("a", [make_posting("1", country="IN")])
    _run(conn, src)
    assert conn.execute("SELECT country FROM jobs").fetchone()[0] == "IN"

    src.postings = [make_posting("1", country="US")]
    assert _run(conn, src).updated == 1
    assert conn.execute("SELECT country FROM jobs").fetchone()[0] == "US"


@pytest.mark.db
def test_backfill_countries_and_rescore_existing_rows(conn):
    _run(conn, FakeJobSource("a", [make_posting("1", location="Gurgaon", country=None),
                                   make_posting("2", location="Remote", country=None)]))
    # Simulate rows scored under the old rules.
    conn.execute("UPDATE jobs SET ghost_score = 0.35, ghost_reasons = '{repost}'")

    assert backfill_countries(conn) == 1
    stats = refresh_derived(conn)

    rows = dict(conn.execute("SELECT source_job_id, country FROM jobs").fetchall())
    assert rows == {"1": "IN", "2": None}
    assert stats.ghost_rescored == 2
    assert conn.execute("SELECT max(ghost_score) FROM jobs").fetchone()[0] == 0.0


def test_country_check_constraint_shape():
    from app.migrate import DEFAULT_DIR
    sql = (DEFAULT_DIR / "004_groups_and_country.sql").read_text(encoding="utf-8")
    assert "^[A-Z]{2}$" in sql


@pytest.mark.db
def test_ghost_scoring(conn):
    now = datetime.now(UTC)
    src = FakeJobSource("a", [
        make_posting("fresh"),
        make_posting("stale-short", posted_at=now - timedelta(days=90), description="Join our talent pool."),
    ])
    s = _run(conn, src, now=now)

    fresh, ghost = _job(conn, "fresh"), _job(conn, "stale-short")
    assert fresh["ghost_score"] == 0.0 and fresh["ghost_reasons"] == []
    assert ghost["ghost_score"] == pytest.approx(GHOST_WEIGHTS["stale"] + GHOST_WEIGHTS["short_description"])
    assert ghost["ghost_reasons"] == [
        "posted 90 days ago (over 60)",
        "short description (21 chars, under 300)",
    ]
    assert s.ghost_flagged == 1


@pytest.mark.db
def test_polite_delay_between_boards(conn):
    sleeps = []
    boards = [FakeJobSource(n, [make_posting(n)]) for n in ("a", "b", "c")]
    run_ingest(conn, boards, delay_s=0.5, sleep=sleeps.append)
    assert sleeps == [0.5, 0.5]


@pytest.mark.db
def test_department_stored_and_jobs_classified(conn):
    src = FakeJobSource("a", [
        make_posting("1", title="Recruiter - Engineering", department="People"),
        make_posting("2", title="Associate", department="Engineering",
                     description="You have 0-1 years of experience. " + "x" * 300),
        make_posting("3", title="Golang Engineer", location="Remote, APAC", country=None, is_remote=True),
    ])
    s = _run(conn, src)
    assert s.inserted == 3
    rows = {r[0]: r[1:] for r in conn.execute(
        "SELECT source_job_id, department, job_function, seniority, min_years_exp, remote_regions FROM jobs")}
    assert rows["1"] == ("People", "recruiting", "unknown", None, None)
    assert rows["2"] == ("Engineering", "engineering", "entry", 0, None)
    assert rows["3"] == (None, "engineering", "unknown", None, ["apac"])

    # department is a tracked column: a change counts as an update and reclassifies
    src.postings[0] = make_posting("1", title="Associate", department="Sales")
    assert _run(conn, src).updated == 1
    assert conn.execute("SELECT job_function FROM jobs WHERE source_job_id = '1'").fetchone()[0] == "sales"

    # rule changes are picked up for every row by refresh_derived (scripts/backfill.py)
    conn.execute("UPDATE jobs SET job_function = 'other', remote_regions = NULL")
    assert refresh_derived(conn).classified == 3
