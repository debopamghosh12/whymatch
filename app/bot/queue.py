"""match_requests as a Postgres job queue.

Workers claim with one UPDATE ... WHERE id = (SELECT ... FOR UPDATE SKIP LOCKED LIMIT 1):
a row locked by another worker's claim is skipped, so two workers never take the same
request. Claim order: due requests only (run_after <= now), on-demand before nightly,
then oldest first.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import psycopg

KINDS = ("on_demand", "nightly")
STALE_AFTER_MIN = 30  # a request "running" this long is from a crashed worker
MAX_ATTEMPTS = 3


@dataclass(frozen=True)
class MatchRequest:
    id: int
    user_id: int
    kind: str
    attempts: int
    created_at: datetime


@dataclass(frozen=True)
class Enqueued:
    request_id: int
    position: int  # 1 = next to run
    created: bool  # False: the user already had a request waiting


def _priority(col: str = "kind") -> str:
    return f"CASE {col} WHEN 'on_demand' THEN 0 ELSE 1 END"


def enqueue(conn: psycopg.Connection, user_id: int, kind: str = "on_demand",
            run_after: datetime | None = None) -> Enqueued:
    """Add a request, unless the user already has one of this kind queued or running."""
    if kind not in KINDS:
        raise ValueError(f"unknown request kind {kind!r}")
    with conn.transaction():
        # serialise enqueues for one user so two quick /matches don't both insert
        conn.execute("SELECT id FROM users WHERE id = %s FOR UPDATE", (user_id,))
        row = conn.execute(
            """SELECT id FROM match_requests WHERE user_id = %s AND kind = %s
               AND status IN ('queued', 'running') ORDER BY id LIMIT 1""",
            (user_id, kind),
        ).fetchone()
        created = row is None
        if created:
            row = conn.execute(
                """INSERT INTO match_requests (user_id, kind, run_after)
                   VALUES (%s, %s, COALESCE(%s, now())) RETURNING id""",
                (user_id, kind, run_after),
            ).fetchone()
    return Enqueued(row[0], queue_position(conn, row[0]), created)


def pending_request(conn: psycopg.Connection, user_id: int, kind: str) -> tuple[int, str] | None:
    """(id, status) of this user's queued or running request of this kind, if any."""
    row = conn.execute(
        """SELECT id, status FROM match_requests WHERE user_id = %s AND kind = %s
           AND status IN ('queued', 'running') ORDER BY id LIMIT 1""",
        (user_id, kind),
    ).fetchone()
    return (row[0], row[1]) if row else None


def pending(conn: psycopg.Connection, user_id: int, kind: str) -> int | None:
    """Id of this user's queued or running request of this kind, if any."""
    found = pending_request(conn, user_id, kind)
    return found[0] if found else None


def queue_position(conn: psycopg.Connection, request_id: int) -> int:
    """1 + requests that will run before this one (running ones included)."""
    row = conn.execute(
        f"""SELECT 1
                 + (SELECT count(*) FROM match_requests WHERE status = 'running' AND id <> r.id)
                 + (SELECT count(*) FROM match_requests o
                    WHERE o.status = 'queued' AND o.id <> r.id AND o.run_after <= now()
                      AND ({_priority('o.kind')}, o.id) < ({_priority('r.kind')}, r.id))
            FROM match_requests r WHERE r.id = %s""",
        (request_id,),
    ).fetchone()
    return int(row[0]) if row else 0


def on_demand_count(conn: psycopg.Connection, user_id: int, hours: int = 24) -> int:
    """On-demand requests in the last `hours`. Failed ones don't count (our fault, not theirs),
    including fail_reason 'quota' (we were at capacity)."""
    return conn.execute(
        """SELECT count(*) FROM match_requests WHERE user_id = %s AND kind = 'on_demand'
           AND status <> 'failed' AND created_at > now() - make_interval(hours => %s)""",
        (user_id, hours),
    ).fetchone()[0]


def claim(conn: psycopg.Connection) -> MatchRequest | None:
    row = conn.execute(
        f"""UPDATE match_requests SET status = 'running', started_at = now(), attempts = attempts + 1
            WHERE id = (
                SELECT id FROM match_requests
                WHERE status = 'queued' AND run_after <= now()
                ORDER BY {_priority()}, id
                FOR UPDATE SKIP LOCKED
                LIMIT 1)
            AND status = 'queued'
            RETURNING id, user_id, kind, attempts, created_at"""
    ).fetchone()
    return MatchRequest(*row) if row else None


def finish(conn: psycopg.Connection, request_id: int, *, run_id: int | None, profile_hash: str | None,
           delivered: int) -> None:
    conn.execute(
        """UPDATE match_requests SET status = 'done', finished_at = now(), run_id = %s,
                  profile_hash = %s, delivered = %s, error = NULL
           WHERE id = %s""",
        (run_id, profile_hash, delivered, request_id),
    )


def fail(conn: psycopg.Connection, request_id: int, error: str, reason: str | None = None) -> None:
    """`reason`: a short category, e.g. 'quota' (all LLM daily quotas used up)."""
    conn.execute(
        """UPDATE match_requests SET status = 'failed', finished_at = now(), error = %s, fail_reason = %s
           WHERE id = %s""",
        (error[:1000], reason, request_id),
    )


def retry_later(conn: psycopg.Connection, request_id: int, run_after: datetime, error: str) -> None:
    """Back to the queue (e.g. a nightly run that hit the LLM quota), due at `run_after`."""
    conn.execute(
        """UPDATE match_requests SET status = 'queued', started_at = NULL, run_after = %s, error = %s
           WHERE id = %s""",
        (run_after, error[:1000], request_id),
    )


def requeue_stale(conn: psycopg.Connection, older_than_min: int = STALE_AFTER_MIN,
                  max_attempts: int = MAX_ATTEMPTS) -> int:
    """Requests left 'running' by a crashed worker: queue again, or fail after max_attempts."""
    conn.execute(
        """UPDATE match_requests SET status = 'failed', finished_at = now(),
                  error = 'worker stopped while running it (too many attempts)'
           WHERE status = 'running' AND started_at < now() - make_interval(mins => %s)
             AND attempts >= %s""",
        (older_than_min, max_attempts),
    )
    return conn.execute(
        """UPDATE match_requests SET status = 'queued', started_at = NULL
           WHERE status = 'running' AND started_at < now() - make_interval(mins => %s)""",
        (older_than_min,),
    ).rowcount
