"""Users, profiles, delivered matches and agent memory (migration 009).

All functions take a psycopg connection; callers choose autocommit or a transaction.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from app.profile import Profile


@dataclass(frozen=True)
class User:
    id: int
    chat_id: int
    name: str | None
    paused: bool
    consent_at: datetime | None
    state: dict[str, Any]


_USER_COLS = "id, telegram_chat_id, name, paused, consent_at, state"


def get_user(conn: psycopg.Connection, chat_id: int) -> User | None:
    row = conn.execute(f"SELECT {_USER_COLS} FROM users WHERE telegram_chat_id = %s", (chat_id,)).fetchone()
    return User(*row) if row else None


def get_user_by_id(conn: psycopg.Connection, user_id: int) -> User | None:
    row = conn.execute(f"SELECT {_USER_COLS} FROM users WHERE id = %s", (user_id,)).fetchone()
    return User(*row) if row else None


def create_user(conn: psycopg.Connection, chat_id: int, name: str | None) -> User:
    """Called when the user taps the consent button: nothing is stored before that."""
    row = conn.execute(
        f"""INSERT INTO users (telegram_chat_id, name, consent_at) VALUES (%s, %s, now())
            ON CONFLICT (telegram_chat_id) DO UPDATE
                SET consent_at = COALESCE(users.consent_at, now()), last_active_at = now()
            RETURNING {_USER_COLS}""",
        (chat_id, name),
    ).fetchone()
    return User(*row)


def touch(conn: psycopg.Connection, user_id: int) -> None:
    conn.execute("UPDATE users SET last_active_at = now() WHERE id = %s", (user_id,))


def set_state(conn: psycopg.Connection, user_id: int, state: dict[str, Any]) -> None:
    conn.execute("UPDATE users SET state = %s WHERE id = %s", (Jsonb(state), user_id))


def set_paused(conn: psycopg.Connection, user_id: int, paused: bool) -> None:
    conn.execute("UPDATE users SET paused = %s WHERE id = %s", (paused, user_id))


def active_user_ids(conn: psycopg.Connection) -> list[int]:
    """Consented, not paused, with a profile: who gets nightly matches."""
    rows = conn.execute(
        """SELECT u.id FROM users u JOIN profiles p ON p.user_id = u.id
           WHERE u.consent_at IS NOT NULL AND NOT u.paused ORDER BY u.id"""
    ).fetchall()
    return [r[0] for r in rows]


# --- profiles ---------------------------------------------------------------

def get_profile(conn: psycopg.Connection, user_id: int) -> tuple[Profile, int] | None:
    row = conn.execute("SELECT profile, version FROM profiles WHERE user_id = %s", (user_id,)).fetchone()
    return (Profile.model_validate(row[0]), row[1]) if row else None


def save_profile(conn: psycopg.Connection, user_id: int, profile: Profile,
                 resume_text: str | None = None) -> int:
    """Insert or replace; bumps the version. A None resume_text keeps the stored one."""
    row = conn.execute(
        """INSERT INTO profiles (user_id, profile, resume_text) VALUES (%s, %s, %s)
           ON CONFLICT (user_id) DO UPDATE
               SET profile = EXCLUDED.profile,
                   resume_text = COALESCE(EXCLUDED.resume_text, profiles.resume_text),
                   version = profiles.version + 1,
                   updated_at = now()
           RETURNING version""",
        (user_id, Jsonb(profile.model_dump(mode="json")), resume_text),
    ).fetchone()
    return row[0]


# --- deliveries ---------------------------------------------------------------

def delivered_job_ids(conn: psycopg.Connection, user_id: int) -> list[int]:
    return [r[0] for r in conn.execute("SELECT job_id FROM delivered_matches WHERE user_id = %s", (user_id,))]


def record_delivery(conn: psycopg.Connection, user_id: int, job_id: int, run_id: int | None,
                    request_id: int | None, details: dict[str, Any]) -> int | None:
    """Row id, or None if this job was already delivered to this user (never send twice)."""
    row = conn.execute(
        """INSERT INTO delivered_matches (user_id, job_id, run_id, request_id, details)
           VALUES (%s, %s, %s, %s, %s)
           ON CONFLICT (user_id, job_id) DO NOTHING RETURNING id""",
        (user_id, job_id, run_id, request_id, Jsonb(details)),
    ).fetchone()
    return row[0] if row else None


def recent_deliveries(conn: psycopg.Connection, user_id: int, limit: int = 10) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT id, job_id, details, feedback, delivered_at FROM delivered_matches
           WHERE user_id = %s ORDER BY delivered_at DESC, id DESC LIMIT %s""",
        (user_id, limit),
    ).fetchall()
    return [{"id": r[0], "job_id": r[1], "details": r[2], "feedback": r[3], "delivered_at": r[4]} for r in rows]


def get_delivery(conn: psycopg.Connection, user_id: int, job_id: int) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT id, job_id, details, feedback FROM delivered_matches WHERE user_id = %s AND job_id = %s",
        (user_id, job_id),
    ).fetchone()
    return {"id": row[0], "job_id": row[1], "details": row[2], "feedback": row[3]} if row else None


def set_feedback(conn: psycopg.Connection, user_id: int, value: str, *, delivered_id: int | None = None,
                 job_id: int | None = None) -> dict[str, Any] | None:
    """Feedback on one of this user's deliveries (by row id or job id). Returns the row, or None."""
    if value not in ("up", "down"):
        raise ValueError(f"feedback must be up or down, got {value!r}")
    row = conn.execute(
        """UPDATE delivered_matches SET feedback = %s, feedback_at = now()
           WHERE user_id = %s AND (id = %s OR job_id = %s)
           RETURNING id, job_id, details""",
        (value, user_id, delivered_id, job_id),
    ).fetchone()
    return {"id": row[0], "job_id": row[1], "details": row[2]} if row else None


# --- agent memory ---------------------------------------------------------------

def get_memory(conn: psycopg.Connection, user_id: int) -> tuple[list[dict[str, str]], str]:
    row = conn.execute("SELECT turns, summary FROM agent_memory WHERE user_id = %s", (user_id,)).fetchone()
    return (row[0], row[1]) if row else ([], "")


def save_memory(conn: psycopg.Connection, user_id: int, turns: list[dict[str, str]], summary: str) -> None:
    conn.execute(
        """INSERT INTO agent_memory (user_id, turns, summary) VALUES (%s, %s, %s)
           ON CONFLICT (user_id) DO UPDATE SET turns = EXCLUDED.turns, summary = EXCLUDED.summary,
                                               updated_at = now()""",
        (user_id, Jsonb(turns), summary),
    )


# --- /delete ---------------------------------------------------------------------

def delete_user(conn: psycopg.Connection, user_id: int) -> dict[str, int]:
    """Remove every row about this user, in one transaction.

    users cascades to profiles, match_requests, delivered_matches and agent_memory. The
    engine's match_runs (query text built from the profile) and rerank cache rows (keyed
    by profile hash) don't reference users, so they are found via the user's requests.
    """
    with conn.transaction():
        prof = get_profile(conn, user_id)
        hashes = {r[0] for r in conn.execute(
            "SELECT DISTINCT profile_hash FROM match_requests WHERE user_id = %s AND profile_hash IS NOT NULL",
            (user_id,))}
        if prof:
            hashes.add(prof[0].profile_hash())
        run_ids = {r[0] for r in conn.execute(
            """SELECT run_id FROM match_requests WHERE user_id = %s AND run_id IS NOT NULL
               UNION SELECT run_id FROM delivered_matches WHERE user_id = %s AND run_id IS NOT NULL""",
            (user_id, user_id))}
        counts = {
            "match_runs": conn.execute("DELETE FROM match_runs WHERE id = ANY(%s)", (list(run_ids),)).rowcount,
            "llm_rerank_cache": conn.execute("DELETE FROM llm_rerank_cache WHERE profile_hash = ANY(%s)",
                                             (list(hashes),)).rowcount,
        }
        for table in ("profiles", "match_requests", "delivered_matches", "agent_memory"):
            counts[table] = conn.execute(f"SELECT count(*) FROM {table} WHERE user_id = %s",
                                         (user_id,)).fetchone()[0]
        counts["users"] = conn.execute("DELETE FROM users WHERE id = %s", (user_id,)).rowcount
    return counts
