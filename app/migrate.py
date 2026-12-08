"""Tiny forward-only SQL migration runner.

Files in migrations/ named NNN_name.sql are applied in version order, each in its
own transaction, and recorded in schema_migrations with a checksum. A session-level
advisory lock makes concurrent runners (e.g. several app workers) safe.

Usage:  python -m app.migrate [--dsn DSN] [--dir PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import psycopg

logger = logging.getLogger(__name__)

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "migrations"
FILENAME_RE = re.compile(r"^(\d{3})_([a-z0-9_]+)\.sql$")
LOCK_KEY = 0x5748594D41544348 & 0x7FFFFFFFFFFFFFFF  # "WHYMATCH", fits in bigint

BOOTSTRAP_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version    TEXT PRIMARY KEY,
    name       TEXT        NOT NULL,
    checksum   TEXT        NOT NULL,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""


class MigrationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Migration:
    version: str
    name: str
    filename: str
    sql: str

    @property
    def checksum(self) -> str:
        # Normalise line endings so a CRLF checkout doesn't look like an edit.
        return hashlib.sha256(self.sql.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def discover(directory: Path = DEFAULT_DIR) -> list[Migration]:
    """Load *.sql files, validating names and rejecting duplicate versions."""
    if not directory.is_dir():
        raise MigrationError(f"migrations directory not found: {directory}")
    found: dict[str, Migration] = {}
    for path in directory.glob("*.sql"):
        match = FILENAME_RE.match(path.name)
        if not match:
            raise MigrationError(f"bad migration filename {path.name!r}; expected NNN_name.sql")
        version, name = match.groups()
        if version in found:
            raise MigrationError(
                f"duplicate migration version {version}: {found[version].filename}, {path.name}"
            )
        found[version] = Migration(version, name, path.name, path.read_text(encoding="utf-8"))
    return [found[v] for v in sorted(found)]


def plan(migrations: list[Migration], applied: dict[str, str]) -> list[Migration]:
    """Return migrations still to apply; fail if an applied file was edited."""
    by_version = {m.version: m for m in migrations}
    for version, checksum in applied.items():
        m = by_version.get(version)
        if m is None:
            logger.warning("applied migration %s has no file on disk", version)
        elif m.checksum != checksum:
            raise MigrationError(
                f"{m.filename} changed after it was applied; add a new migration instead"
            )
    return [m for m in migrations if m.version not in applied]


def migrate(dsn: str, directory: Path = DEFAULT_DIR) -> list[str]:
    """Apply pending migrations. Returns the filenames applied (empty if up to date)."""
    migrations = discover(directory)
    with psycopg.connect(dsn, autocommit=True, connect_timeout=10) as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (LOCK_KEY,))
        try:
            conn.execute(BOOTSTRAP_SQL)
            applied = dict(conn.execute("SELECT version, checksum FROM schema_migrations").fetchall())
            pending = plan(migrations, applied)
            for m in pending:
                logger.info("applying %s", m.filename)
                with conn.transaction():
                    conn.execute(m.sql)
                    conn.execute(
                        "INSERT INTO schema_migrations (version, name, checksum) VALUES (%s, %s, %s)",
                        (m.version, m.name, m.checksum),
                    )
            return [m.filename for m in pending]
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (LOCK_KEY,))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply pending SQL migrations.")
    parser.add_argument("--dsn", help="Postgres DSN (default: DATABASE_URL from env/.env)")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="migrations directory")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.dsn:
        dsn = args.dsn
    else:
        from app.config import get_settings

        dsn = get_settings().database_url

    try:
        applied = migrate(dsn, args.dir)
    except (MigrationError, psycopg.Error) as exc:
        print(f"migration failed: {exc}", file=sys.stderr)
        return 1
    print(f"applied {len(applied)} migration(s)" + (f": {', '.join(applied)}" if applied else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
