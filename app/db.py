from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from pgvector.psycopg import register_vector

from app.config import get_settings

CONNECT_TIMEOUT_S = 5


@contextmanager
def get_connection(
    dsn: str | None = None, *, autocommit: bool = False
) -> Iterator[psycopg.Connection]:
    """Open a connection with the pgvector type registered.

    Commits on clean exit, rolls back on exception, always closes.
    """
    dsn = dsn or get_settings().database_url
    with psycopg.connect(dsn, connect_timeout=CONNECT_TIMEOUT_S, autocommit=autocommit) as conn:
        register_vector(conn)
        yield conn


def ping() -> None:
    """Raise if the database is unreachable."""
    with get_connection() as conn:
        conn.execute("SELECT 1")
