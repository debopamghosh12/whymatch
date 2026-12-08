import uuid

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from pydantic import ValidationError

from app.config import Settings


@pytest.fixture(scope="session")
def db_dsn() -> str:
    """DSN of the compose Postgres; skips the test if it isn't configured/reachable."""
    try:
        dsn = Settings().database_url
    except ValidationError:
        pytest.skip("DATABASE_URL not set")
    try:
        psycopg.connect(dsn, connect_timeout=2).close()
    except psycopg.OperationalError:
        pytest.skip("compose Postgres not reachable")
    return dsn


@pytest.fixture
def fresh_db(db_dsn: str):
    """A brand-new, empty database (dropped afterwards). Yields its DSN."""
    name = f"whymatch_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(db_dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    try:
        yield make_conninfo(db_dsn, dbname=name)
    finally:
        with psycopg.connect(db_dsn, autocommit=True) as admin:
            admin.execute(
                sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
            )
