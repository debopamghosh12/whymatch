import os
import uuid

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from pydantic import ValidationError

from app.config import Settings


def pytest_configure(config):
    # Belt and braces for "tests run offline": unless slow tests were requested,
    # any accidental attempt to load a real Hugging Face model fails fast
    # instead of downloading it.
    if not config.getoption("--runslow"):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", help="run @pytest.mark.slow tests (real model)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="slow: needs the real model; run with --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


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
