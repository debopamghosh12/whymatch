import psycopg
import pytest
from pydantic import ValidationError

from app import db
from app.config import Settings


class FakeConn:
    def __init__(self):
        self.executed = []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True
        return False

    def execute(self, sql):
        self.executed.append(sql)


@pytest.fixture
def fake_connect(monkeypatch):
    calls = {"dsn": None, "kwargs": None, "registered": []}
    conn = FakeConn()

    def connect(dsn, **kwargs):
        calls["dsn"], calls["kwargs"] = dsn, kwargs
        return conn

    monkeypatch.setattr(db.psycopg, "connect", connect)
    monkeypatch.setattr(db, "register_vector", lambda c: calls["registered"].append(c))
    return conn, calls


def test_get_connection_registers_pgvector_and_closes(fake_connect):
    conn, calls = fake_connect

    with db.get_connection("postgresql://x") as c:
        assert c is conn
        assert calls["registered"] == [conn]
        assert not conn.closed

    assert conn.closed
    assert calls["dsn"] == "postgresql://x"
    assert calls["kwargs"]["connect_timeout"] == db.CONNECT_TIMEOUT_S


def test_get_connection_defaults_to_settings(fake_connect, monkeypatch):
    _, calls = fake_connect

    class S:
        database_url = "postgresql://from-settings"

    monkeypatch.setattr(db, "get_settings", lambda: S)
    with db.get_connection():
        pass
    assert calls["dsn"] == "postgresql://from-settings"


def test_ping_runs_select_1(fake_connect, monkeypatch):
    conn, _ = fake_connect
    monkeypatch.setattr(db, "get_settings", lambda: type("S", (), {"database_url": "x"}))
    db.ping()
    assert conn.executed == ["SELECT 1"]


@pytest.mark.db
def test_real_db_roundtrips_vector():
    try:
        dsn = Settings().database_url
    except ValidationError:
        pytest.skip("DATABASE_URL not set")
    try:
        psycopg.connect(dsn, connect_timeout=2).close()
    except psycopg.OperationalError:
        pytest.skip("compose Postgres not reachable")

    with db.get_connection(dsn) as conn:
        row = conn.execute("SELECT '[1,2,3]'::vector").fetchone()
    assert list(row[0]) == [1.0, 2.0, 3.0]
