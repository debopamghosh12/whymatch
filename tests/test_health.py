import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.main import create_app, get_db_ping


@pytest.mark.parametrize("flag", [True, False])
def test_startup_migrations_behind_flag(monkeypatch, flag):
    calls = []

    class S:
        run_migrations_on_startup = flag
        database_url = "postgresql://fake"

    monkeypatch.setattr(main_module, "get_settings", lambda: S)
    monkeypatch.setattr(main_module, "run_migrations", lambda dsn: calls.append(dsn) or [])

    with TestClient(create_app()):  # entering runs the lifespan
        pass

    assert calls == (["postgresql://fake"] if flag else [])


def test_startup_fails_if_migrations_fail(monkeypatch):
    class S:
        run_migrations_on_startup = True
        database_url = "postgresql://fake"

    def boom(dsn):
        raise RuntimeError("bad migration")

    monkeypatch.setattr(main_module, "get_settings", lambda: S)
    monkeypatch.setattr(main_module, "run_migrations", boom)

    with pytest.raises(RuntimeError, match="bad migration"):
        with TestClient(create_app()):
            pass


def _client(ping) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_db_ping] = lambda: ping
    return TestClient(app)


def test_health_ok_when_db_reachable():
    resp = _client(lambda: None).get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "db": "ok"}


def test_health_503_when_db_down():
    def boom():
        raise ConnectionError("password=secret host=db")

    resp = _client(boom).get("/health")
    assert resp.status_code == 503
    assert resp.json() == {"status": "degraded", "db": "error"}
    assert "secret" not in resp.text  # never leak connection details
