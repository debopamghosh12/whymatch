from fastapi.testclient import TestClient

from app.main import create_app, get_db_ping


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
