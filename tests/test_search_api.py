import pytest
from fastapi.testclient import TestClient

import app.api.search as search_api
from app.db import get_connection
from app.embeddings import FakeEmbedder
from app.embeddings.indexer import embed_pending
from app.ingest.pipeline import run_ingest
from app.main import create_app
from app.migrate import migrate
from app.retrieval.hybrid import SearchFilters
from tests.fakes.fake_source import FakeJobSource, make_posting


def _client(get_db, embedder=None):
    app = create_app()
    app.dependency_overrides[search_api.get_db] = get_db
    app.dependency_overrides[search_api.get_search_embedder] = lambda: embedder or FakeEmbedder()
    return TestClient(app)


def _no_db():
    yield None


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"query": ""},
        {"query": "x", "seniority": ["ceo"]},
        {"query": "x", "countries": ["IND"]},
        {"query": "x", "limit": 0},
        {"query": "x", "limit": 51},
        {"query": "x", "mode": "bm25"},
        {"query": "x", "max_years_exp": -1},
        {"query": "x", "functions": ["hr"]},
    ],
)
def test_invalid_requests_rejected(body):
    assert _client(_no_db).post("/search", json=body).status_code == 422


def test_request_maps_to_hybrid_search(monkeypatch):
    calls = []

    def fake_search(conn, embedder, query, filters, **kw):
        calls.append((query, filters, kw))
        return []

    monkeypatch.setattr(search_api, "hybrid_search", fake_search)
    resp = _client(_no_db).post("/search", json={
        "query": "python backend", "countries": ["in"], "remote_ok": True,
        "seniority": ["intern", "entry"], "max_years_exp": 2, "exclude_companies": ["Acme"],
        "functions": ["engineering"], "include_stretch_roles": True,
        "limit": 5, "per_company": 3, "mode": "text",
    })

    assert resp.status_code == 200
    assert resp.json() == {"query": "python backend", "searched_as": "python backend", "mode": "text",
                           "count": 0, "results": []}
    query, filters, kw = calls[0]
    assert query == "python backend"
    assert filters == SearchFilters(countries=["IN"], remote_ok=True, seniority=["intern", "entry"],
                                    max_years_exp=2, exclude_companies=["Acme"], functions=["engineering"],
                                    include_stretch_roles=True)
    assert kw["limit"] == 5 and kw["per_company"] == 3 and kw["mode"] == "text"


@pytest.mark.db
def test_search_end_to_end(fresh_db):
    migrate(fresh_db)
    with get_connection(fresh_db, autocommit=True) as conn:
        run_ingest(conn, [FakeJobSource("a", [
            make_posting("py", title="Python Backend Engineer", company="Acme"),
            make_posting("fe", title="React Frontend Engineer", company="Beta",
                         description="Build React and TypeScript UIs. " * 20),
            make_posting("us", title="Python Backend Engineer, US", company="Gamma", country="US",
                         location="New York"),
        ])], delay_s=0)
        embed_pending(conn, FakeEmbedder())

    def db():
        with get_connection(fresh_db) as c:
            yield c

    resp = _client(db).post("/search", json={"query": "python backend india", "countries": ["IN"], "limit": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["searched_as"] == "python backend"
    assert body["count"] == len(body["results"]) >= 1
    top = body["results"][0]
    assert top["title"] == "Python Backend Engineer" and top["country"] == "IN"
    assert top["text_rank"] == 1 and top["vector_rank"] == 1
    assert all(r["country"] == "IN" for r in body["results"])
    assert set(top) >= {"id", "company", "location", "seniority", "min_years_exp", "url", "score",
                        "text_rank", "vector_rank", "group_locations", "posted_at", "ghost_score",
                        "job_function"}
    assert top["job_function"] == "engineering"
