"""Matching engine end to end on a throwaway DB, with FakeEmbedder and a FakeLLM
that answers per job id found in the prompt."""

import re

import pytest
from fastapi.testclient import TestClient

import app.api.match as match_api
import app.api.search as search_api
from app.db import get_connection
from app.embeddings import FakeEmbedder
from app.embeddings.indexer import embed_pending
from app.ingest.pipeline import run_ingest
from app.llm import FakeLLM
from app.main import create_app
from app.matching.engine import build_prompt, load_prompt, match_profile, trim_description
from app.migrate import migrate
from app.profile import Profile
from tests.fakes.fake_source import FakeJobSource, make_posting


JOB_TAG = re.compile(r'<job id="\d+">')


def _jd(topic: str, extra: str = "") -> str:
    return "\n".join([
        "About the role",
        f"- Build {topic} services in Python and FastAPI for Indian merchants",
        f"- Own the {topic} data model in PostgreSQL end to end",
        "- Work closely with product and design on new features",
        "- Strong fundamentals in data structures and algorithms",
        extra,
        "- Hybrid in Bengaluru with flexible hours and a learning budget",
    ])


POSTINGS = [
    make_posting("pay", title="Backend Engineer, Payments", company="Acme", description=_jd("payments")),
    make_posting("ord", title="Backend Engineer, Orders", company="Beta", description=_jd("orders")),
    make_posting("srch", title="Backend Engineer, Search", company="Gamma", description=_jd("search")),
    make_posting("night", title="Backend Engineer, Ops Tools", company="Delta",
                 description=_jd("ops tooling", "- Rotational night shift support is part of the role")),
    make_posting("risk", title="Backend Engineer, Risk", company="Epsilon", description=_jd("risk")),
]

PROFILE = Profile(
    target_roles=["backend engineer"], skills=["Python", "FastAPI", "PostgreSQL"], countries=["IN"],
    dealbreakers=["night shift"],
)

GOOD = [
    {"claim": "Python and FastAPI match the candidate", "quote": "Python and FastAPI"},  # 3 words: the minimum
    {"claim": "Owns a Postgres data model", "quote": "data model in PostgreSQL end to end"},
    {"claim": "Fundamentals matter", "quote": "Strong fundamentals in data structures and algorithms"},
]
BAD = [
    {"claim": "Invented", "quote": "You will lead a team of twenty engineers"},
    {"claim": "Also invented", "quote": "Equity and unlimited paid leave for everyone"},
]


@pytest.fixture
def db(fresh_db):
    migrate(fresh_db)
    with get_connection(fresh_db, autocommit=True) as conn:
        run_ingest(conn, [FakeJobSource("a", POSTINGS)], delay_s=0)
        embed_pending(conn, FakeEmbedder())
        ids = dict(conn.execute("SELECT source_job_id, id FROM jobs").fetchall())
        yield conn, ids


def responder(scores: dict[int, float], bad_first: set[int] = frozenset(), bad_always: set[int] = frozenset()):
    """Reply for every <job id> in the prompt. Jobs in bad_first get invented quotes the
    first time and good ones on the re-ask; bad_always get invented quotes every time."""

    def respond(prompt: str) -> dict:
        retry = "second attempt" in prompt
        results = []
        for job_id in map(int, re.findall(r'<job id="(\d+)">', prompt)):
            bad = job_id in bad_always or (job_id in bad_first and not retry)
            results.append({"job_id": job_id, "fit_score": scores.get(job_id, 5),
                            "reasons": BAD if bad else GOOD, "concerns": ["Pay not stated"]})
        return {"results": results}

    return respond


def test_prompt_contains_rules_profile_and_job_text():
    templates = load_prompt()
    from app.retrieval.hybrid import SearchHit
    hit = SearchHit(7, "Backend Engineer", "Acme", "Bengaluru", None, "IN", False, "entry", 0, "engineering",
                    None, None, 0.0, 0.03, 1, 1)
    from app.matching.engine import Candidate
    prompt = build_prompt(PROFILE, [Candidate(hit, "line one\n\nline two", "h")], templates)
    assert "VERBATIM" in prompt and "ONE line" in prompt
    assert '<job id="7">' in prompt and "line one\nline two" in prompt
    assert "Skills: Python, FastAPI, PostgreSQL" in prompt
    assert "second attempt" not in prompt
    again = build_prompt(PROFILE, [Candidate(hit, "x", "h")], templates, failed_quotes=["made up"])
    assert "second attempt" in again and '- "made up"' in again


def test_trim_description_keeps_whole_lines():
    text = "\n".join(f"line {i} " + "x" * 50 for i in range(200))
    out = trim_description(text, max_chars=500)
    assert len(out) <= 500 and out.splitlines()[-1].endswith("x" * 50)


@pytest.mark.db
def test_top3_ranked_by_fit_with_grounded_reasons_and_dealbreaker(db):
    conn, ids = db
    llm = FakeLLM(responder=responder({ids["pay"]: 9, ids["ord"]: 7, ids["srch"]: 8, ids["risk"]: 4}))
    result = match_profile(conn, FakeEmbedder(), llm, PROFILE, batch_size=2)

    assert [m.hit.id for m in result.matches] == [ids["pay"], ids["srch"], ids["ord"]]
    s = result.stats
    assert s.retrieved == 5
    assert [d["job_id"] for d in s.dealbreaker_dropped] == [ids["night"]]
    assert s.dealbreaker_dropped[0]["evidence"] == "- Rotational night shift support is part of the role"
    assert s.reranked == 4 and s.llm_calls == 2  # 4 jobs in batches of 2
    assert all(f'<job id="{ids["night"]}">' not in p for p in llm.prompts)
    top = result.matches[0]
    assert len(top.reasons) == 3 and top.concerns == ["Pay not stated"]
    assert top.reasons[1].quote == "data model in PostgreSQL end to end"
    g = s.grounding
    assert (g.proposed, g.kept, g.dropped, g.jobs_reasked) == (12, 12, 0, 0)
    assert s.prompt_tokens > 0 and s.eligible == 4

    run = conn.execute("SELECT job_ids, stats->'grounding'->>'kept' FROM match_runs WHERE id = %s",
                       (result.run_id,)).fetchone()
    assert run == ([ids["pay"], ids["srch"], ids["ord"]], "12")


@pytest.mark.db
def test_reask_recovers_job_with_ungrounded_quotes(db):
    conn, ids = db
    llm = FakeLLM(responder=responder({ids["ord"]: 10}, bad_first={ids["ord"]}))
    result = match_profile(conn, FakeEmbedder(), llm, PROFILE)

    g = result.stats.grounding
    assert (g.jobs_reasked, g.jobs_recovered) == (1, 1)
    assert g.dropped_not_found == 2  # the two invented quotes of the first answer
    retry_prompts = [p for p in llm.prompts if "second attempt" in p]
    assert len(retry_prompts) == 1
    assert "You will lead a team of twenty engineers" in retry_prompts[0]
    assert len(JOB_TAG.findall(retry_prompts[0])) == 1
    assert result.matches[0].hit.id == ids["ord"] and result.matches[0].reasked


@pytest.mark.db
def test_job_still_ungrounded_after_reask_is_not_shown(db):
    conn, ids = db
    llm = FakeLLM(responder=responder({ids["ord"]: 10}, bad_always={ids["ord"]}))
    result = match_profile(conn, FakeEmbedder(), llm, PROFILE)

    g = result.stats.grounding
    assert (g.jobs_reasked, g.jobs_recovered) == (1, 0)
    assert ids["ord"] not in [m.hit.id for m in result.matches]
    assert result.stats.eligible == 3


@pytest.mark.db
def test_cache_hit_skips_llm_and_content_change_misses(db):
    conn, ids = db
    scores = {ids["pay"]: 9, ids["ord"]: 7, ids["srch"]: 8, ids["risk"]: 4}
    first = match_profile(conn, FakeEmbedder(), FakeLLM(responder=responder(scores)), PROFILE)
    assert first.stats.cache_hits == 0

    llm2 = FakeLLM(responder=responder({}))
    second = match_profile(conn, FakeEmbedder(), llm2, PROFILE)
    assert llm2.prompts == []  # everything from cache
    assert second.stats.cache_hits == 4
    assert [m.hit.id for m in second.matches] == [m.hit.id for m in first.matches]
    assert all(m.from_cache for m in second.matches)

    # another profile, or a changed description, is a miss
    other = PROFILE.model_copy(update={"skills": ["Python"]})
    llm3 = FakeLLM(responder=responder({}))
    assert match_profile(conn, FakeEmbedder(), llm3, other).stats.cache_hits == 0
    conn.execute("UPDATE jobs SET content_hash = 'changed' WHERE id = %s", (ids["pay"],))
    llm4 = FakeLLM(responder=responder({}))
    third = match_profile(conn, FakeEmbedder(), llm4, PROFILE)
    assert third.stats.cache_hits == 3
    assert sum(len(JOB_TAG.findall(p)) for p in llm4.prompts) == 1

    assert match_profile(conn, FakeEmbedder(), FakeLLM(responder=responder({})), PROFILE,
                         use_cache=False).stats.cache_hits == 0


@pytest.mark.db
def test_invalid_json_retry_then_batch_failure_is_counted(db):
    conn, ids = db
    good = responder({ids["pay"]: 9})
    calls = {"n": 0}

    def flaky(prompt):
        calls["n"] += 1
        if calls["n"] == 1:
            return "this is not json"  # first batch: retried once, then fine
        if calls["n"] in (3, 4):
            return '{"results": "nope"}'  # second batch: invalid twice -> batch dropped
        return good(prompt)

    llm = FakeLLM(responder=flaky)
    result = match_profile(conn, FakeEmbedder(), llm, PROFILE, batch_size=2, use_cache=False)
    s = result.stats
    assert s.llm_failed_batches == 1
    assert s.eligible == 2 and len(result.matches) == 2  # only the first batch's two jobs
    assert sum("could not be used" in p for p in llm.prompts) == 2


@pytest.mark.db
def test_reply_missing_a_job_is_counted(db):
    conn, ids = db

    def skip_risk(prompt):
        reply = responder({})(prompt)
        reply["results"] = [r for r in reply["results"] if r["job_id"] != ids["risk"]]
        return reply

    result = match_profile(conn, FakeEmbedder(), FakeLLM(responder=skip_risk), PROFILE, use_cache=False)
    assert result.stats.llm_missing_jobs == 1
    assert ids["risk"] not in [m.hit.id for m in result.matches]


@pytest.mark.db
def test_requires_autocommit(fresh_db):
    migrate(fresh_db)
    with get_connection(fresh_db) as conn, pytest.raises(ValueError, match="autocommit"):
        match_profile(conn, FakeEmbedder(), FakeLLM(), PROFILE)


@pytest.mark.db
def test_match_endpoint(db, fresh_db):
    conn, ids = db
    app = create_app()

    def get_db():
        with get_connection(fresh_db, autocommit=True) as c:
            yield c

    app.dependency_overrides[match_api.get_match_db] = get_db
    app.dependency_overrides[search_api.get_search_embedder] = lambda: FakeEmbedder()
    app.dependency_overrides[match_api.get_llm_client] = lambda: FakeLLM(
        responder=responder({ids["pay"]: 9, ids["srch"]: 8, ids["ord"]: 7}))
    body = PROFILE.model_dump(mode="json")
    resp = TestClient(app).post("/match", json=body)

    assert resp.status_code == 200, resp.text
    out = resp.json()
    assert [m["id"] for m in out["matches"]] == [ids["pay"], ids["srch"], ids["ord"]]
    m = out["matches"][0]
    assert m["fit_score"] == 9 and len(m["reasons"]) == 3 and m["reasons"][0]["match"] == "exact"
    assert m["concerns"] == ["Pay not stated"]
    assert out["stats"]["grounding"]["kept"] == 12 and out["prompt_version"] == "rerank_v1"
    assert out["min_pay_enforced"] is False and out["run_id"]

    assert TestClient(app).post("/match", json={"target_roles": []}).status_code == 422
