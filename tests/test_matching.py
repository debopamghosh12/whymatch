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


JOB_TAG = re.compile(r'<job id="\d+"')
JOB_TAG_ID = re.compile(r'<job id="(\d+)"')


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
    {"profile_match": "skill: FastAPI", "claim": "Python and FastAPI match the candidate",
     "quote": "Python and FastAPI"},  # 3 words: the minimum
    {"profile_match": "skill: PostgreSQL", "claim": "Owns a Postgres data model",
     "quote": "data model in PostgreSQL end to end"},
    {"profile_match": "target role: backend engineer", "claim": "Fundamentals matter",
     "quote": "Strong fundamentals in data structures and algorithms"},
]
BAD = [
    {"profile_match": "skill: Python", "claim": "Invented", "quote": "You will lead a team of twenty engineers"},
    {"profile_match": "skill: SQL", "claim": "Also invented", "quote": "Equity and unlimited paid leave for everyone"},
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
        for job_id in map(int, JOB_TAG_ID.findall(prompt)):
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
    templates = load_prompt("rerank_v3")
    prompt = build_prompt(PROFILE, [Candidate(hit, "line one\n\nline two", "h")], templates,
                          prompt_version="rerank_v3")
    assert "VERBATIM" in prompt and "ONE line" in prompt and "profile_match" in prompt
    assert '<job id="7" title="Backend Engineer" company="Acme" location="Bengaluru" level="entry, asks 0+ years">' \
        in prompt
    assert "QUOTABLE JOB TEXT:\nline one\nline two" in prompt and "Title: Backend Engineer" not in prompt
    assert "Skills: Python, FastAPI, PostgreSQL" in prompt
    assert "second attempt" not in prompt
    again = build_prompt(PROFILE, [Candidate(hit, "x", "h")], templates, failed_quotes=["made up"],
                         prompt_version="rerank_v3")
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
def test_failed_batch_is_rerun_one_job_at_a_time(db):
    conn, ids = db
    good = responder({ids["pay"]: 9})
    calls = {"n": 0}

    def flaky(prompt):
        calls["n"] += 1
        if calls["n"] == 1:
            return "this is not json"  # first batch: retried once, then fine
        if calls["n"] in (3, 4):
            return '{"results": "nope"}'  # second batch: invalid twice -> its jobs asked alone
        return good(prompt)

    llm = FakeLLM(responder=flaky)
    result = match_profile(conn, FakeEmbedder(), llm, PROFILE, batch_size=2, use_cache=False)
    s = result.stats
    assert s.llm_failed_batches == 1
    assert s.batch_fallbacks == 1 and s.fallback_jobs == 2 and s.jobs_lost == 0
    assert s.eligible == 4  # nothing lost: the failed batch's two jobs were assessed one by one
    assert sum("could not be used" in p for p in llm.prompts) == 2
    assert [p.count("<job id=") for p in llm.prompts[4:6]] == [1, 1]


@pytest.mark.db
def test_job_left_out_of_every_reply_is_counted_as_lost(db):
    conn, ids = db

    def skip_risk(prompt):
        reply = responder({})(prompt)
        reply["results"] = [r for r in reply["results"] if r["job_id"] != ids["risk"]]
        return reply

    result = match_profile(conn, FakeEmbedder(), FakeLLM(responder=skip_risk), PROFILE, use_cache=False)
    s = result.stats
    assert s.llm_missing_jobs == 2  # left out of its batch, then of its own one-job call
    assert s.batch_fallbacks == 1 and s.fallback_jobs == 1 and s.jobs_lost == 1
    assert ids["risk"] not in [m.hit.id for m in result.matches]


@pytest.mark.db
def test_job_left_out_of_a_batch_is_recovered_alone(db):
    conn, ids = db
    full = responder({})

    def skip_in_batches(prompt):
        reply = full(prompt)
        if prompt.count("<job id=") > 1:
            reply["results"] = [r for r in reply["results"] if r["job_id"] != ids["risk"]]
        return reply

    result = match_profile(conn, FakeEmbedder(), FakeLLM(responder=skip_in_batches), PROFILE, use_cache=False)
    s = result.stats
    assert s.llm_missing_jobs == 1 and s.fallback_jobs == 1 and s.jobs_lost == 0
    assert ids["risk"] in s.pool_ids and len(s.pool_ids) >= s.reranked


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
    assert m["low_confidence"] is False and m["label"] == "match"
    assert m["reasons"][0]["profile_match"] == "skill: FastAPI"
    assert out["stats"]["grounding"]["kept"] == 12 and out["prompt_version"] == "rerank_v4"
    assert out["min_pay_enforced"] is False and out["run_id"]

    assert TestClient(app).post("/match", json={"target_roles": []}).status_code == 422


def test_v1_prompt_keeps_header_lines():
    from app.matching.engine import Candidate
    from app.retrieval.hybrid import SearchHit
    hit = SearchHit(7, 'Dev "X"', "Acme", "Pune", None, "IN", True, "mid", None, "engineering",
                    None, None, 0.0, 0.03, 1, 1)
    v1 = build_prompt(PROFILE, [Candidate(hit, "text", "h")], load_prompt("rerank_v1"), prompt_version="rerank_v1")
    assert '<job id="7">' in v1 and 'Title: Dev "X"' in v1 and "Location: Pune (remote)" in v1
    v2 = build_prompt(PROFILE, [Candidate(hit, "text", "h")], load_prompt("rerank_v2"))
    assert 'title="Dev &quot;X&quot;"' in v2  # attribute values are escaped


def test_near_duplicates_collapsed_within_company_only():
    from app.matching.engine import Candidate, collapse_near_duplicates
    from app.retrieval.hybrid import SearchHit

    def cand(i, company, text):
        return Candidate(SearchHit(i, f"Job {i}", company, None, None, "IN", False, "entry", None, "engineering",
                                   None, None, 0.0, 0.03, i, i), text, f"h{i}")

    shared = "\n".join(f"shared requirement line {n}" for n in range(8))
    pool = [cand(1, "Hevo", shared + "\nintern line"), cand(2, "hevo", shared + "\nsde one line"),
            cand(3, "Other", shared), cand(4, "Hevo", "completely different role\nwith other duties")]
    kept, dropped = collapse_near_duplicates(pool)
    assert [c.id for c in kept] == [1, 3, 4]
    assert dropped == [{"job_id": 2, "title": "Job 2", "kept_job_id": 1, "kept_title": "Job 1"}]


@pytest.mark.db
def test_v2_drops_reasons_without_profile_match_v1_keeps_them(db):
    conn, ids = db
    no_item = [{k: v for k, v in r.items() if k != "profile_match"} for r in GOOD]

    def respond(prompt):
        return {"results": [{"job_id": int(j), "fit_score": 7, "reasons": no_item, "concerns": []}
                            for j in JOB_TAG_ID.findall(prompt)]}

    v2 = match_profile(conn, FakeEmbedder(), FakeLLM(responder=respond), PROFILE, use_cache=False)
    assert v2.matches == [] and v2.stats.grounding.dropped_no_profile_match > 0
    v1 = match_profile(conn, FakeEmbedder(), FakeLLM(responder=respond), PROFILE, use_cache=False,
                       prompt_version="rerank_v1")
    assert len(v1.matches) == 3 and v1.prompt_version == "rerank_v1"


@pytest.mark.db
def test_boilerplate_quotes_are_dropped(db):
    conn, ids = db
    boiler = [{"profile_match": "location: IN", "claim": "In Bengaluru",
               "quote": "Hybrid in Bengaluru with flexible hours and a learning budget"}] + GOOD[:1]
    llm = FakeLLM(responder=lambda p: {"results": [
        {"job_id": int(j), "fit_score": 7, "reasons": boiler, "concerns": []} for j in JOB_TAG_ID.findall(p)]})
    result = match_profile(conn, FakeEmbedder(), llm, PROFILE, use_cache=False)
    g = result.stats.grounding
    assert g.dropped_boilerplate >= 4 and result.matches == []  # 1 grounded reason each, even after re-ask


@pytest.mark.db
def test_low_confidence_only_fills_when_needed(db):
    conn, ids = db
    scores = {ids["pay"]: 8, ids["ord"]: 4, ids["srch"]: 3, ids["risk"]: 2}
    result = match_profile(conn, FakeEmbedder(), FakeLLM(responder=responder(scores)), PROFILE)
    assert [(m.hit.id, m.low_confidence) for m in result.matches] == [
        (ids["pay"], False), (ids["ord"], True), (ids["srch"], True)]
    assert result.stats.low_confidence_shown == 2 and result.stats.eligible_confident == 1

    scores = {ids["pay"]: 8, ids["ord"]: 7, ids["srch"]: 6, ids["risk"]: 9.5}
    llm = FakeLLM(responder=lambda p: {"results": [
        {**r, "low_confidence": r["job_id"] == ids["risk"]} for r in responder(scores)(p)["results"]]})
    result = match_profile(conn, FakeEmbedder(), llm, PROFILE.model_copy(update={"notes": "x"}))
    assert ids["risk"] not in [m.hit.id for m in result.matches]  # model flagged it low: not needed
    assert result.stats.low_confidence_shown == 0


@pytest.mark.db
def test_low_fit_job_is_not_reasked(db):
    conn, ids = db
    llm = FakeLLM(responder=responder({ids["ord"]: 3}, bad_always={ids["ord"]}))
    result = match_profile(conn, FakeEmbedder(), llm, PROFILE, use_cache=False)
    assert result.stats.reask_skipped_low_fit == 1 and result.stats.grounding.jobs_reasked == 0
    assert not any("second attempt" in p for p in llm.prompts)


@pytest.mark.db
def test_reply_wrapped_in_a_list_is_accepted(db):
    conn, ids = db
    good = responder({})
    llm = FakeLLM(responder=lambda p: [good(p)])
    result = match_profile(conn, FakeEmbedder(), llm, PROFILE, use_cache=False)
    assert result.stats.llm_failed_batches == 0 and len(result.matches) == 3
    assert not any("could not be used" in p for p in llm.prompts)


def test_unknown_prompt_version_rejected(fresh_db):
    migrate(fresh_db)
    with get_connection(fresh_db, autocommit=True) as conn, pytest.raises(ValueError, match="prompt version"):
        match_profile(conn, FakeEmbedder(), FakeLLM(), PROFILE, prompt_version="rerank_v9")


@pytest.mark.db
def test_grounding_stats_for_shown_jobs_only(db):
    conn, ids = db
    scores = {ids["pay"]: 9, ids["ord"]: 8, ids["srch"]: 7, ids["risk"]: 1}
    result = match_profile(conn, FakeEmbedder(), FakeLLM(responder=responder(scores)), PROFILE, use_cache=False)
    s = result.stats
    shown = {m.hit.id for m in result.matches}
    assert ids["risk"] not in shown and len(shown) == 3
    assert s.grounding.proposed == 4 * len(GOOD) and s.grounding_shown.proposed == 3 * len(GOOD)
    assert s.as_dict()["grounding_shown"]["kept"] == 9
