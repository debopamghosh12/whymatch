"""Structured output, batch fallback, focused job text, per-step models, display titles."""

import json

import httpx
import pytest
from pydantic import SecretStr

from app.bot.worker import match_details
from app.config import Settings
from app.display import display_title
from app.llm import FakeLLM, GroqClient, get_llm
from app.llm.schema import NotStrictCompatible, strict_json_schema
from app.matching.cache import cache_get, cache_put
from app.matching.engine import (
    PROMPT_SPECS, RERANK_N, Candidate, Match, MatchStats, build_prompt, load_prompt, rerank,
)
from app.matching.focus import MAX_JOB_TOKENS, focus_description
from app.matching.schemas import JobAssessment, RerankBatch
from app.migrate import migrate
from app.db import get_connection
from app.profile import Profile
from app.retrieval.hybrid import SearchHit
from pydantic import BaseModel

PROFILE = Profile(target_roles=["backend engineer"], skills=["Python", "FastAPI"], countries=["IN"])


def _hit(i, title="Backend Engineer", location="Bengaluru"):
    return SearchHit(i, title, "Acme", location, None, "IN", False, "entry", None, "engineering",
                     None, None, 0.0, 0.03, i, i)


def _settings(**kw):
    return Settings(database_url="postgresql://x/y", _env_file=None, **kw)


# --- 1. provider-enforced structured output -------------------------------------------------

def _walk(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


def test_strict_schema_requires_every_property_and_forbids_extras():
    schema = strict_json_schema(RerankBatch)
    objects = [n for n in _walk(schema) if n.get("type") == "object"]
    assert len(objects) == 3  # batch, assessment, reason
    for o in objects:
        assert o["additionalProperties"] is False and set(o["required"]) == set(o["properties"])
    reason = schema["$defs"]["Reason"]["properties"]
    assert reason["profile_match"] == {"anyOf": [{"type": "string"}, {"type": "null"}]}  # optional -> nullable
    assessment = schema["$defs"]["JobAssessment"]["properties"]
    assert assessment["fit_score"]["maximum"] == 10
    assert all(k not in json.dumps(schema) for k in ('"default"', '"maxItems"', '"title"'))


def test_free_form_dict_is_not_strict_compatible():
    class Loose(BaseModel):
        args: dict

    with pytest.raises(NotStrictCompatible):
        strict_json_schema(Loose)


class Answer(BaseModel):
    answer: int


def _groq(model, handler):
    return GroqClient(model=model, api_key="k", http=httpx.Client(transport=httpx.MockTransport(handler)))


def _ok(seen):
    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"answer": 3}'}}], "usage": {}})
    return handler


def test_groq_sends_strict_json_schema_for_gpt_oss():
    seen = []
    llm = _groq("openai/gpt-oss-120b", _ok(seen))
    assert llm.generate_json("q", Answer) == Answer(answer=3)  # pydantic still validates
    rf = seen[0]["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True
    assert rf["json_schema"]["name"] == "Answer" and rf["json_schema"]["schema"]["required"] == ["answer"]
    assert llm.calls[0].structured is True


def test_groq_uses_json_object_mode_for_models_without_strict_support():
    seen = []
    llm = _groq("qwen/qwen3.8-27b", _ok(seen))
    llm.generate_json("q", Answer)
    assert seen[0]["response_format"] == {"type": "json_object"} and llm.calls[0].structured is False


def test_groq_falls_back_to_json_object_for_free_form_schemas():
    class Loose(BaseModel):
        args: dict

    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"args": {}}'}}], "usage": {}})

    _groq("openai/gpt-oss-120b", handler).generate_json("q", Loose)
    assert seen[0]["response_format"] == {"type": "json_object"}


def test_pydantic_still_rejects_a_schema_valid_but_out_of_range_reply():
    replies = iter(['{"results": [{"job_id": 1, "fit_score": 42, "low_confidence": false, '
                    '"reasons": [], "concerns": []}]}',
                    '{"results": [{"job_id": 1, "fit_score": 7, "low_confidence": false, '
                    '"reasons": [], "concerns": []}]}'])

    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": next(replies)}}], "usage": {}})

    out = _groq("openai/gpt-oss-120b", handler).generate_json("q", RerankBatch)
    assert out.results[0].fit_score == 7


# --- 2. batch fallback (pure, no DB) ---------------------------------------------------------

def _cands(n):
    return [Candidate(_hit(i), f"Build APIs in Python for job {i}", "h") for i in range(1, n + 1)]


def _assess(i):
    return {"job_id": i, "fit_score": 7, "reasons": [], "concerns": []}


def test_rerank_reasks_jobs_of_a_failed_batch_one_by_one():
    import re

    def respond(prompt):
        ids = [int(x) for x in re.findall(r'<job id="(\d+)"', prompt)]
        if len(ids) > 1 and 3 in ids:
            return "not json at all"  # this batch fails on both tries
        return {"results": [_assess(i) for i in ids]}

    llm = FakeLLM(responder=respond)
    stats = MatchStats()
    todo = _cands(6)
    out = rerank(llm, todo, 5, lambda b, f=None: build_prompt(PROFILE, b, load_prompt(), f), stats)
    assert sorted(out) == [1, 2, 3, 4, 5, 6]
    assert stats.llm_failed_batches == 1 and stats.batch_fallbacks == 1 and stats.fallback_jobs == 5
    assert stats.jobs_lost == 0 and stats.llm_calls == 1 + 5 + 1


def test_rerank_single_job_batch_is_not_retried_again():
    llm = FakeLLM(responder=lambda p: "not json")
    stats = MatchStats()
    out = rerank(llm, _cands(1), 5, lambda b, f=None: build_prompt(PROFILE, b, load_prompt(), f), stats)
    assert out == {} and stats.batch_fallbacks == 0 and stats.jobs_lost == 1 and stats.llm_calls == 1


# --- 3. focused job text -----------------------------------------------------------------------

JD = """About Acme
Acme is the leading platform for widgets, trusted by 10,000 companies worldwide.
Our mission is to make widgets delightful.

What you'll do:
- Build and own Python services behind our public API
- Design PostgreSQL schemas and tune slow queries

Requirements:
- 2+ years of backend experience with Python
- Kubernetes
- Docker

Benefits
- Free lunch and a gym membership
- Unlimited paid time off

Equal Opportunity
Acme is an equal opportunity employer and values diversity."""


def test_focus_keeps_requirements_and_drops_about_benefits_and_eeo():
    f = focus_description(JD)
    assert "Build and own Python services behind our public API" in f
    assert "2+ years of backend experience with Python" in f
    assert "- Kubernetes" in f and "- Docker" in f  # short bullets are requirements, not headings
    for gone in ("widgets", "Free lunch", "paid time off", "equal opportunity", "Benefits"):
        assert gone.lower() not in f.lower()
    lines = f.splitlines()
    assert lines.index("What you'll do:") < lines.index("Requirements:")  # original order kept


def test_focus_caps_length_at_the_token_budget():
    jd = "Requirements:\n" + "\n".join(f"- Experience building system number {i} in Python and Go" for i in range(400))
    f = focus_description(jd)
    assert len(f) <= MAX_JOB_TOKENS * 4 and f.count("\n") > 20


def test_focus_cuts_one_huge_line_rather_than_sending_nothing():
    f = focus_description("x" * 10_000)
    assert len(f) == MAX_JOB_TOKENS * 4


def test_v4_prompt_uses_focused_text_and_v3_wording():
    c = Candidate(_hit(7, "Backend Engineer (Bengaluru, India)"), JD, "h")
    v4 = build_prompt(PROFILE, [c], load_prompt("rerank_v4"), prompt_version="rerank_v4")
    v3 = build_prompt(PROFILE, [c], load_prompt("rerank_v3"), prompt_version="rerank_v3")
    assert "UNDER 15 words" in v4 and "Free lunch" not in v4 and "Free lunch" in v3
    assert 'title="Backend Engineer"' in v4 and 'title="Backend Engineer (Bengaluru, India)"' in v3
    assert PROMPT_SPECS["rerank_v4"].focused and not PROMPT_SPECS["rerank_v3"].focused


# --- 4. re-rank depth ----------------------------------------------------------------------

def test_rerank_n_defaults_to_12_and_is_configurable():
    assert RERANK_N == 12 and _settings().rerank_n == 12
    assert _settings(rerank_n=20).rerank_n == 20


# --- 5. per-step models ------------------------------------------------------------------------

def test_step_model_overrides_the_default_model():
    s = _settings(llm_provider="groq", groq_api_key=SecretStr("k"), llm_model_rerank="openai/gpt-oss-20b")
    assert get_llm(s, "rerank").model_name == "openai/gpt-oss-20b"
    assert get_llm(s, "agent").model_name == "openai/gpt-oss-120b"  # provider default
    assert get_llm(s).model_name == "openai/gpt-oss-120b"
    s2 = _settings(llm_provider="groq", groq_api_key=SecretStr("k"), llm_model="m-all", llm_model_resume="m-res")
    assert get_llm(s2, "resume").model_name == "m-res" and get_llm(s2, "agent").model_name == "m-all"


def test_steps_on_the_same_model_share_one_rate_limiter():
    s = _settings(llm_provider="groq", groq_api_key=SecretStr("k"), llm_model_rerank="openai/gpt-oss-20b")
    assert get_llm(s, "agent").limiter is get_llm(s, "resume").limiter  # same model: Groq limits per model
    assert get_llm(s, "rerank").limiter is not get_llm(s, "agent").limiter


@pytest.mark.db
def test_cache_is_model_aware(fresh_db):
    migrate(fresh_db)
    with get_connection(fresh_db, autocommit=True) as conn:
        job = conn.execute(
            """INSERT INTO jobs (source, source_job_id, title, company, url, description, content_hash)
               VALUES ('t', 'x1', 'Dev', 'Acme', 'https://x', 'text', 'hash1') RETURNING id""").fetchone()[0]
        a = JobAssessment(job_id=job, fit_score=8)
        cache_put(conn, "p", "rerank_v4", "model-a", [(a, "hash1")])
        assert job in cache_get(conn, "p", "rerank_v4", {job: "hash1"}, model="model-a")
        assert cache_get(conn, "p", "rerank_v4", {job: "hash1"}, model="model-b") == {}
        assert job in cache_get(conn, "p", "rerank_v4", {job: "hash1"})  # no model: any


# --- 6. display titles -------------------------------------------------------------------------

@pytest.mark.parametrize("title,location,expected", [
    ("Software Engineer I, Frontend (Bangalore, India)", "Bengaluru", "Software Engineer I, Frontend"),
    ("Software Engineer II (Bangalore, India)", "Bangalore, India", "Software Engineer II"),
    ("Data Engineer (Pune)", "Pune, Maharashtra, India", "Data Engineer"),
    ("SDE (Remote)", "Bengaluru", "SDE (Remote)"),
    ("Engineer (Payments)", "Pune", "Engineer (Payments)"),
    ("Engineer (London, UK)", "Bengaluru", "Engineer (London, UK)"),
    ("Engineer (Bangalore, India)", None, "Engineer (Bangalore, India)"),
    ("Plain title", "Pune", "Plain title"),
])
def test_display_title(title, location, expected):
    assert display_title(title, location, "IN") == expected


def test_delivered_match_uses_the_display_title():
    m = Match(_hit(1, "Backend Engineer (Bangalore, India)", "Bengaluru"), 8, [], [], from_cache=False, reasked=False)
    assert match_details(m)["title"] == "Backend Engineer"


# --- rate limiter settles reservations to real usage --------------------------------------------

def test_limiter_settles_reservation_to_actual_tokens():
    from app.llm.ratelimit import RateLimiter
    now = [0.0]
    slept = []
    lim = RateLimiter(None, 8000, clock=lambda: now[0], sleep=lambda s: (slept.append(s), now.__setitem__(0, now[0] + s)))
    t = lim.acquire(5500)  # estimate: prompt + 1500 reply reserve
    lim.settle(t, 3000)  # the provider reported 3000 used
    lim.acquire(5000)  # fits: 3000 + 5000 <= 8000
    assert slept == []
    lim.acquire(5000)  # doesn't fit: waits for the window
    assert slept and slept[0] == pytest.approx(60.0)


def test_llm_call_settles_its_limiter_ticket():
    from app.llm.ratelimit import RateLimiter

    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"answer": 1}'}}],
                                         "usage": {"prompt_tokens": 100, "completion_tokens": 20}})

    lim = RateLimiter(None, 8000)
    llm = GroqClient(model="openai/gpt-oss-120b", api_key="k", limiter=lim,
                     http=httpx.Client(transport=httpx.MockTransport(handler)))
    llm.generate_json("q" * 400, Answer)
    assert [e[1] for e in lim._events] == [120]


# --- follow-ups: rerank depth per request kind, deterministic re-rank sampling ------------------

def test_worker_rerank_depth_depends_on_request_kind():
    from app.bot.notifier import FakeNotifier
    from app.bot.worker import Worker
    from app.embeddings import FakeEmbedder
    w = Worker(connect=None, embedder=FakeEmbedder(), llm=FakeLLM(), notifier=FakeNotifier(),
               rerank_n=12, rerank_n_nightly=16)
    assert w.rerank_n_for("nightly") == 16 and w.rerank_n_for("on_demand") == 12
    s = _settings()
    assert (s.rerank_n_nightly, s.rerank_n_on_demand) == (16, 12)


def test_rerank_client_uses_temperature_zero_and_seed():
    s = _settings(llm_provider="groq", groq_api_key=SecretStr("k"))
    rr, agent = get_llm(s, "rerank").clients[0], get_llm(s, "agent").clients[0]  # both are chains now
    assert rr.model == "openai/gpt-oss-20b" and rr.temperature == 0.0 and rr.seed == 42
    assert agent.temperature == 0.2  # conversational step keeps a little variety
    seen = []
    rr.http = httpx.Client(transport=httpx.MockTransport(_ok(seen)))
    rr.generate_json("q", Answer)
    assert seen[0]["temperature"] == 0.0 and seen[0]["seed"] == 42
    no_seed = get_llm(_settings(llm_provider="groq", groq_api_key=SecretStr("k"), llm_seed=None,
                                llm_rerank_fallback_models=""), "rerank")
    no_seed.http = httpx.Client(transport=httpx.MockTransport(_ok(seen)))
    no_seed.generate_json("q", Answer)
    assert "seed" not in seen[1]


def test_gemini_rerank_gets_temperature_but_no_seed():
    s = _settings(llm_provider="gemini", gemini_api_key=SecretStr("k"))
    g = get_llm(s, "rerank")
    assert g.temperature == 0.0 and not hasattr(g, "seed")
