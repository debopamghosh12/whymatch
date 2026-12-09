"""Daily-quota detection, the re-rank fallback chain, quota handling in the worker,
incremental (nightly) re-ranking and the LLM usage log."""

import functools
import json
import logging
import re

import httpx
import pytest
from pydantic import BaseModel, SecretStr

from app.bot import queue
from app.bot.notifier import FakeNotifier
from app.bot.worker import AT_CAPACITY, MAX_QUOTA_ATTEMPTS, Worker
from app.config import Settings
from app.db import get_connection
from app.embeddings import FakeEmbedder
from app.embeddings.indexer import embed_pending
from app.ingest.pipeline import run_ingest
from app.llm import FakeLLM, GroqClient, LLMOutputError, RateLimiter, get_llm, rerank_chain
from app.llm.base import LLMQuotaExhausted
from app.llm.chain import AllQuotaExhausted, FallbackLLM
from app.llm.http import is_daily_quota, post_json, quota_retry_after
from app.llm.usage import DbUsageRecorder, for_user
from app.matching.engine import MatchStats, build_prompt, load_prompt, match_profile, rerank
from app.migrate import migrate
from tests.fakes.fake_source import FakeJobSource
from tests.test_bot_db import onboard
from tests.test_matching import POSTINGS, PROFILE, responder

TPD = ("Rate limit reached for model `openai/gpt-oss-20b` in organization `org_x` service tier `on_demand` "
       "on tokens per day (TPD): Limit 200000, Used 199538, Requested 1863. Please try again in 1h2m3.5s. "
       "Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing")
TPM = ("Rate limit reached for model `openai/gpt-oss-20b` in organization `org_x` service tier `on_demand` "
       "on tokens per minute (TPM): Limit 8000, Used 7000, Requested 2000. Please try again in 7.5s.")
GEMINI_DAY = json.dumps({"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "You exceeded your quota",
                                   "details": [{"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel"}]},
                                               {"retryDelay": "41s"}]}})


def _err(message):
    return {"error": {"message": message, "type": "tokens", "code": "rate_limit_exceeded"}}


class Answer(BaseModel):
    answer: int


def _settings(**kw):
    return Settings(database_url="postgresql://x/y", _env_file=None, **kw)


# --- quota detection ---------------------------------------------------------------------------

def test_daily_quota_messages_are_recognised():
    assert is_daily_quota(json.dumps(_err(TPD)))
    assert is_daily_quota("... on requests per day (RPD): Limit 1000 ...")
    assert is_daily_quota(GEMINI_DAY)
    assert not is_daily_quota(json.dumps(_err(TPM)))  # per-minute: a short wait fixes it


def test_retry_hint_is_parsed():
    def resp(text, headers=None):
        return httpx.Response(429, text=text, headers=headers or {})
    assert quota_retry_after(resp(TPD)) == pytest.approx(3723.5)
    assert quota_retry_after(resp("try again in 7m12.3s")) == pytest.approx(432.3)
    assert quota_retry_after(resp(GEMINI_DAY)) == 41
    assert quota_retry_after(resp("no hint", {"retry-after": "120"})) == 120
    assert quota_retry_after(resp("no hint")) is None


def _transport(responses):
    seen = []

    def handler(request):
        seen.append(request)
        return responses[min(len(seen), len(responses)) - 1]
    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def test_daily_quota_429_is_not_retried_and_logs_the_full_error(caplog):
    client, seen = _transport([httpx.Response(429, json=_err(TPD))])
    slept = []
    with caplog.at_level(logging.WARNING, logger="app.llm.http"), pytest.raises(LLMQuotaExhausted) as info:
        post_json(client, "https://x", {}, headers={}, sleep=slept.append)
    assert len(seen) == 1 and slept == []
    assert info.value.retry_after_s == pytest.approx(3723.5)
    assert "Upgrade to Dev Tier today" in caplog.text  # the full error, not the first 200 characters


def test_per_minute_429_is_still_retried():
    client, seen = _transport([httpx.Response(429, json=_err(TPM), headers={"retry-after": "1"}),
                               httpx.Response(200, json={"ok": True})])
    assert post_json(client, "https://x", {}, headers={}, sleep=lambda s: None) == {"ok": True}
    assert len(seen) == 2


def test_exhausted_model_is_remembered_without_another_request():
    client, seen = _transport([httpx.Response(429, json=_err(TPD))])
    llm = GroqClient(model="openai/gpt-oss-20b", api_key="k", http=client, limiter=RateLimiter(None, None))
    for _ in range(3):
        with pytest.raises(LLMQuotaExhausted) as info:
            llm.generate_json("q", Answer)
        assert info.value.model == "openai/gpt-oss-20b"
    assert len(seen) == 1  # the 2nd and 3rd attempts never reached the provider
    assert [c.error_kind for c in llm.calls] == ["quota"]


# --- fallback chain --------------------------------------------------------------------------

def _exhausted(prompt):
    raise LLMQuotaExhausted(429, None, "daily quota exhausted", retry_after_s=600)


def test_chain_falls_back_to_the_next_model_on_quota():
    a = FakeLLM(model="m-a", responder=_exhausted)
    b = FakeLLM(model="m-b", responder=lambda p: {"answer": 2})
    chain = FallbackLLM([a, b])
    assert chain.generate_json("q", Answer) == Answer(answer=2)
    assert chain.last_model == "m-b" and chain.model_name == "m-a" and chain.models == ["m-a", "m-b"]
    assert [(c.model, c.ok) for c in chain.calls] == [("m-a", False), ("m-b", True)]  # one shared log


def test_chain_raises_when_every_model_is_exhausted():
    chain = FallbackLLM([FakeLLM(model="m-a", responder=_exhausted), FakeLLM(model="m-b", responder=_exhausted)])
    with pytest.raises(AllQuotaExhausted) as info:
        chain.generate_json("q", Answer)
    assert info.value.retry_after_s == 600 and "m-a, m-b" in str(info.value)


def test_chain_does_not_fall_back_on_other_errors():
    b = FakeLLM(model="m-b", responder=lambda p: {"answer": 2})
    chain = FallbackLLM([FakeLLM(model="m-a", responder=lambda p: "not json"), b])
    with pytest.raises(LLMOutputError):
        chain.generate_json("q", Answer)
    assert b.prompts == []


def test_rerank_chain_from_settings():
    groq_only = _settings(llm_provider="groq", groq_api_key=SecretStr("k"))
    assert rerank_chain(groq_only) == [("groq", "openai/gpt-oss-20b"), ("groq", "openai/gpt-oss-120b")]
    both = _settings(llm_provider="groq", groq_api_key=SecretStr("k"), gemini_api_key=SecretStr("g"))
    assert rerank_chain(both)[-1] == ("gemini", "gemini-3.5-flash-lite")  # only with a Gemini key
    custom = _settings(llm_provider="groq", groq_api_key=SecretStr("k"),
                       llm_rerank_fallback_models="qwen/qwen3.8-27b, groq:openai/gpt-oss-20b, gemini:gemini-x")
    assert rerank_chain(custom) == [("groq", "openai/gpt-oss-20b"), ("groq", "qwen/qwen3.8-27b")]
    llm = get_llm(both, "rerank")
    assert isinstance(llm, FallbackLLM) and llm.models == ["openai/gpt-oss-20b", "openai/gpt-oss-120b",
                                                           "gemini-3.5-flash-lite"]
    assert get_llm(groq_only, "agent").model_name == "openai/gpt-oss-120b"
    assert get_llm(groq_only, "resume").model_name == "openai/gpt-oss-120b"


def test_rerank_stops_on_quota_without_per_job_fallback():
    llm = FakeLLM(responder=_exhausted)
    stats = MatchStats()
    from app.matching.engine import Candidate
    from app.retrieval.hybrid import SearchHit
    todo = [Candidate(SearchHit(i, "Dev", "Acme", "Pune", None, "IN", False, "entry", None, "engineering",
                                None, None, 0.0, 0.03, i, i), "Build APIs in Python", "h") for i in range(1, 6)]
    with pytest.raises(LLMQuotaExhausted):
        rerank(llm, todo, 5, lambda b, f=None: build_prompt(PROFILE, b, load_prompt(), f), stats)
    assert len(llm.prompts) == 1 and stats.batch_fallbacks == 0


# --- engine + DB -------------------------------------------------------------------------------

@pytest.fixture
def db(fresh_db):
    migrate(fresh_db)
    with get_connection(fresh_db, autocommit=True) as conn:
        run_ingest(conn, [FakeJobSource("a", POSTINGS)], delay_s=0)
        embed_pending(conn, FakeEmbedder())
        ids = dict(conn.execute("SELECT source_job_id, id FROM jobs").fetchall())
        yield conn, ids


def _asked(llm) -> list[int]:
    return [int(x) for p in llm.prompts for x in re.findall(r'<job id="(\d+)"', p)]



@pytest.mark.db
def test_fallback_model_answers_are_cached_under_that_model(db):
    conn, _ = db
    chain = FallbackLLM([FakeLLM(model="m-a", responder=_exhausted),
                         FakeLLM(model="m-b", responder=responder({}))])
    result = match_profile(conn, FakeEmbedder(), chain, PROFILE, record_run=False)
    assert result.matches and result.stats.models_used == {"m-b": result.stats.llm_calls}
    models = {r[0] for r in conn.execute("SELECT DISTINCT model FROM llm_rerank_cache").fetchall()}
    assert models == {"m-b"}
    again = FallbackLLM([FakeLLM(model="m-a", responder=responder({})), FakeLLM(model="m-b")])
    second = match_profile(conn, FakeEmbedder(), again, PROFILE, record_run=False)
    assert second.stats.cache_hits == result.stats.reranked and second.stats.llm_skipped  # chain reads m-b rows


@pytest.mark.db
def test_all_exhausted_stops_the_run_and_keeps_what_was_answered(db):
    conn, _ = db
    calls = {"n": 0}
    full = responder({})

    def first_batch_only(prompt):
        calls["n"] += 1
        if calls["n"] > 1:
            raise LLMQuotaExhausted(429, None, "daily quota exhausted")
        return full(prompt)

    llm = FakeLLM(model="m-a", responder=first_batch_only)
    with pytest.raises(LLMQuotaExhausted):
        match_profile(conn, FakeEmbedder(), llm, PROFILE, batch_size=2, record_run=False)
    first = _asked(llm)[:2]
    cached = {r[0] for r in conn.execute("SELECT job_id FROM llm_rerank_cache").fetchall()}
    assert cached == set(first)
    later = FakeLLM(model="m-a", responder=responder({}))
    result = match_profile(conn, FakeEmbedder(), later, PROFILE, batch_size=2, record_run=False)
    assert not set(_asked(later)) & set(first) and result.stats.cache_hits == 2


# --- incremental (nightly) selection -----------------------------------------------------------------

@pytest.mark.db
def test_incremental_skips_the_llm_when_nothing_is_new(db):
    conn, _ = db
    first = FakeLLM(model="m", responder=responder({}))
    a = match_profile(conn, FakeEmbedder(), first, PROFILE, rerank_n=3, incremental=True, record_run=False)
    assert a.stats.new_candidates == 3 and len(_asked(first)) == 3
    second = FakeLLM(model="m", responder=responder({}))
    b = match_profile(conn, FakeEmbedder(), second, PROFILE, rerank_n=3, incremental=True, record_run=False)
    assert second.prompts == [] and b.stats.llm_skipped and b.stats.new_candidates == 0
    assert [m.hit.id for m in b.matches] == [m.hit.id for m in a.matches]


@pytest.mark.db
def test_incremental_asks_only_new_or_changed_jobs_and_uses_cached_ones_beyond_the_cut(db):
    conn, ids = db
    warm = FakeLLM(model="m", responder=responder({}))
    full = match_profile(conn, FakeEmbedder(), warm, PROFILE, rerank_n=10, incremental=True, record_run=False)
    pool = full.stats.pool_ids
    assert len(pool) >= 4
    delivered = [pool[0]]
    changed = pool[2]
    conn.execute("UPDATE jobs SET content_hash = 'changed' WHERE id = %s", (changed,))

    night = FakeLLM(model="m", responder=responder({}))
    r = match_profile(conn, FakeEmbedder(), night, PROFILE, rerank_n=3, incremental=True, record_run=False,
                      exclude_job_ids=delivered)
    assert _asked(night) == [changed]  # only the changed job; the rest are cached
    considered = {m.hit.id for m in r.matches}
    assert pool[0] not in considered  # delivered: excluded
    assert r.stats.reranked == len(pool) - 1  # cached jobs beyond the first 3 still count

    # not incremental: only the first rerank_n are considered
    plain = match_profile(conn, FakeEmbedder(), FakeLLM(model="m", responder=responder({})), PROFILE,
                          rerank_n=2, record_run=False, exclude_job_ids=delivered)
    assert plain.stats.reranked == 2


@pytest.mark.db
def test_incremental_ignores_another_models_cache(db):
    conn, _ = db
    match_profile(conn, FakeEmbedder(), FakeLLM(model="old", responder=responder({})), PROFILE,
                  rerank_n=3, incremental=True, record_run=False)
    new = FakeLLM(model="new", responder=responder({}))
    r = match_profile(conn, FakeEmbedder(), new, PROFILE, rerank_n=3, incremental=True, record_run=False)
    assert len(_asked(new)) == 3 and r.stats.cache_hits == 0


# --- worker: at capacity --------------------------------------------------------------------------

@pytest.fixture
def env(fresh_db):
    migrate(fresh_db)
    connect = functools.partial(get_connection, fresh_db, autocommit=True)
    with connect() as conn:
        run_ingest(conn, [FakeJobSource("a", POSTINGS)], delay_s=0)
        embed_pending(conn, FakeEmbedder())
    return connect


def _quota_worker(connect, notifier, morning=None):
    from datetime import datetime, timedelta, timezone
    morning = morning or (datetime.now(timezone.utc) + timedelta(hours=10))
    return Worker(connect=connect, embedder=FakeEmbedder(), llm=FakeLLM(responder=_exhausted),
                  notifier=notifier, next_morning=lambda: morning), morning


@pytest.mark.db
def test_on_demand_at_capacity_fails_with_reason_and_promises_the_morning(env):
    connect = env
    user = onboard(connect)
    with connect() as conn:
        queue.enqueue(conn, user.id, "on_demand")
    notifier = FakeNotifier()
    worker, morning = _quota_worker(connect, notifier)
    assert worker.run_once()
    assert [m.text for m in notifier.to(1001)] == [AT_CAPACITY]
    with connect() as conn:
        status, reason = conn.execute(
            "SELECT status, fail_reason FROM match_requests WHERE kind = 'on_demand'").fetchone()
        assert (status, reason) == ("failed", "quota")
        assert queue.on_demand_count(conn, user.id) == 0  # not counted against the daily limit
        kind, run_after = conn.execute(
            "SELECT kind, run_after FROM match_requests WHERE status = 'queued'").fetchone()
        assert kind == "nightly" and abs((run_after - morning).total_seconds()) < 1


@pytest.mark.db
def test_nightly_at_capacity_is_retried_later_then_given_up(env):
    connect = env
    user = onboard(connect)
    with connect() as conn:
        queue.enqueue(conn, user.id, "nightly")
    notifier = FakeNotifier()
    worker, _ = _quota_worker(connect, notifier)
    assert worker.run_once()
    with connect() as conn:
        status, run_after, attempts = conn.execute(
            "SELECT status, run_after > now() + interval '20 minutes', attempts FROM match_requests").fetchone()
        assert status == "queued" and run_after and attempts == 1
        conn.execute("UPDATE match_requests SET run_after = now(), attempts = %s", (MAX_QUOTA_ATTEMPTS - 1,))
    assert worker.run_once()
    with connect() as conn:
        assert conn.execute("SELECT status, fail_reason FROM match_requests").fetchone() == ("failed", "quota")
    assert notifier.to(1001) == []  # nightly: no "at capacity" message


# --- usage log ----------------------------------------------------------------------------------

@pytest.mark.db
def test_calls_are_logged_with_step_and_user(env, fresh_db):
    connect = env
    user = onboard(connect)
    rec = DbUsageRecorder(fresh_db)
    llm = FakeLLM(model="m-x", step="rerank", recorder=rec, responder=lambda p: {"answer": 1})
    with for_user(user.id):
        llm.generate_json("q", Answer)
    llm.generate_json("q", Answer)
    quota = FakeLLM(model="m-y", step="agent", recorder=rec, responder=_exhausted)
    with pytest.raises(LLMQuotaExhausted):
        quota.generate_json("q", Answer)
    with connect() as conn:
        rows = conn.execute("""SELECT model, step, user_id, ok, error_kind, prompt_tokens IS NOT NULL
                               FROM llm_calls ORDER BY id""").fetchall()
    assert rows == [("m-x", "rerank", user.id, True, None, True), ("m-x", "rerank", None, True, None, True),
                    ("m-y", "agent", None, False, "quota", False)]


@pytest.mark.db
def test_bot_agent_calls_are_logged_under_the_user(env, fresh_db):
    from tests.fakes.fake_telegram import FakeChat
    from tests.test_bot_db import make_core
    connect = env
    user = onboard(connect)
    agent = FakeLLM(step="agent", recorder=DbUsageRecorder(fresh_db),
                    responder=lambda p: {"reply": "Hi!", "tool": None, "summary": ""})
    FakeChat(make_core(connect, llm=agent)).say("hello there")
    with connect() as conn:
        rows = conn.execute("SELECT step, user_id FROM llm_calls").fetchall()
    assert rows and set(rows) == {("agent", user.id)}


@pytest.mark.db
def test_usage_report_shows_models_steps_users_and_quota_left(env, fresh_db, capsys):
    from scripts.llm_usage import report
    connect = env
    user = onboard(connect)
    with connect() as conn:
        conn.execute("""INSERT INTO llm_calls (provider, model, step, user_id, prompt_tokens, completion_tokens, ok)
                        VALUES ('groq', 'openai/gpt-oss-20b', 'rerank', %s, 9000, 1000, true),
                               ('groq', 'openai/gpt-oss-120b', 'agent', %s, 1500, 500, true),
                               ('groq', 'openai/gpt-oss-20b', 'rerank', NULL, 4000, 1000, true)""",
                     (user.id, user.id))
        conn.execute("""INSERT INTO llm_calls (provider, model, step, ok, error_kind, created_at)
                        VALUES ('groq', 'openai/gpt-oss-20b', 'rerank', false, 'quota', now() - interval '2 days')""")
        report(conn)
    out = capsys.readouterr().out
    line = next(l for l in out.splitlines() if "groq:openai/gpt-oss-20b" in l)
    assert "15,000" in line and "185,000" in line and "92%" in line and " 998 " in line  # 2-day-old row not counted
    assert "agent" in out and "no user (scripts, demo)" in out and str(user.id) in out


# --- agent / resume fallback chains -----------------------------------------------------------

def test_agent_and_resume_get_their_own_chains():
    from app.llm import step_chain
    s = _settings(llm_provider="groq", groq_api_key=SecretStr("k"), gemini_api_key=SecretStr("g"))
    expected = [("groq", "openai/gpt-oss-120b"), ("groq", "openai/gpt-oss-20b"), ("gemini", "gemini-3.5-flash-lite")]
    assert step_chain(s, "agent") == expected and step_chain(s, "resume") == expected
    agent = get_llm(s, "agent")
    assert isinstance(agent, FallbackLLM) and agent.models == [m for _, m in expected]
    assert all(c.step == "agent" for c in agent.clients)
    no_gemini = _settings(llm_provider="groq", groq_api_key=SecretStr("k"), llm_agent_fallback_models="")
    assert get_llm(no_gemini, "agent").model_name == "openai/gpt-oss-120b"  # no chain: a plain client


@pytest.mark.db
def test_bot_says_at_capacity_when_every_agent_model_is_out(env):
    from app.bot.core import AT_CAPACITY
    from tests.fakes.fake_telegram import FakeChat
    from tests.test_bot_db import make_core
    connect = env
    onboard(connect)
    chain = FallbackLLM([FakeLLM(model="a", responder=_exhausted), FakeLLM(model="b", responder=_exhausted)])
    chat = FakeChat(make_core(connect, llm=chain))
    chat.say("any remote jobs?")
    assert AT_CAPACITY in chat.text and "/help" in chat.text


@pytest.mark.db
def test_resume_upload_at_capacity_offers_the_questions(env):
    from app.bot.core import AT_CAPACITY
    from tests.fakes.fake_telegram import FakeChat
    from tests.test_bot_db import RESUME_TEXT, make_core
    connect = env
    chat = FakeChat(make_core(connect, resume_llm=FakeLLM(responder=_exhausted)))
    chat.command("start")
    chat.tap("I agree")
    chat.tap("Upload my resume")
    chat.upload(RESUME_TEXT.encode(), "cv.pdf")
    assert AT_CAPACITY in chat.text and "5 quick questions" in chat.text
