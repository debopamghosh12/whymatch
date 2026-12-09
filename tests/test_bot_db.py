"""Bot + queue + worker end to end on a throwaway DB (FakeLLM, FakeEmbedder, fake Telegram)."""

import functools
import re
import threading
from datetime import datetime, timedelta, timezone

import pytest

from app.bot import queue, store
from app.bot.core import BotCore
from app.bot.notifier import FakeNotifier
from app.bot.worker import Worker
from app.db import get_connection
from app.embeddings import FakeEmbedder
from app.embeddings.indexer import embed_pending
from app.ingest.pipeline import run_ingest
from app.llm import FakeLLM
from app.migrate import migrate
from app.profile import Profile
from scripts.nightly import enqueue_nightly
from tests.fakes.fake_source import FakeJobSource
from tests.fakes.fake_telegram import FakeChat
from tests.test_matching import POSTINGS, responder

pytestmark = pytest.mark.db

RESUME_TEXT = (
    "Asha Rao asha.rao@example.com +91 98765 43210\n"
    "Final-year computer science student in Kolkata looking for backend developer roles. "
    "Built FastAPI and Spring Boot services with PostgreSQL, a React dashboard, and wrote pytest suites. "
    "Internship: three months on Python microservices for payments at a startup."
)
EXTRACT = {"target_roles": ["Backend developer"], "skills": ["Python", "FastAPI", "PostgreSQL"],
           "years_exp": 0, "student": True, "countries": ["IN"], "remote_ok": True}
BACKEND = Profile(target_roles=["backend engineer"], skills=["Python", "FastAPI", "PostgreSQL"], countries=["IN"],
                  dealbreakers=["night shift"])


@pytest.fixture
def env(fresh_db):
    migrate(fresh_db)
    connect = functools.partial(get_connection, fresh_db, autocommit=True)
    with connect() as conn:
        run_ingest(conn, [FakeJobSource("a", POSTINGS)], delay_s=0)
        embed_pending(conn, FakeEmbedder())
        ids = dict(conn.execute("SELECT source_job_id, id FROM jobs").fetchall())
    return connect, ids


def make_core(connect, llm=None, **kw) -> BotCore:
    return BotCore(connect=connect, llm=llm or FakeLLM(), pdf_reader=lambda data: data.decode(), **kw)


def onboard(connect, chat_id=1001, profile: Profile = BACKEND) -> store.User:
    """A consented user with a saved profile."""
    with connect() as conn:
        user = store.create_user(conn, chat_id, "Asha")
        store.save_profile(conn, user.id, profile)
        return store.get_user(conn, chat_id)


# --- onboarding --------------------------------------------------------------------------

def test_nothing_is_stored_before_consent(env):
    connect, _ = env
    chat = FakeChat(make_core(connect))
    chat.command("start")
    assert "What I store" in chat.text and "/delete" in chat.text
    chat.say("hello")
    assert "Tap /start" in chat.text
    with connect() as conn:
        assert conn.execute("SELECT count(*) FROM users").fetchone()[0] == 0


def test_onboarding_with_quick_questions(env):
    connect, _ = env
    chat = FakeChat(make_core(connect))
    chat.command("start")
    chat.tap("I agree")
    chat.tap("quick questions")
    assert "1/5" in chat.text
    chat.say("Backend developer, Full stack developer")
    chat.say("Python, FastAPI, React")
    chat.say("lots")  # invalid: asked again
    assert "number of years" in chat.text and "3/5" in chat.text
    chat.tap("0 (student")
    chat.tap("India + remote")
    chat.say("night shift, unpaid")
    assert "profile is saved" in chat.text
    with connect() as conn:
        user = store.get_user(conn, 1001)
        profile, version = store.get_profile(conn, user.id)
    assert user.name == "Asha" and user.consent_at is not None and user.state == {}
    assert profile.target_roles == ["Backend developer", "Full stack developer"]
    assert profile.seniority == ["intern", "entry"] and profile.countries == ["IN"] and profile.remote_ok
    assert profile.dealbreakers == ["night shift", "unpaid"] and version == 1


def test_onboarding_from_resume_text(env):
    connect, _ = env
    llm = FakeLLM.scripted([EXTRACT])
    chat = FakeChat(make_core(connect, llm))
    chat.command("start")
    chat.tap("I agree")
    chat.tap("resume")
    chat.upload(b"x", file_name="cv.docx", mime="application/msword")
    assert "PDF" in chat.text
    chat.upload(RESUME_TEXT.encode())
    assert "what I got from your resume" in chat.text and "Backend developer" in chat.text
    assert len(llm.calls) == 1 and "asha.rao" not in llm.prompts[0]
    chat.tap("Edit")
    chat.tap("Skills")
    chat.say("Python, Go")
    assert "Looks right" in chat.messages[-1].button_labels()[0]
    chat.tap("Looks right")
    assert "profile is saved" in chat.text
    with connect() as conn:
        user = store.get_user(conn, 1001)
        profile, _ = store.get_profile(conn, user.id)
        resume = conn.execute("SELECT resume_text FROM profiles WHERE user_id = %s", (user.id,)).fetchone()[0]
    assert profile.skills == ["Python", "Go"] and profile.seniority == ["intern", "entry"]
    assert "Kolkata" in resume and "asha.rao@example.com" not in resume and "[email]" in resume


def test_profile_and_edit_one_field(env):
    connect, _ = env
    onboard(connect)
    chat = FakeChat(make_core(connect))
    chat.command("profile")
    assert "backend engineer" in chat.text
    chat.command("edit")
    chat.tap("Locations")
    chat.tap("Remote only")
    assert "Updated" in chat.text
    with connect() as conn:
        profile, version = store.get_profile(conn, store.get_user(conn, 1001).id)
    assert profile.remote_only and profile.skills == BACKEND.skills and version == 2


# --- queue ----------------------------------------------------------------------------

def _users(connect, n):
    with connect() as conn:
        return [store.create_user(conn, 5000 + i, None).id for i in range(n)]


def test_two_workers_cannot_claim_the_same_request(env, fresh_db):
    connect, _ = env
    a, b = _users(connect, 2)
    with connect() as conn:
        r1 = queue.enqueue(conn, a).request_id
        r2 = queue.enqueue(conn, b).request_id
    with get_connection(fresh_db) as worker1, connect() as worker2:  # worker1 holds its claim uncommitted
        got1 = queue.claim(worker1)
        got2 = queue.claim(worker2)
        assert got1.id == r1 and got2.id == r2  # r1 is locked: skipped, not double-claimed
        assert queue.claim(worker2) is None
    with connect() as conn:
        assert {r[0] for r in conn.execute("SELECT status FROM match_requests")} == {"running"}


def test_concurrent_claims_are_unique(env):
    connect, _ = env
    users = _users(connect, 12)
    with connect() as conn:
        for u in users:
            queue.enqueue(conn, u, "on_demand")
            queue.enqueue(conn, u, "nightly")
    claimed, lock = [], threading.Lock()

    def drain():
        with connect() as conn:
            while (req := queue.claim(conn)) is not None:
                with lock:
                    claimed.append(req.id)

    threads = [threading.Thread(target=drain) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(claimed) == 24 and len(set(claimed)) == 24


def test_claim_order_positions_and_stale_requeue(env):
    connect, _ = env
    a, b, c = _users(connect, 3)
    with connect() as conn:
        n1 = queue.enqueue(conn, a, "nightly")
        later = queue.enqueue(conn, c, "nightly", run_after=datetime.now(timezone.utc) + timedelta(hours=8))
        d1 = queue.enqueue(conn, b, "on_demand")
        assert d1.position == 1 and queue.queue_position(conn, n1.request_id) == 2
        again = queue.enqueue(conn, b, "on_demand")
        assert not again.created and again.request_id == d1.request_id
        assert queue.claim(conn).id == d1.request_id  # on-demand first
        assert queue.claim(conn).id == n1.request_id
        assert queue.claim(conn) is None  # the morning one isn't due
        conn.execute("UPDATE match_requests SET started_at = now() - interval '1 hour' WHERE id = %s",
                     (n1.request_id,))
        assert queue.requeue_stale(conn) == 1
        assert queue.claim(conn).id == n1.request_id
        assert later.created


# --- worker / delivery ------------------------------------------------------------------

def make_worker(connect, notifier, llm=None):
    return Worker(connect=connect, embedder=FakeEmbedder(), llm=llm or FakeLLM(responder=responder({})),
                  notifier=notifier)


def test_matches_command_queues_and_worker_delivers(env):
    connect, ids = env
    onboard(connect)
    chat = FakeChat(make_core(connect))
    chat.command("matches")
    assert "Working on it" in chat.text and "#1 in the queue" in chat.text
    chat.command("matches")
    assert "already working" in chat.text
    notifier = FakeNotifier()
    assert make_worker(connect, notifier).run_once() is True
    sent = notifier.to(1001)
    assert sent[0].text == "Here are your matches:" and len(sent) == 4
    match = sent[1]
    assert "<i>“" in match.text and "/10" in match.text and "View the job" in match.text
    assert [b.text for b in match.buttons[0]] == ["👍", "👎"]
    with connect() as conn:
        req = conn.execute("SELECT status, delivered, run_id FROM match_requests").fetchone()
        assert req[0] == "done" and req[1] == 3 and req[2] is not None
        delivered = store.delivered_job_ids(conn, store.get_user(conn, 1001).id)
    assert ids["night"] not in delivered and len(delivered) == 3  # dealbreaker respected


def test_no_job_is_delivered_twice(env):
    connect, ids = env
    user = onboard(connect)
    notifier = FakeNotifier()
    worker = make_worker(connect, notifier)
    for _ in range(3):
        with connect() as conn:
            queue.enqueue(conn, user.id)
        worker.run_once()
    with connect() as conn:
        rows = conn.execute("SELECT job_id FROM delivered_matches WHERE user_id = %s", (user.id,)).fetchall()
        assert store.record_delivery(conn, user.id, rows[0][0], None, None, {}) is None
    job_ids = [r[0] for r in rows]
    assert len(job_ids) == len(set(job_ids)) == 4  # 5 postings, one dealbreaker
    texts = [m.text for m in notifier.to(1001)]
    assert texts.count("No new matches right now. I'll keep looking every night (new jobs come in daily).") == 1


def test_failed_send_is_not_recorded_and_worker_keeps_going(env):
    connect, _ = env
    blocked = onboard(connect, chat_id=1)
    ok = onboard(connect, chat_id=2)
    with connect() as conn:
        queue.enqueue(conn, blocked.id)
        queue.enqueue(conn, ok.id)
    notifier = FakeNotifier(fail_for={1})
    worker = make_worker(connect, notifier)
    assert worker.run_once() and worker.run_once()
    with connect() as conn:
        statuses = dict(conn.execute("SELECT user_id, status FROM match_requests").fetchall())
        error = conn.execute("SELECT error FROM match_requests WHERE user_id = %s", (blocked.id,)).fetchone()[0]
        assert statuses == {blocked.id: "failed", ok.id: "done"} and "blocked" in error
        assert store.delivered_job_ids(conn, blocked.id) == []
    assert len(notifier.to(2)) == 4


def test_llm_failure_fails_one_request_only(env):
    connect, _ = env
    user = onboard(connect)

    def boom(prompt):
        raise RuntimeError("provider exploded")

    other = onboard(connect, chat_id=2)
    with connect() as conn:
        queue.enqueue(conn, user.id)
    notifier = FakeNotifier()
    # an unexpected exception escapes the engine: that request fails, the user is told
    make_worker(connect, notifier, FakeLLM(responder=boom)).run_once()
    with connect() as conn:
        status, error = conn.execute("SELECT status, error FROM match_requests").fetchone()
        queue.enqueue(conn, other.id)
    assert status == "failed" and "provider exploded" in error
    assert "something went wrong" in notifier.to(1001)[-1].text
    make_worker(connect, notifier).run_once()  # the next user's request still runs
    assert len(notifier.to(2)) == 4


def test_rate_limit_on_demand(env):
    connect, _ = env
    user = onboard(connect)
    core = make_core(connect, daily_limit=2)
    chat = FakeChat(core)
    with connect() as conn:
        for _ in range(2):
            rid = queue.enqueue(conn, user.id).request_id
            queue.finish(conn, rid, run_id=None, profile_hash=None, delivered=0)
    chat.command("matches")
    assert "used your 2 searches" in chat.text
    with connect() as conn:
        conn.execute("UPDATE match_requests SET status = 'failed'")  # our failures don't count
    chat.command("matches")
    assert "Working on it" in chat.text


def test_feedback_buttons_save(env):
    connect, _ = env
    onboard(connect)
    notifier = FakeNotifier()
    chat = FakeChat(make_core(connect))
    chat.command("matches")
    make_worker(connect, notifier).run_once()
    chat.messages.extend(notifier.to(1001))  # the worker's messages arrive in the same chat
    chat.tap("👎")
    assert chat.last.toast == "Thanks! 👎 saved"
    assert [b.text for b in chat.last.replace_buttons[0]] == ["👍", "👎 ✓"]
    with connect() as conn:
        rows = conn.execute("SELECT feedback, feedback_at IS NOT NULL FROM delivered_matches "
                            "WHERE feedback IS NOT NULL").fetchall()
    assert rows == [("down", True)]


def test_pause_resume_and_nightly(env):
    connect, _ = env
    a = onboard(connect, chat_id=1)
    b = onboard(connect, chat_id=2)
    with connect() as conn:
        store.create_user(conn, 3, None)  # no profile: skipped
    FakeChat(make_core(connect), chat_id=2).command("pause")
    morning = datetime.now(timezone.utc) + timedelta(hours=9)
    with connect() as conn:
        assert enqueue_nightly(conn, morning) == (1, 0)
        assert enqueue_nightly(conn, morning) == (0, 1)  # already waiting
        assert queue.claim(conn) is None  # not due before the morning
        users = [r[0] for r in conn.execute("SELECT user_id FROM match_requests WHERE kind = 'nightly'")]
    assert users == [a.id] and b.id not in users


# --- /delete -------------------------------------------------------------------------

def test_delete_removes_everything(env):
    connect, _ = env
    user = onboard(connect)
    chat = FakeChat(make_core(connect, FakeLLM.scripted([{"reply": "hi", "tool": None}])))
    chat.say("hello")  # agent memory row
    chat.command("matches")
    make_worker(connect, FakeNotifier()).run_once()
    other = onboard(connect, chat_id=2, profile=BACKEND.model_copy(update={"skills": ["Go"]}))
    with connect() as conn:
        queue.enqueue(conn, other.id)
    make_worker(connect, FakeNotifier()).run_once()

    def count(conn, uid):
        return {t: conn.execute(f"SELECT count(*) FROM {t} WHERE user_id = %s", (uid,)).fetchone()[0]
                for t in ("profiles", "match_requests", "delivered_matches", "agent_memory")}

    with connect() as conn:
        assert all(count(conn, user.id).values())
        my_hash = BACKEND.profile_hash()
        assert conn.execute("SELECT count(*) FROM llm_rerank_cache WHERE profile_hash = %s", (my_hash,)).fetchone()[0]
        runs_before = conn.execute("SELECT count(*) FROM match_runs").fetchone()[0]
    chat.command("delete")
    assert "Are you sure" in chat.text
    chat.tap("Cancel")
    with connect() as conn:
        assert store.get_user(conn, 1001) is not None
    chat.command("delete")
    chat.tap("Yes, delete")
    assert "deleted" in chat.text
    with connect() as conn:
        assert store.get_user(conn, 1001) is None
        assert not any(count(conn, user.id).values())
        assert conn.execute("SELECT count(*) FROM llm_rerank_cache WHERE profile_hash = %s", (my_hash,)).fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM match_runs").fetchone()[0] == runs_before - 1
        kept = count(conn, other.id)  # the other user is untouched (they never chatted: no memory row)
        assert kept["profiles"] == 1 and kept["match_requests"] == 1 and kept["delivered_matches"] == 3
    chat.command("profile")
    assert "Tap /start" in chat.text


# --- agent ----------------------------------------------------------------------------

def agent_llm():
    """Stands in for the model: picks a tool from the latest message, using only what the prompt shows."""
    def respond(prompt: str) -> dict:
        message = prompt.split("USER'S LATEST MESSAGE\n", 1)[1].split("\n", 1)[0].lower()
        if "onsite" in message:
            return {"reply": "Got it.", "tool": {"name": "update_preferences", "args": {"changes": {"remote_only": True}}}}
        if "why" in message:
            m = re.search(r"job_id (\d+): [^\n]* at AiPrise", prompt)
            return {"reply": "", "tool": {"name": "explain_match", "args": {"job_id": int(m.group(1))}}}
        if "new matches" in message:
            return {"reply": "On it!", "tool": {"name": "find_matches", "args": {}}}
        if "loved" in message:
            m = re.search(r"job_id (\d+): [^\n]* at AiPrise", prompt)
            return {"reply": "", "tool": {"name": "give_feedback", "args": {"job_id": int(m.group(1)), "value": "up"}}}
        return {"reply": "Hello! Ask me for matches any time.", "tool": None}
    return FakeLLM(responder=respond)


AIPRISE = {"title": "Software Engineer I, Full Stack", "company": "AiPrise", "location": "Bengaluru",
           "url": "https://x.test", "fit_score": 7, "low_confidence": False, "concerns": ["Onsite in Bengaluru"],
           "reasons": [{"claim": "Knows React", "quote": "Strong TypeScript and React", "profile_match": "skill: React"},
                       {"claim": "Python APIs", "quote": "Experience building REST APIs in a backend language like Python",
                        "profile_match": "skill: Python"}]}


def test_agent_tool_selection_on_the_examples(env):
    connect, ids = env
    user = onboard(connect)
    with connect() as conn:
        store.record_delivery(conn, user.id, ids["pay"], None, None, AIPRISE)
    llm = agent_llm()
    chat = FakeChat(make_core(connect, llm))

    def calls_for(text):
        before = len(llm.calls)
        chat.say(text)
        return len(llm.calls) - before

    assert calls_for("I don't want onsite jobs") == 1
    assert "Updated" in chat.text and "remote jobs only" in chat.text
    with connect() as conn:
        profile, version = store.get_profile(conn, user.id)
    assert profile.remote_only and version == 2

    assert calls_for("why did you suggest the AiPrise one?") == 1
    assert "Why I suggested <b>Software Engineer I, Full Stack</b>" in chat.text
    assert "<i>“Strong TypeScript and React”</i>" in chat.text and "Onsite in Bengaluru" in chat.text

    assert calls_for("show me new matches") == 1
    assert "Working on it" in chat.text
    with connect() as conn:
        assert queue.pending(conn, user.id, "on_demand") is not None

    assert calls_for("I loved the AiPrise one") == 1
    with connect() as conn:
        assert store.get_delivery(conn, user.id, ids["pay"])["feedback"] == "up"

    assert calls_for("hi there") == 1 and "Hello!" in chat.text
    with connect() as conn:
        turns, _ = store.get_memory(conn, user.id)
    assert len(turns) == 10 and turns[0]["text"] == "I don't want onsite jobs"
    assert "[tool: update_preferences]" in turns[1]["text"]
    assert "AiPrise" in llm.prompts[-1]  # memory is in the next prompt


def test_agent_handles_bad_tool_args_and_llm_errors(env):
    connect, _ = env
    onboard(connect)
    llm = FakeLLM.scripted([{"reply": "", "tool": {"name": "update_preferences", "args": {"changes": {"vibes": 1}}}}])
    chat = FakeChat(make_core(connect, llm))
    chat.say("make it better")
    assert "couldn't turn that into a profile change" in chat.text

    def down(prompt):
        from app.llm.base import LLMError
        raise LLMError("HTTP 503")

    chat = FakeChat(make_core(connect, FakeLLM(responder=down)))
    chat.say("hello")
    assert "can't answer right now" in chat.text


def test_explain_unknown_job_asks_which(env):
    connect, _ = env
    onboard(connect)
    llm = FakeLLM.scripted([{"reply": "", "tool": {"name": "explain_match", "args": {"job_id": 999999}}}])
    chat = FakeChat(make_core(connect, llm))
    chat.say("why that one?")
    assert "only explain jobs I've sent you" in chat.text


def _resume_draft(connect, extract):
    """A user whose resume-derived draft is waiting for confirmation."""
    chat = FakeChat(make_core(connect, FakeLLM.scripted([extract])))
    chat.command("start")
    chat.tap("I agree")
    chat.tap("resume")
    chat.upload(RESUME_TEXT.encode())
    return chat


def test_commands_while_confirming_keep_the_draft(env):
    connect, _ = env
    chat = _resume_draft(connect, EXTRACT)
    for command in ("matches", "profile", "pause", "start"):
        chat.command(command)
        assert chat.text.startswith("Please confirm your profile first")
        assert "Backend developer" in chat.text
        assert chat.messages[-1].button_labels() == ["👍 Looks right", "✏️ Edit"]
    chat.press("find")
    assert chat.text.startswith("Please confirm your profile first")
    chat.command("help")
    assert "/matches" in chat.text
    with connect() as conn:
        user = store.get_user(conn, 1001)
        assert user.state["step"] == "confirm" and user.state["draft"]["skills"] == EXTRACT["skills"]
        assert not user.paused and store.get_profile(conn, user.id) is None
        assert conn.execute("SELECT count(*) FROM match_requests").fetchone()[0] == 0
    chat.tap("Looks right")
    chat.command("matches")
    assert "Working on it" in chat.text


def test_remote_question_when_resume_does_not_say(env):
    connect, _ = env
    chat = _resume_draft(connect, {**EXTRACT, "remote_ok": None})
    # the question comes alone; the profile is shown once, after it
    assert "Open to remote jobs?" in chat.text and "<b>Skills:</b>" not in chat.text
    assert chat.messages[-1].button_labels() == ["Yes", "No"]
    chat.command("matches")  # still guarded, still asking
    assert "Please confirm your profile first" in chat.text and "Open to remote jobs?" in chat.text
    chat.press("ok")  # an old "Looks right" can't skip the question
    assert "Open to remote jobs?" in chat.text
    shown_before = sum("<b>Skills:</b>" in m.text for m in chat.messages)
    chat.tap("Yes")
    assert "<b>Remote:</b> yes" in chat.text and chat.messages[-1].button_labels() == ["👍 Looks right", "✏️ Edit"]
    chat.tap("Looks right")
    assert "profile is saved" in chat.text and "<b>Skills:</b>" not in chat.text
    assert sum("<b>Skills:</b>" in m.text for m in chat.messages) - shown_before == 1
    with connect() as conn:
        profile, _ = store.get_profile(conn, store.get_user(conn, 1001).id)
    assert profile.remote_ok is True


def test_remote_question_accepts_typed_no(env):
    connect, _ = env
    chat = _resume_draft(connect, {**EXTRACT, "remote_ok": None})
    chat.say("no")
    assert "<b>Remote:</b> no" in chat.text
    chat.tap("Looks right")
    with connect() as conn:
        profile, _ = store.get_profile(conn, store.get_user(conn, 1001).id)
    assert profile.remote_ok is False and not profile.remote_only
