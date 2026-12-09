"""Bot pieces that need no database: questions, formatting, resume, agent, notifier."""

from datetime import datetime, timezone

import httpx
import pytest

from app.bot.agent import AgentContext, PreferenceChanges, add_turns, build_prompt, decide, parse_changes
from app.bot.messages import Button, Outgoing, format_explanation, format_match, format_profile
from app.bot.notifier import FakeNotifier, NotifierError, TelegramNotifier, send_message_payload
from app.bot.questions import AnswerError, answer, build_profile, seniority_for
from app.bot.resume import ResumeError, clean_resume, extract_profile, pdf_to_text
from app.llm import FakeLLM
from app.profile import Profile
from scripts.nightly import next_delivery

PROFILE = Profile(target_roles=["Backend developer"], skills=["Python", "FastAPI"], countries=["IN"],
                  seniority=["intern", "entry"])

DETAILS = {
    "title": "SDE <Intern>", "company": "AiPrise & Co", "location": "Bengaluru", "url": "https://x.test/1?a=1&b=2",
    "fit_score": 8.0, "low_confidence": False, "concerns": ["Onsite only"],
    "reasons": [
        {"claim": "React matches", "quote": "Strong TypeScript and React", "profile_match": "skill: React"},
        {"claim": "Python too", "quote": "Pick up backend work (Python) when a feature needs it",
         "profile_match": "skill: Python"},
        {"claim": "third", "quote": "A third quoted line here", "profile_match": "seniority: entry"},
    ],
}


# --- questions -------------------------------------------------------------------

def test_answers_build_a_profile():
    draft = {}
    for key, text in [("roles", "Backend developer, Data analyst"), ("skills", "Python, CI/CD, SQL"),
                      ("years", "0"), ("locations", "IN,remote"), ("dealbreakers", "none")]:
        draft.update(answer(key, text))
    p = build_profile(draft)
    assert p.target_roles == ["Backend developer", "Data analyst"] and p.skills == ["Python", "CI/CD", "SQL"]
    assert p.functions == ["engineering", "data_ml"] and p.seniority == ["intern", "entry"]
    assert p.countries == ["IN"] and p.remote_ok and not p.remote_only and p.dealbreakers == []


@pytest.mark.parametrize(("text", "expected"), [
    ("Bengaluru, Germany", {"countries": ["IN", "DE"], "remote_ok": False, "remote_only": False}),
    ("IN, remote only", {"countries": ["IN"], "remote_ok": True, "remote_only": True}),
    ("remote", {"countries": [], "remote_ok": True, "remote_only": False}),
])
def test_location_answers(text, expected):
    assert answer("locations", text) == expected


@pytest.mark.parametrize(("key", "text"), [("roles", " "), ("years", "lots"), ("locations", "Atlantis"),
                                           ("locations", "anywhere")])
def test_bad_answers_are_explained(key, text):
    with pytest.raises(AnswerError):
        answer(key, text)


def test_years_to_seniority():
    assert answer("years", "3")["seniority"] == ["mid", "senior"]
    assert seniority_for(0.5) == ["intern", "entry"] and seniority_for(2, student=True) == ["intern", "entry"]


# --- formatting ------------------------------------------------------------------

def test_match_message_quotes_in_italics_and_escapes():
    text = format_match(DETAILS)
    assert "<b>SDE &lt;Intern&gt;</b>" in text and "AiPrise &amp; Co" in text and "8/10" in text
    assert "<i>“Strong TypeScript and React”</i>" in text and "third" not in text  # 2 reasons shown
    assert "Onsite only" in text and 'href="https://x.test/1?a=1&amp;b=2"' in text
    assert "Low confidence" not in text
    assert "Low confidence" in format_match({**DETAILS, "low_confidence": True})


def test_explanation_has_all_reasons_and_profile_items():
    text = format_explanation(DETAILS)
    assert text.count("<i>") == 3 and "[skill: React]" in text and "Onsite only" in text


@pytest.mark.parametrize(("update", "shown"), [
    ({}, "<b>Remote:</b> no"),
    ({"remote_ok": True}, "<b>Remote:</b> yes"),
    ({"remote_only": True, "remote_ok": True}, "<b>Remote:</b> only (no onsite or hybrid)"),
])
def test_profile_summary_shows_remote_explicitly(update, shown):
    text = format_profile(PROFILE.model_copy(update=update))
    assert "Backend developer" in text and "<b>Locations:</b> IN" in text and shown in text


# --- profile additions ---------------------------------------------------------------

def test_remote_only_maps_to_filters_and_keeps_old_hashes():
    before = Profile(target_roles=["x"])
    assert before.profile_hash() == Profile(target_roles=["x"], remote_only=False).profile_hash()
    assert before.profile_hash() != Profile(target_roles=["x"], remote_only=True).profile_hash()
    f = Profile(target_roles=["x"], remote_only=True).search_filters(exclude_job_ids=[5])
    assert f.remote_only and f.remote_ok and list(f.exclude_job_ids) == [5]


# --- resume ------------------------------------------------------------------------

RESUME = """Asha Rao | asha.rao@example.com | +91 98765 43210 | linkedin.com/in/asha
Final-year B.Tech Computer Science student, Kolkata. Looking for backend developer roles.
Projects: built a FastAPI service with PostgreSQL and Docker; a React dashboard; Spring Boot REST API.
Skills: Python, FastAPI, Java, Spring Boot, React, SQL, Git. Internship: 3 months at a startup
working on Python microservices and writing tests with pytest for payments flows and APIs."""


def test_clean_resume_redacts_contact_details():
    text = clean_resume(RESUME)
    assert "example.com" not in text and "98765" not in text and "linkedin" not in text
    assert "[email]" in text and "[phone]" in text and "FastAPI" in text


def test_extract_profile_one_llm_call():
    llm = FakeLLM.scripted([{"target_roles": ["Backend developer"], "skills": ["Python", "FastAPI"],
                             "years_exp": 0, "student": True, "countries": ["India"], "remote_ok": False}])
    draft = extract_profile(llm, clean_resume(RESUME))
    assert len(llm.calls) == 1 and "[email]" in llm.prompts[0] and "asha.rao" not in llm.prompts[0]
    assert draft["countries"] == ["IN"] and draft["seniority"] == ["intern", "entry"]
    assert build_profile(draft).functions == ["engineering"]


def test_resume_without_text_is_rejected_before_the_llm():
    llm = FakeLLM()
    with pytest.raises(ResumeError, match="scanned"):
        extract_profile(llm, "Asha Rao")
    assert llm.calls == []


def _tiny_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(out)


def test_pdf_to_text():
    assert "Python FastAPI developer" in pdf_to_text(_tiny_pdf("Python FastAPI developer"))
    with pytest.raises(ResumeError):
        pdf_to_text(b"not a pdf")


# --- agent --------------------------------------------------------------------------

def test_preference_changes_apply():
    new, notes = PreferenceChanges(remote_only=True, add_dealbreakers=["night shift"],
                                   add_skills=["python", "Docker"], countries=["India"]).apply(PROFILE)
    assert new.remote_only and new.remote_ok and new.dealbreakers == ["night shift"]
    assert new.skills == ["Python", "FastAPI", "Docker"] and new.countries == ["IN"]
    assert "remote jobs only (no onsite or hybrid)" in notes and "added skill: Docker" in notes
    same, notes = PreferenceChanges(add_skills=["Python"]).apply(PROFILE)
    assert same == PROFILE and notes == []


def test_parse_changes_rejects_unknown_fields():
    assert parse_changes({"changes": {"remote_only": True}}).remote_only is True
    with pytest.raises(Exception):
        parse_changes({"changes": {"salary_vibes": "high"}})


def test_agent_prompt_carries_context_and_memory_folds_in_the_same_call():
    turns = []
    for i in range(5):
        turns = add_turns(turns, f"user message {i}", f"bot reply {i}")
    assert len(turns) == 10
    ctx = AgentContext(PROFILE, [{"job_id": 42, "details": DETAILS, "feedback": "up"}], turns, "likes Python")
    llm = FakeLLM.scripted([{"reply": "Hi!", "tool": None, "summary": "Wants backend roles; said hi."}])
    step = decide(llm, ctx, "hello")
    prompt = llm.prompts[0]
    assert len(llm.calls) == 1
    assert "job_id 42: SDE <Intern> at AiPrise & Co (fit 8.0, feedback up)" in prompt
    assert "likes Python" in prompt and "user message 4" in prompt and "MEMORY:" in prompt
    assert len(step.turns) == 8 and step.turns[0]["text"] == "user message 1"
    assert step.summary == "Wants backend roles; said hi."

    short = AgentContext(PROFILE, [], turns[:4], "")
    step = decide(FakeLLM.scripted([{"reply": "ok"}]), short, "hi")
    assert step.turns == turns[:4] and step.summary == ""
    assert "MEMORY:" not in build_prompt(short, "hi", [])


# --- notifier -----------------------------------------------------------------------

def test_send_message_payload():
    payload = send_message_payload(Outgoing(7, "<b>hi</b>", [[Button("👍", "fb:1:up"), Button("Job", url="https://x")]]))
    assert payload["parse_mode"] == "HTML" and payload["chat_id"] == 7
    assert payload["reply_markup"]["inline_keyboard"] == [[{"text": "👍", "callback_data": "fb:1:up"},
                                                         {"text": "Job", "url": "https://x"}]]


def test_telegram_notifier_retries_429_and_never_leaks_the_token():
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, json={"ok": False, "parameters": {"retry_after": 3}})
        return httpx.Response(403, json={"ok": False, "description": "Forbidden: bot was blocked by the user"})

    slept = []
    n = TelegramNotifier("123:SECRET", http=httpx.Client(transport=httpx.MockTransport(handler)), sleep=slept.append)
    with pytest.raises(NotifierError) as err:
        n.send(Outgoing(1, "hi"))
    assert slept == [3.0] and len(calls) == 2 and "SECRET" not in str(err.value) and "blocked" in str(err.value)
    assert "SECRET" not in repr(n)


def test_fake_notifier():
    n = FakeNotifier(fail_for={2})
    n.send(Outgoing(1, "a"))
    with pytest.raises(NotifierError):
        n.send(Outgoing(2, "b"))
    assert [m.text for m in n.to(1)] == ["a"]


# --- nightly / telegram adapter --------------------------------------------------------

def test_next_delivery_is_the_next_morning_in_ist():
    evening_ist = datetime(2026, 12, 9, 16, 30, tzinfo=timezone.utc)  # 22:00 IST
    nxt = next_delivery(evening_ist, "08:00", "Asia/Kolkata")
    assert nxt.isoformat() == "2026-12-10T08:00:00+05:30"
    early = datetime(2026, 12, 9, 1, 0, tzinfo=timezone.utc)  # 06:30 IST
    assert next_delivery(early, "08:00", "Asia/Kolkata").isoformat() == "2026-12-09T08:00:00+05:30"


def test_telegram_markup_and_application_build_offline():
    from app.bot.core import BotCore
    from app.bot.telegram_app import build_application, markup

    m = markup([[Button("👍", "fb:1:up"), Button("Job", url="https://x")]])
    assert m.inline_keyboard[0][0].callback_data == "fb:1:up" and m.inline_keyboard[0][1].url == "https://x"
    assert markup([]) is None
    app = build_application("123456:ABCdef", BotCore(connect=None, llm=FakeLLM()))  # no network until run
    assert app.bot_data["core"] is not None
