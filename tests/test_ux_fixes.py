"""Company cap, rerank_v3 prompt, display names, bot status/remote flow, worker warm-up, plain dealbreakers."""

import functools

import pytest

from app.bot import queue, store
from app.bot.agent import PreferenceChanges
from app.bot.core import BotCore
from app.bot.messages import format_profile
from app.bot.notifier import FakeNotifier
from app.bot.worker import Worker
from app.db import get_connection
from app.embeddings import FakeEmbedder
from app.embeddings.indexer import embed_pending
from app.ingest.companies import display_company, squash
from app.ingest.pipeline import run_ingest
from app.llm import FakeLLM
from app.matching.dealbreakers import describe_dealbreaker, find_dealbreaker
from app.matching.engine import (
    PROMPT_VERSION, PROMPTS_DIR, Candidate, ClaimStyle, Match, build_prompt, load_prompt, match_profile, pick_top,
)
from app.matching.grounding import GroundedReason
from app.migrate import migrate
from app.profile import Profile
from app.retrieval.hybrid import SearchFilters, SearchHit, hybrid_search
from tests.fakes.fake_source import FakeJobSource, make_posting
from tests.fakes.fake_telegram import FakeChat
from tests.test_matching import _jd, responder

PROFILE = Profile(target_roles=["backend engineer"], skills=["Python", "FastAPI", "PostgreSQL"], countries=["IN"])


def _hit(i, company, score=0.03):
    return SearchHit(i, f"Job {i}", company, "Bengaluru", None, "IN", False, "entry", None, "engineering",
                     None, None, 0.0, score, i, i)


def _match(i, company, fit, low=False):
    return Match(_hit(i, company), fit, [], [], from_cache=False, reasked=False, low_confidence=low)


# --- 1. one job per company in the final list ------------------------------------------

def test_pick_top_caps_each_company_at_one_and_fills_from_others():
    scored = [_match(1, "Hevo Data", 9), _match(2, "hevo data", 8.5), _match(3, "AiPrise", 8),
              _match(4, "AiPrise", 7), _match(5, "Rubrik", 6)]
    picked, capped = pick_top(scored, 3)
    assert [m.hit.id for m in picked] == [1, 3, 5] and capped == 2


def test_pick_top_low_confidence_fillers_also_capped():
    scored = [_match(1, "Acme", 8), _match(2, "Acme", 4, low=True), _match(3, "Beta", 3, low=True)]
    picked, _ = pick_top(scored, 3)
    assert [m.hit.id for m in picked] == [1, 3]


# --- 2/3. rerank_v3 prompt --------------------------------------------------------------

def test_v4_is_default_and_v2_is_unchanged():
    assert PROMPT_VERSION == "rerank_v4"  # v3 wording, focused job text
    v2 = (PROMPTS_DIR / "rerank_v2.txt").read_text(encoding="utf-8")
    assert "CANDIDATE" in v2 and "second person" not in v2 and "under 15 words" not in v2.lower()


def test_v3_prompt_rules_for_claims_and_concerns():
    c = Candidate(_hit(7, "Acme"), "Build APIs in Python", "h")
    prompt = build_prompt(PROFILE, [c], load_prompt("rerank_v3"), prompt_version="rerank_v3")
    assert "UNDER 15 words" in prompt and 'Never write "candidate"' in prompt and "sentence case" in prompt
    assert "ONLY for a real conflict" in prompt and "Pune office, no remote" in prompt
    assert "pay not stated" in prompt and "Locations: IN" in prompt
    retry = build_prompt(PROFILE, [c], load_prompt("rerank_v3"), ["x y z"], prompt_version="rerank_v3")
    assert "second person" in retry


def test_claim_style_counts():
    style = ClaimStyle()
    style.add([GroundedReason("You know Python, and they need Python APIs.", "q", "exact", 1.0),
               GroundedReason("The candidate's Python skill matches", "q", "exact", 1.0),
               GroundedReason(" ".join(["word"] * 15), "q", "exact", 1.0)])
    assert (style.kept, style.third_person, style.over_15_words) == (3, 1, 1)


# --- 4. company display names -------------------------------------------------------------

@pytest.mark.parametrize(("stored", "shown"), [
    ("Hevodata", "Hevo Data"), ("Aiprise", "AiPrise"), ("Cred", "CRED"), ("Openai", "OpenAI"),
    ("Rubrik Job Board", "Rubrik"), ("HackerRank Careers", "HackerRank"),
    ("ZoomInfo Technologies LLC", "ZoomInfo"), ("Acme Careers Inc", "Acme"), ("Grafana Labs", "Grafana Labs"),
    ("Some New Co", "Some New Co"),
])
def test_display_company(stored, shown):
    assert display_company(stored) == shown


def test_squash():
    assert squash("Hevo Data") == squash("hevodata") == squash("hevo-data") == "hevodata"


@pytest.mark.db
def test_display_names_backfilled_and_used_in_search(fresh_db):
    migrate(fresh_db)
    postings = [make_posting("h1", company="Hevodata", title="Backend Engineer", description=_jd("payments")),
                make_posting("r1", company="Rubrik Job Board", title="Backend Engineer", description=_jd("orders"))]
    with get_connection(fresh_db, autocommit=True) as conn:
        run_ingest(conn, [FakeJobSource("a", postings)], delay_s=0)  # refresh_derived fills company_display
        embed_pending(conn, FakeEmbedder())
        raw = sorted(r[0] for r in conn.execute("SELECT company FROM jobs"))
        hits = hybrid_search(conn, FakeEmbedder(), "backend engineer", SearchFilters(), limit=10)
        assert raw == ["Hevodata", "Rubrik Job Board"]  # stored name untouched (content_hash)
        assert sorted(h.company for h in hits) == ["Hevo Data", "Rubrik"]
        for rule in ("hevo data", "Hevodata", "HEVO-DATA"):
            hits = hybrid_search(conn, FakeEmbedder(), "backend engineer", SearchFilters(exclude_companies=[rule]))
            assert [h.company for h in hits] == ["Rubrik"]


# --- 5. bot messages -------------------------------------------------------------------

@pytest.fixture
def connect(fresh_db):
    migrate(fresh_db)
    connect = functools.partial(get_connection, fresh_db, autocommit=True)
    with connect() as conn:
        run_ingest(conn, [FakeJobSource("a", [
            make_posting("a1", company="Acme", title="Backend Engineer, Payments", description=_jd("payments")),
            make_posting("a2", company="Acme", title="Backend Engineer, Ledger", description=_jd("ledger")),
            make_posting("b1", company="Beta", title="Backend Engineer, Orders", description=_jd("orders")),
            make_posting("g1", company="Gamma", title="Backend Engineer, Search", description=_jd("search")),
        ])], delay_s=0)
        embed_pending(conn, FakeEmbedder())
    return connect


@pytest.mark.db
def test_running_request_says_working_now(connect):
    with connect() as conn:
        user = store.create_user(conn, 1001, "Asha")
        store.save_profile(conn, user.id, PROFILE)
    chat = FakeChat(BotCore(connect=connect, llm=FakeLLM()))
    chat.command("matches")
    assert "#1 in the queue" in chat.text
    with connect() as conn:
        queue.claim(conn)  # a worker picked it up
    chat.command("matches")
    assert chat.text.startswith("Working on your matches now") and "queue" not in chat.text


@pytest.mark.db
def test_engine_final_list_has_one_job_per_company(connect):
    with connect() as conn:
        ids = dict(conn.execute("SELECT source_job_id, id FROM jobs").fetchall())
        scores = {ids["a1"]: 9, ids["a2"]: 8.5, ids["b1"]: 6, ids["g1"]: 5}
        result = match_profile(conn, FakeEmbedder(), FakeLLM(responder=responder(scores)), PROFILE,
                               prompt_version="rerank_v3", record_run=False)
    assert [m.hit.id for m in result.matches] == [ids["a1"], ids["b1"], ids["g1"]]
    assert result.stats.company_capped == 1
    assert result.stats.claims_shown.kept == 9 and result.stats.as_dict()["claims_all"]["kept"] == 12


# --- 6. worker warm-up --------------------------------------------------------------------

class CountingEmbedder(FakeEmbedder):
    def __init__(self):
        super().__init__()
        self.queries = []

    def embed_query(self, text):
        self.queries.append(text)
        return super().embed_query(text)


def test_worker_warm_up_embeds_one_query_and_reports_time(caplog):
    embedder = CountingEmbedder()
    worker = Worker(connect=None, embedder=embedder, llm=FakeLLM(), notifier=FakeNotifier())
    with caplog.at_level("INFO", logger="app.bot.worker"):
        seconds = worker.warm_up()
    assert len(embedder.queries) == 1 and seconds >= 0
    assert "ready in" in caplog.text


def test_worker_script_warms_up_before_the_loop():
    from pathlib import Path
    src = Path("scripts/worker.py").read_text(encoding="utf-8")
    assert src.index("worker.warm_up()") < src.index("worker.run_once()") < src.index("worker.run_forever(")


# --- 7. dealbreakers in plain words ------------------------------------------------------

@pytest.mark.parametrize(("rule", "plain"), [
    ("city:Pune", "Not in Pune"), ("company:Acme", "Not at Acme"), ("night shift", "No night shift"),
    ("title:manager", "No “manager” in the job title"), ("no unpaid roles", "No unpaid roles"),
])
def test_describe_dealbreaker(rule, plain):
    assert describe_dealbreaker(rule) == plain


def test_city_dealbreaker_only_for_jobs_only_there():
    def hit(location, remote=False):
        return find_dealbreaker(["city:Pune"], title="Dev", company="X", description="", location=location,
                                is_remote=remote)
    assert hit("Pune, Maharashtra, India") is not None
    assert hit("Pune / Bengaluru") is None and hit("Pune", remote=True) is None and hit("Bengaluru") is None


def test_company_dealbreaker_is_loose():
    assert find_dealbreaker(["company:hevodata"], title="Dev", company="Hevo Data", description="") is not None


def test_plain_dealbreakers_in_profile_and_agent_confirmation():
    profile = PROFILE.model_copy(update={"dealbreakers": ["city:Pune", "night shift"]})
    assert "<b>Dealbreakers:</b> Not in Pune; No night shift" in format_profile(profile)
    assert "Dealbreakers: Not in Pune; No night shift" in profile.describe()
    new, notes = PreferenceChanges(add_dealbreakers=["city:Pune"]).apply(PROFILE)
    assert new.dealbreakers == ["city:Pune"] and notes == ["added dealbreaker: Not in Pune"]
