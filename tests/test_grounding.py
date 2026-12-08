import pytest

from app.matching.grounding import (
    FUZZY_MIN,
    GroundingStats,
    JobText,
    ground_reasons,
    normalize_text,
)
from app.matching.schemas import Reason

JD = "\n".join([
    "About the role",
    "",
    "We're building the payments platform used by 50M+ merchants.",
    "- Build REST APIs in Python (FastAPI) and Java/Spring Boot",
    "• Own services end-to-end — from design to on-call",
    "1. Strong CS fundamentals: data structures, algorithms",
    "Experience with React is a plus.",
    "Location: Bengaluru, India",
])


@pytest.fixture(scope="module")
def jd():
    return JobText(JD)


@pytest.mark.parametrize(
    ("quote", "method", "source"),
    [
        # exact (after normalisation)
        ("Build REST APIs in Python (FastAPI) and Java/Spring Boot", "exact",
         "Build REST APIs in Python (FastAPI) and Java/Spring Boot"),
        ("build rest apis in python fastapi", "exact", "Build REST APIs in Python (FastAPI)"),  # case, punctuation
        ("Build   REST APIs\tin Python", "exact", "Build REST APIs in Python"),  # whitespace
        ("- Build REST APIs in Python", "exact", "Build REST APIs in Python"),  # bullet copied along
        ("We’re building the payments platform", "exact", "We're building the payments platform"),  # curly
        ("Own services end-to-end - from design to on-call", "exact",
         "Own services end-to-end — from design to on-call"),  # dash style, glyph bullet
        ("Strong CS fundamentals: data structures, algorithms", "exact",
         "Strong CS fundamentals: data structures, algorithms"),  # numbered list marker stripped
        # fuzzy: minor differences
        ("Build REST APIs in Pyhton (FastAPI) and Java/Spring Boot", "fuzzy",
         "Build REST APIs in Python (FastAPI) and Java/Spring Boot"),  # typo
        ("Build REST APIs in Python FastAPI and Java Spring", "fuzzy",
         "Build REST APIs in Python (FastAPI) and Java/Spring"),  # "Java/Spring" is one token
        ("We are building the payments platform used by 50M+ merchants", "fuzzy",
         "We're building the payments platform used by 50M+ merchants."),  # "We're" -> "We are"
    ],
)
def test_quotes_that_pass(jd, quote, method, source):
    check = jd.check(quote)
    assert check.ok, check
    assert check.method == method
    assert check.source == source
    assert check.similarity >= FUZZY_MIN


@pytest.mark.parametrize(
    ("quote", "method"),
    [
        ("You will write Go microservices on Kubernetes", "not_found"),  # invented
        ("Build REST APIs and own services end-to-end", "not_found"),  # paraphrase/merge
        ("Java/Spring Boot • Own services end-to-end", "not_found"),  # joins two lines
        ("Experience with React is required.", "not_found"),  # meaning changed
        ("Python", "too_short"),
        ("React is", "too_short"),
        ("", "too_short"),
    ],
)
def test_quotes_that_fail(jd, quote, method):
    check = jd.check(quote)
    assert not check.ok
    assert check.method == method
    assert check.source is None


def test_ground_reasons_keeps_verbatim_drops_and_counts():
    reasons = [
        Reason(claim="Uses FastAPI", quote="build rest apis in python fastapi"),
        Reason(claim="Invented", quote="You will write Go microservices on Kubernetes"),
        Reason(claim="Same line again", quote="Build REST APIs in Python (FastAPI)"),
        Reason(claim="React", quote="Experience with React is a plus."),
        Reason(claim="Too short", quote="React"),
        Reason(claim="Fundamentals", quote="Strong CS fundamentals: data structures, algorithms"),
        Reason(claim="Fourth good one", quote="Location: Bengaluru, India"),
    ]
    kept, stats = ground_reasons(JD, reasons)

    assert [r.claim for r in kept] == ["Uses FastAPI", "React", "Fundamentals"]  # max 3
    assert kept[0].quote == "Build REST APIs in Python (FastAPI)"  # replaced by the source text
    assert all(r.match == "exact" for r in kept)
    assert (stats.proposed, stats.kept, stats.dropped_not_found, stats.dropped_too_short,
            stats.dropped_duplicate, stats.dropped_boilerplate) == (7, 3, 1, 1, 1, 1)  # Location line
    assert stats.as_dict()["kept_rate"] == pytest.approx(3 / 7, abs=1e-3)
    assert any("Go microservices" in e for e in stats.examples_dropped)


def test_stats_accumulate():
    total = GroundingStats()
    _, a = ground_reasons(JD, [Reason(claim="c", quote="Experience with React is a plus.")])
    _, b = ground_reasons(JD, [Reason(claim="c", quote="nothing like this at all here")])
    total.add(a)
    total.add(b)
    assert (total.proposed, total.kept, total.dropped) == (2, 1, 1)


def test_normalize_text():
    assert normalize_text("  We’re   HIRING — C++ / C# devs! ") == "were hiring c++ c# devs"


@pytest.mark.parametrize(
    ("line", "boilerplate"),
    [
        ("Location: Bengaluru, India", True),
        ("The below role is for our Bengaluru office.", True),
        ("Hybrid in Bengaluru with flexible hours", True),
        ("This role is hybrid", True),
        ("Work mode: Hybrid", True),
        ("We offer a hybrid work model with 3 days in office", True),
        ("Health insurance for you and your family", True),
        ("We are an equal opportunity employer", True),
        ("Founded in 2015 and backed by Sequoia", True),
        ("Build retrieval pipelines, agents, evaluation harnesses, or hybrid patterns", False),
        ("Experience with hybrid cloud deployments on AWS and GCP", False),
        ("Own the office-hours rota for on-call", False),
        ("Build REST APIs in Python", False),
    ],
)
def test_boilerplate_lines(line, boilerplate):
    from app.matching.grounding import BOILERPLATE
    assert bool(BOILERPLATE.search(line)) is boilerplate


@pytest.mark.parametrize(
    ("line", "heading"),
    [
        ("What You'll Own:", True),
        ("What you'll own as Associate SDE at Hevo:", True),
        ("About the role", True),
        ("Nice-to-haves", True),
        ("- Requirements", True),
        ("You will own the billing service", False),
        ("Build REST APIs in Python", False),
        ("3+ years of Java experience", False),
        ("Python, Django, PostgreSQL", False),
        ("Strong fundamentals in data structures and algorithms", False),
    ],
)
def test_is_heading(line, heading):
    from app.matching.grounding import is_heading
    assert is_heading(line) is heading


def test_heading_quotes_are_dropped():
    desc = ("What You'll Own:\n- Build REST APIs in Python for payments\n"
            "What you'll own as Associate SDE at Hevo:\n- Write tests for the ingestion service")
    reasons = [
        Reason(claim="a", quote="What You'll Own:"),
        Reason(claim="b", quote="What you'll own as Associate SDE at Hevo:"),
        Reason(claim="c", quote="What you'll own as Associate SDE"),  # part of a heading line
        Reason(claim="d", quote="Build REST APIs in Python"),  # fragment of a longer line: kept
    ]
    kept, stats = ground_reasons(desc, reasons)
    assert [r.claim for r in kept] == ["d"]
    assert stats.dropped_heading == 3 and stats.dropped == 3
