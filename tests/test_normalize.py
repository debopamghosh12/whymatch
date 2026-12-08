from datetime import UTC, datetime

import pytest

from app.ingest.normalize import (
    content_hash,
    detect_remote,
    html_to_text,
    is_engineering_role,
    parse_datetime,
)


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Senior Software Engineer, Backend", True),
        ("SDE II", True),
        ("Site Reliability Engineer (SRE)", True),
        ("Engineering Manager, Payments", True),
        ("Frontend Developer", True),
        ("ML Engineer", True),
        ("Data Scientist", True),
        ("Solutions Engineer", False),
        ("Sales Engineer, Enterprise", False),
        ("Customer Support Engineer", False),
        ("Technical Recruiter, Engineering", False),
        ("Account Executive", False),
        ("Product Designer", False),
        ("", False),
    ],
)
def test_is_engineering_role(title, expected):
    assert is_engineering_role(title) is expected

# --- html_to_text -------------------------------------------------------------


def test_greenhouse_escaped_html_is_unescaped_then_parsed():
    raw = "&lt;p&gt;Hello &amp;amp; welcome&lt;/p&gt;&lt;ul&gt;&lt;li&gt;Python&lt;/li&gt;&lt;/ul&gt;"
    assert html_to_text(raw, escaped=True) == "Hello & welcome\n\n- Python"


def test_unescaped_html_not_double_decoded():
    assert html_to_text("<p>a &amp;lt; b</p>") == "a &lt; b"


def test_paragraphs_lists_and_breaks():
    raw = (
        "<h2>Role</h2><p>Line one<br>Line two</p>"
        "<ul><li>First</li><li>Second <b>bold</b></li></ul>"
        "<ol><li>Step</li><li>Step two</li></ol><p>End</p>"
    )
    assert html_to_text(raw) == (
        "Role\n\nLine one\nLine two\n\n- First\n- Second bold\n\n1. Step\n2. Step two\n\nEnd"
    )


def test_list_items_wrapping_paragraphs_keep_bullets():
    raw = "<ul><li><p>Own projects</p></li><li><p>Pair</p><p>with design</p></li></ul>"
    assert html_to_text(raw) == "- Own projects\n- Pair\nwith design"


def test_inline_whitespace_collapsed_and_nbsp():
    assert html_to_text("<p>  lots \n of\t\tspace&nbsp;here </p>") == "lots of space here"


def test_scripts_and_styles_dropped():
    raw = "<style>p{}</style><p>Keep</p><script>alert(1)</script>"
    assert html_to_text(raw) == "Keep"


def test_glyph_bullets_normalised_and_empty_items_dropped():
    raw = "<div>• Health insurance</div><div>●Learning budget</div><ul><li> </li><li>• Real</li></ul>"
    assert html_to_text(raw) == "- Health insurance\n- Learning budget\n\n- Real"


def test_no_runaway_blank_lines():
    assert html_to_text("<p></p><p></p><div><p>x</p></div><p></p>") == "x"


@pytest.mark.parametrize("raw", [None, "", "<p> </p>"])
def test_empty(raw):
    assert html_to_text(raw) == ""


def test_every_line_is_quotable_from_source():
    text = html_to_text("<p>Build <em>Python</em> APIs.</p><ul><li>Own Postgres</li></ul>")
    for line in text.splitlines():
        assert line == line.strip()


# --- detect_remote ------------------------------------------------------------


@pytest.mark.parametrize(
    ("location", "title", "description", "hint", "expected"),
    [
        ("Remote - India", "SRE", "", None, True),
        ("Bengaluru, India (Remote)", "SRE", "", None, True),
        ("Bengaluru", "Backend Engineer (Remote)", "", None, True),
        ("Bengaluru", "SRE", "This role is fully remote within India.", None, True),
        ("Austin", "SRE", "Intro\n- This is a remote role but you must reside in Texas.", None, True),
        ("Austin", "SRE", "- 100% remote opportunity (we have 4 offices)", None, True),
        ("Austin", "SRE", "Open to candidates working remote within India.", None, True),
        ("Bengaluru", "SRE", "Hybrid, 3 days in office.", None, False),
        # Company boilerplate seen on real boards must not count:
        ("Dublin", "SRE", "We have a hybrid working policy ... work from home on other days.", None, False),
        ("Atlanta", "SRE", "We embrace a flexible working model; some teams are fully remote.", None, False),
        ("Bengaluru", "SRE", "We are a remote-first company.", None, False),
        ("NYC", "SRE", "Collaborate effectively in a fully-remote environment.", None, False),
        ("NYC", "SRE", "This role is hybrid; the team is remote-friendly.", None, False),
        ("Bengaluru", "SRE", "This is not a remote role.", None, False),
        ("Bengaluru", "SRE", "We use remote caching in CI.", None, False),
        ("Pune", "SRE", "", True, True),
        ("Pune", "SRE", "fully remote", False, False),  # ATS says onsite: ignore loose JD text
        ("Remote", "SRE", "", False, True),  # explicit location still wins
        (None, None, None, None, False),
    ],
)
def test_detect_remote(location, title, description, hint, expected):
    assert detect_remote(location, title, description, hint=hint) is expected


# --- content_hash -------------------------------------------------------------


def test_hash_stable_across_whitespace_case_and_line_endings():
    a = content_hash("Acme", "Backend Engineer", "Line one\nLine two")
    b = content_hash("  ACME ", "backend   engineer", "Line one\r\nLine two  ")
    assert a == b
    assert len(a) == 64


def test_hash_changes_with_content():
    base = content_hash("Acme", "Backend Engineer", "Python")
    assert base != content_hash("Acme", "Frontend Engineer", "Python")
    assert base != content_hash("Other", "Backend Engineer", "Python")
    assert base != content_hash("Acme", "Backend Engineer", "Go")


# --- parse_datetime -----------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2026-11-02T10:00:00-05:00", datetime(2026, 11, 2, 15, 0, tzinfo=UTC)),
        ("2026-11-15T06:00:00.000+00:00", datetime(2026, 11, 15, 6, 0, tzinfo=UTC)),
        ("2026-12-01T12:00:00Z", datetime(2026, 12, 1, 12, 0, tzinfo=UTC)),
        ("2026-12-01T12:00:00", datetime(2026, 12, 1, 12, 0, tzinfo=UTC)),
        (1764576000000, datetime(2025, 12, 1, 8, 0, tzinfo=UTC)),
        (None, None),
        ("", None),
    ],
)
def test_parse_datetime(value, expected):
    assert parse_datetime(value) == expected
