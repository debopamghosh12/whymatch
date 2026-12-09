import pytest

from app.ingest.seniority import (
    classify,
    level_from_years,
    min_years_from_text,
    seniority_from_title,
)


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        # intern
        ("Software Engineering Intern (Summer 2027)", "intern"),
        ("Backend Engineer Internship - Bengaluru", "intern"),
        ("Graduate Trainee Engineer", "intern"),
        ("Senior Intern, Data", "intern"),  # an intern is an intern, whatever the prefix
        ("Engineering Co-op", "intern"),
        # entry
        ("Software Engineer I", "entry"),
        ("SDE-1, Payments", "entry"),
        ("SDE I", "entry"),
        ("Associate Software Engineer", "entry"),
        ("Junior Frontend Developer", "entry"),
        ("Jr. Data Analyst", "entry"),
        ("New Grad Software Engineer 2027", "entry"),
        ("Graduate Software Engineer", "entry"),
        ("Entry-Level QA Engineer", "entry"),
        ("Associate Product Manager", "entry"),  # associate beats weak "manager"
        # mid
        ("Software Engineer II", "mid"),
        ("Engineer II, Platform", "mid"),
        ("SDE-II", "mid"),
        ("Software Development Engineer 2, API", "mid"),
        ("Mid-Level Backend Developer", "mid"),
        ("Associate Manager Analytics", "mid"),  # not entry: one step below manager
        ("Associate Manager, SOX and Internal Controls", "mid"),
        ("Associate Manager- Presales", "mid"),
        # senior
        ("Senior Backend Engineer", "senior"),
        ("Sr. Software Engineer- Databricks AI", "senior"),
        ("Python SDE-III", "senior"),
        ("Software Engineer III", "senior"),
        ("Tech Lead, Payments", "senior"),
        ("Engineering Manager, Growth", "senior"),
        ("Senior Associate, Data Engineering", "senior"),
        # staff_plus
        ("Staff Software Engineer- Databricks AI", "staff_plus"),
        ("Principal Engineer", "staff_plus"),
        ("Senior Staff Engineer", "staff_plus"),
        ("Solutions Architect", "staff_plus"),
        ("Associate Director, Engineering", "staff_plus"),  # director beats associate
        ("Associate Director - SCM", "staff_plus"),
        ("Associate Principal Graphic Designer", "staff_plus"),
        ("Head of Platform", "staff_plus"),
        ("VP of Engineering", "staff_plus"),
        ("Software Engineer V", "staff_plus"),
        # unknown / false-positive guards
        ("Software Engineer", "unknown"),
        ("Backend Engineer, Internal Tools", "unknown"),  # "internal" is not "intern"
        ("International Payments Engineer", "unknown"),
        ("Staffing Coordinator", "unknown"),  # "staffing" is not "staff"
        ("Software Engineer in Test", "unknown"),  # "in" is not roman numeral I
        ("Software Engineer, Infrastructure", "unknown"),
        ("Leading-edge ML Engineer", "unknown"),  # "leading" is not "lead"
        ("", "unknown"),
        (None, "unknown"),
    ],
)
def test_seniority_from_title(title, expected):
    assert seniority_from_title(title) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("- 5+ years of experience building backend systems", 5),
        ("- 3-5 years of professional experience", 3),
        ("3 to 5 yrs experience in Python", 3),
        ("At least 4 years of industry experience.", 4),
        ("Minimum of 2 years experience with React", 2),
        ("- 5+ years of experience in software\n- 2+ years of experience with Kafka", 5),  # binding = max
        ("0-1 years of experience; freshers welcome", 0),
        ("Experience: 7+ yrs", 7),
        ("We have been building products for 15 years.", None),  # no "experience"
        ("Founded 25 years ago, our experience is unmatched", None),  # > 20 ignored
        ("Python 3 experience, Postgres 16", None),  # versions, not years
        ("", None),
        (None, None),
    ],
)
def test_min_years_from_text(text, expected):
    assert min_years_from_text(text) == expected


@pytest.mark.parametrize(("years", "level"), [(0, "entry"), (1, "entry"), (2, "mid"), (4, "mid"),
                                              (5, "senior"), (9, "senior"), (10, "staff_plus")])
def test_level_from_years(years, level):
    assert level_from_years(years) == level


def test_classify_title_wins_over_years():
    assert classify("Senior Backend Engineer", "- 2+ years of experience") == ("senior", 2)


@pytest.mark.parametrize(("title", "text", "expected"), [
    ("Associate Commercial Counsel", "- 4+ years of legal experience", ("mid", 4)),
    ("Compliance Investigations Associate", "- 5+ years of experience", ("senior", 5)),
    ("Associate General Counsel, Ads Product", "- 10+ years of experience", ("staff_plus", 10)),
    ("Research Intern", "- 3+ years of research experience", ("mid", 3)),
    ("Associate Software Engineer", "- 2+ years of experience", ("entry", 2)),  # 2 years: still entry
    ("Associate Software Engineer", "- 0-1 years of experience", ("entry", 0)),
    ("Software Engineering Intern", "Build things.", ("intern", None)),
    ("Senior Backend Engineer", "- 3+ years of experience", ("senior", 3)),  # only intern/entry are re-levelled
])
def test_classify_never_keeps_intern_or_entry_at_3_plus_years(title, text, expected):
    assert classify(title, text) == expected


def test_classify_falls_back_to_years_when_title_is_silent():
    assert classify("Software Engineer", "- 0-1 years of experience") == ("entry", 0)
    assert classify("Software Engineer", "- 6+ years of experience") == ("senior", 6)
    assert classify("Software Engineer", "Build things.") == ("unknown", None)
