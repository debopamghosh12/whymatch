import pytest

from app.ingest.job_function import FUNCTIONS, job_function


@pytest.mark.parametrize(
    ("title", "department", "expected"),
    [
        # the tricky ones
        ("Sales Engineer", None, "sales"),
        ("Engineering Manager", None, "engineering"),
        ("Engineering Manager, Growth", None, "engineering"),
        ("Recruiter - Engineering", None, "recruiting"),
        ("Technical Recruiter, Engineering Hiring", "People", "recruiting"),
        ("Data Analyst", None, "data_ml"),
        ("Solutions Architect", None, "sales"),  # presales by default
        ("Solutions Architect", "Field Engineering", "sales"),
        ("Solutions Architect", "Engineering", "engineering"),  # department says it's engineering
        ("Senior Solutions Engineer", "Sales", "sales"),
        # head segment names the role, the rest is the team
        ("Software Engineer, Sales Platform", None, "engineering"),
        ("Software Engineer - Customer Support Tools", None, "engineering"),
        ("Senior Associate, Data Engineering", None, "data_ml"),  # head says nothing: whole title
        ("Learning & Development Partner – Data Engineering", None, "ops"),
        ("Intern - Talent Acquisition", None, "recruiting"),
        ("Trainee - Recruitment Coordinator", None, "recruiting"),
        ("Content - Intern", None, "marketing"),
        ("Product Management Intern", None, "product"),
        # ordering between overlapping keywords
        ("Machine Learning Engineer", None, "data_ml"),
        ("ML Engineer II", None, "data_ml"),
        ("AI/ML Engineer", None, "data_ml"),
        ("AI Native Builder - Frontend", None, "engineering"),
        ("Data Engineer", None, "data_ml"),
        ("Senior Data Scientist", None, "data_ml"),
        ("Product Designer", None, "design"),
        ("Product Marketing Manager", None, "marketing"),
        ("Associate Product Manager", None, "product"),
        ("Product Engineer", None, "engineering"),
        ("Developer Relations Engineer", None, "marketing"),
        ("Customer Support Engineer", None, "support"),
        ("Technical Customer Success Manager - EMEA", None, "support"),
        ("Site Reliability Engineer", None, "engineering"),
        ("DevOps Engineer", None, "engineering"),
        ("SDE-1, Payments", None, "engineering"),
        ("QA Engineer - Core Database (remote)", None, "engineering"),
        ("Account Executive, Mid-Market", None, "sales"),
        ("Business Development Representative", None, "sales"),
        ("Executive Assistant to the CEO", None, "ops"),
        ("Senior Accountant", None, "ops"),
        ("Legal Counsel", None, "ops"),
        ("UX Researcher", None, "design"),
        ("Technical Program Manager", None, "product"),
        # department fallback when the title says nothing about function
        ("Associate", "Engineering", "engineering"),
        ("Intern", "Data", "data_ml"),
        ("Senior Manager", "Finance", "ops"),
        ("Specialist", "Talent", "recruiting"),
        ("Admission Counselor", None, "other"),
        ("", None, "other"),
        (None, None, "other"),
    ],
)
def test_job_function(title, department, expected):
    assert job_function(title, department) == expected


def test_functions_match_migration_check():
    from app.migrate import DEFAULT_DIR
    sql = (DEFAULT_DIR / "007_function_and_regions.sql").read_text(encoding="utf-8")
    for f in FUNCTIONS:
        assert f"'{f}'" in sql
