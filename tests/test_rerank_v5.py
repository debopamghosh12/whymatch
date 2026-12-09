"""rerank_v5: education / eligibility requirements are an allowed concern, and the focused job
text keeps who-may-apply lines wherever they sit."""

from app.matching.engine import PROMPT_SPECS, Candidate, build_prompt, load_prompt
from app.matching.focus import focus_description
from app.profile import Profile
from app.retrieval.hybrid import SearchHit

FILLER = "\n".join(f"- Build and maintain data pipeline number {i} with Python and SQL" for i in range(60))
JD = f"""Master's Machine Learning Internship 2027
About the program
Interns must be graduating between December 2027 and June 2028 to be eligible.
Requirements:
{FILLER}
Benefits
- Free lunch
- Currently pursuing a Master's degree in Computer Science or a related field
"""

STUDENT = Profile(target_roles=["machine learning intern"], skills=["Python", "PyTorch"], countries=["US"],
                  seniority=["intern"], notes="Junior CS undergrad looking for a summer internship.")


def _cand(description: str) -> Candidate:
    hit = SearchHit(4833, "Master's Machine Learning Internship 2027 (USA)", "Pinterest", "San Francisco", None,
                    "US", False, "intern", None, "data_ml", None, None, None, 1.0, 1, 1)
    return Candidate(hit, description, "h")


def test_focus_keeps_eligibility_lines_only_when_asked():
    small = 300  # tokens: far less than the requirement bullets
    v5 = focus_description(JD, max_tokens=small, keep_eligibility=True)
    assert "graduating between December 2027 and June 2028" in v5  # intro line, ranked as a requirement
    assert "Currently pursuing a Master's degree" in v5  # kept even under a skipped "Benefits" section
    assert "Free lunch" not in v5
    v4 = focus_description(JD, max_tokens=small)
    assert "graduating between" not in v4 and "Currently pursuing" not in v4  # v4 unchanged


def test_v5_prompt_allows_eligibility_concerns_and_v4_does_not():
    spec = PROMPT_SPECS["rerank_v5"]
    assert spec.focused and spec.eligibility
    v5 = build_prompt(STUDENT, [_cand(JD)], load_prompt("rerank_v5"), prompt_version="rerank_v5")
    assert "education eligibility the profile doesn't meet" in v5
    assert "graduating between December 2027 and June 2028" in v5
    assert "Notes: Junior CS undergrad" in v5  # the study stage the LLM compares against
    v4 = build_prompt(STUDENT, [_cand(JD)], load_prompt("rerank_v4"), prompt_version="rerank_v4")
    assert "education eligibility" not in v4


def test_v5_has_a_retry_prompt():
    main, retry = load_prompt("rerank_v5")
    assert main.template and retry.template
