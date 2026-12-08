from app.embeddings.job_text import (
    JOB_TEXT_VERSION,
    MAX_DESCRIPTION_CHARS,
    embedding_tag,
    job_text,
    trim_text,
)


def test_header_order_then_description():
    text = job_text(title="Backend Engineer", company="Acme", location="Bengaluru, India",
                    description="Build APIs.\n- Python")
    assert text == "Backend Engineer\nAcme\nBengaluru, India\n\nBuild APIs.\n- Python"


def test_missing_fields_are_skipped():
    assert job_text(title="SRE", company=None, location="  ", description=None) == "SRE"
    assert job_text(title="SRE", company="Acme", location=None, description="x") == "SRE\nAcme\n\nx"


def test_description_trimmed_to_about_2000_chars_on_a_line_boundary():
    lines = [f"- requirement number {i} for this role" for i in range(200)]
    desc = "\n".join(lines)
    text = job_text(title="T", company="C", location="L", description=desc)
    body = text.split("\n\n", 1)[1]
    assert len(body) <= MAX_DESCRIPTION_CHARS
    assert len(body) > MAX_DESCRIPTION_CHARS * 0.9
    assert body.splitlines()[-1] in lines  # ends on a whole line


def test_trim_falls_back_to_space_then_hard_cut():
    assert trim_text("word " * 10, 12) == "word word"
    assert trim_text("x" * 50, 10) == "x" * 10
    assert trim_text("  short  ", 100) == "short"


def test_variants_for_evals():
    full = job_text(title="T", company="C", location="L", description="a b c d")
    header_only = job_text(title="T", company="C", location="L", description="a b c d", max_description_chars=0)
    assert header_only == "T\nC\nL" and full != header_only


def test_embedding_tag_includes_text_version():
    assert embedding_tag("BAAI/bge-small-en-v1.5") == f"BAAI/bge-small-en-v1.5+{JOB_TEXT_VERSION}"
