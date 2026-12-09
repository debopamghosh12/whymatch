"""Eval harness: metric functions against hand-computed examples, the label store, the pool
union, the LLM cache (record / replay / offline) and a full variant run on fakes."""

import math

import pytest

from app.llm import FakeLLM
from app.llm.base import LLMOutputError, LLMQuotaExhausted
from app.matching.engine import Candidate
from app.profile import Profile
from app.retrieval.hybrid import SearchHit
from evals import common
from evals import metrics as M
from evals.build_pool import union_pool
from evals.judge import JudgeBatch, judge_reasons
from evals.llm_cache import CachingLLM, OfflineCacheMiss, ResponseStore, candidate_to_json
from evals.run import (
    Variant, VariantRun, agreement, baseline_rows, markdown, offline_summary, ranking_comparison, run_variant,
    sample_reasons, stability, summarize_baseline, summarize_variant,
)
from pydantic import BaseModel
from tests.test_matching import _jd, responder


# --- metrics, by hand -------------------------------------------------------------------------------

def test_recall_at_k():
    assert M.recall_at_k([1, 2, 3, 4], {2, 4, 9}, 2) == pytest.approx(1 / 3)
    assert M.recall_at_k([1, 2, 3, 4], {2, 4, 9}, 4) == pytest.approx(2 / 3)
    assert M.recall_at_k([1, 2], set(), 2) is None


def test_precision_at_k_counts_missing_positions_as_misses():
    grades = {1: 2, 2: 0, 3: 1}
    assert M.precision_at_k([1, 2, 3], grades, 3) == pytest.approx(2 / 3)
    assert M.precision_at_k([1, 2, 3], grades, 3, min_grade=2) == pytest.approx(1 / 3)
    assert M.precision_at_k([1], grades, 3) == pytest.approx(1 / 3)  # a short list is penalised
    assert M.precision_at_k([7, 8], grades, 2) == 0  # unlabelled = 0
    assert M.precision_at_k([], grades, 3) is None


def test_ndcg_at_k_by_hand():
    grades = {10: 2, 11: 1, 12: 0}
    # ranked c, a, b: DCG = 0 + (2^2-1)/log2(3) + (2^1-1)/log2(4) = 3/1.58496 + 0.5
    dcg = 3 / math.log2(3) + 1 / 2
    ideal = 3 / 1 + 1 / math.log2(3)  # a, b, c
    assert M.ndcg_at_k([12, 10, 11], grades, 3) == pytest.approx(dcg / ideal)  # ~0.659
    assert M.ndcg_at_k([10, 11, 12], grades, 3) == pytest.approx(1.0)
    # k=1 only looks at the first: c (0) -> 0; a (2) -> 1
    assert M.ndcg_at_k([12, 10], grades, 1) == 0
    assert M.ndcg_at_k([10, 12], grades, 1) == pytest.approx(1.0)
    # an unlabelled job in the ranking counts as 0; the ideal uses every labelled job
    assert M.ndcg_at_k([99, 10], grades, 2) == pytest.approx((3 / math.log2(3)) / (3 + 1 / math.log2(3)))
    assert M.ndcg_at_k([1, 2], {1: 0, 2: 0}, 2) is None  # nothing relevant: undefined


def test_judged_overlap_and_stability():
    assert M.judged_at_k([1, 2, 3, 4], {1: 0, 3: 2}, 4) == 0.5
    assert M.overlap([1, 2, 3], [3, 2, 9]) == pytest.approx(2 / 3)
    # pairs: (1,2) 2/3, (1,3) 1/3, (2,3) 1/3 -> 4/9
    assert M.mean_pairwise_overlap([[1, 2, 3], [1, 2, 4], [1, 5, 6]]) == pytest.approx(4 / 9)
    assert M.mean_pairwise_overlap([[1, 2, 3]]) is None


def test_agreement_and_kappa_by_hand():
    a = ["yes", "yes", "no", "no"]
    b = ["yes", "no", "no", "no"]
    assert M.percent_agreement(a, b) == 0.75
    # observed 0.75; expected = (2*1 + 2*3) / 16 = 0.5; kappa = 0.25 / 0.5
    assert M.cohen_kappa(a, b) == pytest.approx(0.5)
    assert M.cohen_kappa(["yes", "no"], ["no", "yes"]) == pytest.approx(-1.0)
    assert M.cohen_kappa(["yes", "yes"], ["yes", "yes"]) is None  # one category only: undefined
    with pytest.raises(ValueError):
        M.cohen_kappa(["yes"], [])


def test_distribution_and_majority_share():
    assert M.distribution(["a", "b", "a", "a"]) == {"a": 0.75, "b": 0.25}
    assert M.majority_share(["a", "b", "a", "a"]) == 0.75
    assert M.distribution([]) == {} and M.majority_share([]) is None


def test_mean_ignores_none():
    assert M.mean([1.0, None, 0.0]) == 0.5 and M.mean([None]) is None


# --- pool, labels ------------------------------------------------------------------------------------

def test_union_pool_dedupes_by_group_and_keeps_each_methods_rank():
    rankings = {"vector": [(1, 1), (2, 2), (3, 3)], "text": [(4, 2), (5, 5)], "hybrid": [(1, 1), (6, 6)]}
    pool = union_pool(rankings, k=2)
    assert [e["job_id"] for e in pool] == [1, 2, 5, 6]  # job 4 is in job 2's group; job 3 beyond k
    assert pool[0]["sources"] == {"vector": 1, "hybrid": 1} and pool[1]["sources"] == {"vector": 2, "text": 1}


def test_label_store_resume_skip_and_undo(tmp_path):
    path = tmp_path / "labels.jsonl"
    items = [{"profile_id": "d01", "job_id": j, "order": i} for i, j in enumerate([5, 6, 7])]
    common.add_label("d01", 5, 2, path)
    common.add_label("d01", 6, None, path)  # skip
    labels = common.current_labels(path)
    assert common.next_item(items, labels)["job_id"] == 7  # unseen first
    common.add_label("d01", 7, 0, path)
    assert common.next_item(items, common.current_labels(path))["job_id"] == 6  # then the skipped one
    common.add_label("d01", 6, 1, path)
    assert common.next_item(items, common.current_labels(path)) is None
    assert common.labelled_count(items, common.current_labels(path)) == 3
    assert common.undo_last(path)["job_id"] == 6
    assert common.current_labels(path)[("d01", 6)] is None  # back to "skipped"
    assert common.graded(common.current_labels(path), "d01") == {5: 2, 7: 0}
    with pytest.raises(ValueError):
        common.add_label("d01", 5, 3, path)


def test_labelling_queue_puts_dev_first_in_shuffled_order():
    prof = Profile(target_roles=["dev"])
    profiles = [common.EvalProfile("t01", "test", prof), common.EvalProfile("d01", "dev", prof)]
    pool = [{"profile_id": "t01", "job_id": 1, "order": 0}, {"profile_id": "d01", "job_id": 2, "order": 1},
            {"profile_id": "d01", "job_id": 3, "order": 0}]
    assert [it["job_id"] for it in common.labelling_queue(pool, profiles)] == [3, 2, 1]
    assert [it["job_id"] for it in common.labelling_queue(pool, profiles, "test")] == [1]


def test_profiles_file_has_a_dev_and_test_split():
    profiles = common.load_profiles()
    assert len(profiles) == 20 and len({p.id for p in profiles}) == 20
    assert sum(p.split == "dev" for p in profiles) == 12 and sum(p.split == "test" for p in profiles) == 8
    assert any(p.profile.remote_only for p in profiles) and any(p.profile.dealbreakers for p in profiles)


# --- LLM cache ------------------------------------------------------------------------------------------

class Out(BaseModel):
    n: int


def test_cache_records_then_replays_without_the_provider(tmp_path):
    store = ResponseStore(tmp_path / "llm.jsonl")
    inner = FakeLLM(model="m", responder=lambda p: {"n": len(p)})
    first = CachingLLM("p:m@t0", "m", store, inner=inner)
    assert first.generate_json("abc", Out) == Out(n=3) and first.misses == 1
    replay = CachingLLM("p:m@t0", "m", ResponseStore(tmp_path / "llm.jsonl"), offline=True)
    assert replay.generate_json("abc", Out) == Out(n=3) and replay.hits == 1
    assert replay.calls[0].prompt_tokens == first.calls[0].prompt_tokens  # original tokens reported
    with pytest.raises(OfflineCacheMiss):
        replay.generate_json("abcd", Out)
    other_sample = CachingLLM("p:m@t0", "m", store, inner=inner, sample=1)
    other_sample.generate_json("abc", Out)
    assert other_sample.misses == 1 and len(inner.prompts) == 2  # stability runs are separate calls


def test_cache_keeps_output_failures_but_not_quota_errors(tmp_path):
    store = ResponseStore(tmp_path / "llm.jsonl")
    bad = CachingLLM("t", "m", store, inner=FakeLLM(responder=lambda p: "not json"))
    with pytest.raises(LLMOutputError):
        bad.generate_json("q", Out)
    with pytest.raises(LLMOutputError):  # replayed failure: the same job is lost again
        CachingLLM("t", "m", store, offline=True).generate_json("q", Out)

    def quota(p):
        raise LLMQuotaExhausted(429, None, "per day")
    with pytest.raises(LLMQuotaExhausted):
        CachingLLM("t", "m", store, inner=FakeLLM(responder=quota)).generate_json("other", Out)
    with pytest.raises(OfflineCacheMiss):
        CachingLLM("t", "m", store, offline=True).generate_json("other", Out)


# --- a full variant run on fakes -------------------------------------------------------------------------

PROFILE = Profile(target_roles=["backend engineer"], skills=["Python", "FastAPI", "PostgreSQL"], countries=["IN"])


def _cand(i, company):
    hit = SearchHit(i, f"Backend Engineer {i}", company, "Bengaluru", None, "IN", False, "entry", None,
                    "engineering", None, None, None, 1 / i, i, i)
    return Candidate(hit, _jd(f"topic{i}"), f"h{i}")


def _snapshot():
    cands = [_cand(i, f"Co{i}") for i in range(1, 7)]
    return {"profiles": {"d01": {"retrieval": {"vector": [1, 2, 3, 4], "text": [5, 4], "hybrid": [1, 2, 3, 4, 5, 6]},
                                 "candidates": [candidate_to_json(c) for c in cands]}},
            "created": "2026-12-09", "active_jobs": 6}


def _judge(prompt):
    n = prompt.count("<reason id=")
    return {"verdicts": [{"id": i, "supports": "yes" if i % 2 == 0 else "partial", "relevant": "yes"}
                         for i in range(n)]}


def test_run_variant_end_to_end_and_offline_replay(tmp_path):
    profiles = [common.EvalProfile("d01", "dev", PROFILE)]
    labels = {("d01", 6): 2, ("d01", 5): 2, ("d01", 1): 0, ("d01", 2): 1}
    snap = _snapshot()
    store = ResponseStore(tmp_path / "llm.jsonl")
    rerank_llm = FakeLLM(model="m", responder=responder({6: 9, 5: 8, 1: 2}))
    judge_llm = FakeLLM(model="j", responder=_judge)

    def llm_for(provider, model, sample, offline=False):
        return CachingLLM(f"{provider}:{model}", model, store, inner=None if offline else rerank_llm,
                          offline=offline, sample=sample)

    variant = Variant.parse("rerank_v4@groq:m")
    judge = lambda: CachingLLM("j", "j", store, inner=judge_llm)  # noqa: E731
    run = run_variant(variant, profiles, snap, labels, llm_for, rerank_n=6, judge_for=judge)
    row = run.per_profile["d01"]
    assert row["top3"][:2] == [6, 5] and row["metrics"]["ndcg@3"] > 0.9
    assert row["metrics"]["p@3_great"] == pytest.approx(2 / 3)
    assert row["reasons"] and all(r["judge"]["relevant"] == "yes" for r in row["reasons"])

    replay = run_variant(variant, profiles, snap, labels,
                         lambda p, m, s: llm_for(p, m, s, offline=True), rerank_n=6,
                         judge_for=lambda: CachingLLM("j", "j", store, offline=True))
    assert replay.per_profile["d01"]["top3"] == row["top3"]
    assert replay.per_profile["d01"]["prompt_tokens"] == row["prompt_tokens"]  # replay reports original cost

    base = baseline_rows(profiles, snap, labels)
    assert base["d01"]["ranking"]["p@3_great"] == 0  # hybrid alone puts 1, 2, 3 first
    assert base["d01"]["retrieval"]["text"]["recall@12"] == pytest.approx(1 / 2)  # 5 of {5, 6}
    assert base["d01"]["retrieval"]["hybrid"]["recall@12"] == 1.0

    summary = summarize_variant(run, "dev")
    assert summary["profiles"] == 1 and summary["judge"]["supports_yes"] > 0
    st = stability([run, replay], "dev")
    assert st["mean_top3_overlap"] == 1.0
    mine = {r["reason_id"]: {"supports": "yes", "relevant": "yes"} for r in row["reasons"]}
    ag = agreement(row["reasons"], mine)
    assert ag["n"] == len(row["reasons"]) and ag["relevant"]["agreement"] == 1.0
    sample = sample_reasons(row["reasons"], snap, n=2)
    assert len(sample) == 2 and all(s["quote"][:10] in s["context"] for s in sample)
    report = markdown({"meta": {"date": "2026-12-09", "git": "abc", "rerank_n": 6, "judge": "j", "offline": True,
                                "snapshot": "x", "incomplete": ["v: 2 batches missing for profiles d02"]},
                       "splits": {"dev": {"baseline": summarize_baseline(base, "dev"),
                                          "ranking": ranking_comparison(base, [run], "dev"), "variants": [summary],
                                          "stability": st, "agreement": ag}}})
    assert "| + rerank_v4@groq:m | 1 |" in report and "| hybrid alone | 1 |" in report
    assert "| d01 | 2 |" in report  # per-profile table
    assert "Judge vs your labels" in report and "not meaningful" in report  # 100% "yes": kappa undefined
    assert "Incomplete runs: v: 2 batches missing for profiles d02" in report


def test_offline_miss_marks_the_profile_missing(tmp_path):
    profiles = [common.EvalProfile("d01", "dev", PROFILE)]
    store = ResponseStore(tmp_path / "llm.jsonl")
    run = run_variant(Variant.parse("rerank_v4@groq:m"), profiles, _snapshot(), {},
                      lambda p, m, s: CachingLLM("t", m, store, offline=True), rerank_n=6)
    assert run.missing == ["d01"] and run.per_profile == {}
    assert run.missing_batches == {"d01": 2}  # 6 candidates in batches of 5, none cached
    assert offline_summary(run) == "rerank_v4@groq:m: 2 batches missing for profiles d01"


def test_offline_miss_stops_without_per_job_fallback_or_log_spam(tmp_path, caplog):
    profiles = [common.EvalProfile("d01", "dev", PROFILE)]
    llm = CachingLLM("t", "m", ResponseStore(tmp_path / "llm.jsonl"), offline=True)
    run_variant(Variant.parse("rerank_v4@groq:m"), profiles, _snapshot(), {}, lambda p, m, s: llm, rerank_n=6)
    assert llm.offline_misses == 1  # the first miss stops the profile; no 1-by-1 re-asks
    assert not [r for r in caplog.records if "re-rank batch" in r.getMessage() or "re-asking" in r.getMessage()]


def test_ranking_comparison_uses_profiles_every_variant_completed():
    base = {p: {"split": "dev", "great": 1,
                "ranking": {"ndcg@3": x, "ndcg@10": x, "p@3": x, "p@3_great": x, "judged@3": 1, "judged@10": 1}}
            for p, x in (("d01", 0.2), ("d02", 0.4), ("d03", 1.0))}

    def run(name, done):
        r = VariantRun(Variant.parse(f"{name}@groq:m"))
        r.per_profile = {p: {"split": "dev", "metrics": {k: v for k in ("ndcg@3", "ndcg@10", "p@3", "p@3_great",
                                                                        "judged@3", "judged@10")}}
                         for p, v in done.items()}
        return r
    a = run("rerank_v4", {"d01": 0.8, "d02": 0.6})
    b = run("rerank_v3", {"d01": 0.5, "d02": 0.5, "d03": 1.0})
    empty = run("rerank_v5", {})
    rc = ranking_comparison(base, [a, b, empty], "dev")
    assert rc["profiles"] == ["d01", "d02"] and rc["excluded"] == ["d03"]
    assert rc["not_run"] == ["rerank_v5@groq:m"]  # no results at all: kept out of the intersection
    rows = {r["name"]: r for r in rc["rows"]}
    assert rows["hybrid alone"]["n"] == 2 and rows["hybrid alone"]["ndcg@3"] == pytest.approx(0.3)  # not 0.533
    assert rows["+ rerank_v4@groq:m"]["ndcg@3"] == pytest.approx(0.7)
    assert rows["+ rerank_v3@groq:m"]["ndcg@3"] == pytest.approx(0.5)
    assert rc["per_profile"]["d03"]["in_comparison"] is False
    assert rc["per_profile"]["d03"]["+ rerank_v4@groq:m"] is None


def test_agreement_reports_prevalence_and_flags_kappa():
    reasons = [{"reason_id": str(i), "judge": {"supports": s, "relevant": "yes"}}
               for i, s in enumerate(["yes", "yes", "no", "no"] * 5)]
    mine = {str(i): {"supports": s, "relevant": "yes" if i else "no"}
            for i, s in enumerate(["yes", "no", "no", "no"] * 5)}
    ag = agreement(reasons, mine)
    assert ag["supports"]["kappa_meaningful"] and ag["supports"]["prevalence_mine"] == {"no": 0.75, "yes": 0.25}
    rel = ag["relevant"]
    assert rel["prevalence_judge"] == {"yes": 1.0} and rel["prevalence_mine"] == {"yes": 0.95, "no": 0.05}
    assert rel["majority_share"] == pytest.approx(39 / 40) and not rel["kappa_meaningful"]


def test_judge_maps_verdicts_back_to_reasons():
    reasons = [{"title": "Dev", "company": "Acme", "claim": "You know Python", "quote": "Python and FastAPI",
                "profile_match": "skill: Python"}] * 3
    verdicts = judge_reasons(FakeLLM(responder=lambda p: {"verdicts": [{"id": 0, "supports": "yes", "relevant": "no"},
                                                                       {"id": 2, "supports": "no", "relevant": "yes"}]}),
                             PROFILE, reasons)
    assert [v.supports if v else None for v in verdicts] == ["yes", None, "no"]
    assert JudgeBatch.model_json_schema()["properties"]["verdicts"]


# --- the labelling app ------------------------------------------------------------------------------------

APP = common.EVALS / "label_app.py"

def test_label_app_labels_undoes_and_resumes(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    pool = [{"profile_id": "d01", "job_id": j, "order": i, "sources": {"vector": 1}, "title": f"Job {j}",
             "company": "Acme", "location": "Pune", "level": "entry", "description": "Build APIs", "url": None}
            for i, j in enumerate([11, 12])]
    common.write_jsonl(tmp_path / "pool.jsonl", pool)
    monkeypatch.setattr(common, "POOL", tmp_path / "pool.jsonl")
    monkeypatch.setattr(common, "LABELS", tmp_path / "labels.jsonl")
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert app.subheader[0].value == "Job 11" and "0 / 2 labelled" in app.get("progress")[0].proto.text
    assert not any("fit" in m.value.lower() and "score" in m.value.lower() for m in app.markdown)  # no scores
    assert any("If unsure between two grades, pick the lower one" in m.value for m in app.sidebar.markdown)
    app.button(key="g2").click().run()
    assert common.current_labels(tmp_path / "labels.jsonl") == {("d01", 11): 2}
    assert app.subheader[0].value == "Job 12"
    app.button(key="undo").click().run()
    assert common.current_labels(tmp_path / "labels.jsonl") == {}
    assert app.subheader[0].value == "Job 11"
    app.button(key="skip").click().run()
    app.button(key="g0").click().run()  # job 12
    fresh = AppTest.from_file(str(APP), default_timeout=30).run()  # resume: the skipped one
    assert fresh.subheader[0].value == "Job 11"
