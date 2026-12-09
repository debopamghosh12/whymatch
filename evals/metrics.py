"""Ranking and agreement metrics (pure functions; tests/test_eval_metrics.py checks them by hand).

Grades: 0 not relevant, 1 okay, 2 great fit. Unlabelled jobs count as 0 (reports show how
many of the top k were labelled, so a low number is visible rather than hidden).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable, Sequence
from itertools import combinations


def recall_at_k(ranked: Sequence[int], relevant: set[int], k: int) -> float | None:
    """Share of `relevant` found in the first k. None when there is nothing relevant."""
    if not relevant:
        return None
    return len(set(ranked[:k]) & relevant) / len(relevant)


def precision_at_k(ranked: Sequence[int], grades: dict[int, int], k: int, min_grade: int = 1) -> float | None:
    """Share of the first k with grade >= min_grade, over k (a short list is penalised).
    None for an empty ranking."""
    if not ranked:
        return None
    return sum(grades.get(j, 0) >= min_grade for j in ranked[:k]) / k


def dcg(gains: Sequence[float]) -> float:
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranked: Sequence[int], grades: dict[int, int], k: int) -> float | None:
    """Exponential-gain NDCG; the ideal ordering uses every labelled job for the profile.
    None when no job has a grade above 0."""
    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    if ideal == 0:
        return None
    return dcg([grades.get(j, 0) for j in ranked[:k]]) / ideal


def judged_at_k(ranked: Sequence[int], grades: dict[int, int], k: int) -> float | None:
    """Share of the first k that have a label (coverage of the label pool)."""
    top = ranked[:k]
    return sum(j in grades for j in top) / len(top) if top else None


def overlap(a: Sequence[Hashable], b: Sequence[Hashable], k: int = 3) -> float:
    """|top-k(a) & top-k(b)| / k."""
    return len(set(a[:k]) & set(b[:k])) / k


def mean_pairwise_overlap(runs: Sequence[Sequence[Hashable]], k: int = 3) -> float | None:
    pairs = list(combinations(runs, 2))
    return sum(overlap(a, b, k) for a, b in pairs) / len(pairs) if pairs else None


def percent_agreement(a: Sequence[Hashable], b: Sequence[Hashable]) -> float | None:
    if len(a) != len(b):
        raise ValueError("label lists differ in length")
    return sum(x == y for x, y in zip(a, b)) / len(a) if a else None


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float | None:
    """Agreement beyond chance between two raters over the same items. None when undefined."""
    if len(a) != len(b):
        raise ValueError("label lists differ in length")
    n = len(a)
    if n == 0:
        return None
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)
    if expected == 1:
        return None  # both raters used a single, identical category
    return (observed - expected) / (1 - expected)


KAPPA_MAX_PREVALENCE = 0.9  # above this share for one class, kappa swings wildly on a single item


def distribution(labels: Sequence[Hashable]) -> dict[Hashable, float]:
    """Share of each label, most common first."""
    n = len(labels)
    return {c: k / n for c, k in Counter(labels).most_common()} if n else {}


def majority_share(labels: Sequence[Hashable]) -> float | None:
    """Share of the most common label (pool both raters' labels to judge whether kappa means anything)."""
    return max(Counter(labels).values()) / len(labels) if labels else None


def mean(values: Sequence[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None
