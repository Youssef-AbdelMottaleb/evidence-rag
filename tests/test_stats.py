import math

from eval.retrieval_eval import per_question_scores
from eval.stats import bootstrap_ci, cohen_kappa, mcnemar_exact, paired_bootstrap_diff, risk_coverage


def test_bootstrap_ci_contains_mean():
    m, lo, hi = bootstrap_ci([0, 1] * 50, n_samples=2000)
    assert m == 0.5 and lo < 0.5 < hi and hi - lo < 0.25


def test_paired_diff_detects_shift():
    d, lo, hi, p = paired_bootstrap_diff([0] * 60, [1] * 30 + [0] * 30, n_samples=2000)
    assert d == 0.5 and lo > 0 and p < 0.01


def test_mcnemar_counts_discordant_pairs():
    r = mcnemar_exact([True, True, False, False], [False, True, False, True])
    assert r["only_first"] == 1 and r["only_second"] == 1 and r["p_value"] == 1.0


def test_kappa_perfect_and_chance():
    assert cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert abs(cohen_kappa(list("abab"), list("aabb"))) < 1e-9


def test_risk_coverage_handles_ties_and_aurc():
    rc = risk_coverage([1.0, 1.0, 0.5, 0.0], [False, True, False, True])
    assert rc["coverage"] == [1.0, 0.75, 0.5]
    assert rc["risk"] == [0.5, 1 / 3, 0.5]
    # AURC = 0.5*0.5 + (1/3)*0.25 + 0.5*0.25
    assert math.isclose(rc["aurc"], 0.25 + 1 / 12 + 0.125)


def test_retrieval_scores():
    s = per_question_scores(["a", "b", "c", "d"], {"b", "z"})
    assert s["recall@1"] == 0 and s["recall@3"] == 0.5 and s["all@20"] == 0 and s["mrr"] == 0.5
