"""Statistics used throughout the evaluation: bootstrap CIs, paired tests, agreement."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def bootstrap_ci(values: Sequence[float], n_samples: int = 10000, seed: int = 5261,
                 alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean and percentile bootstrap CI over questions. Returns (mean, low, high)."""
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n_samples, x.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], n_samples: int = 10000,
                          seed: int = 5261, alpha: float = 0.05) -> tuple[float, float, float, float]:
    """Mean of (b - a) with CI, plus a two-sided bootstrap p-value. Inputs are paired by index."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError("paired samples must have equal length")
    d = b - a
    if d.size == 0:
        return (float("nan"),) * 4
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n_samples, d.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return float(d.mean()), float(lo), float(hi), float(min(1.0, p))


def mcnemar_exact(x: Sequence[bool], y: Sequence[bool]) -> dict:
    """Exact McNemar test on paired binary outcomes (e.g. 'answer unsupported' per question)."""
    from scipy.stats import binomtest

    x, y = np.asarray(x, bool), np.asarray(y, bool)
    b = int((x & ~y).sum())  # true under x only
    c = int((~x & y).sum())  # true under y only
    p = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
    return {"only_first": b, "only_second": c, "p_value": float(p)}


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    a, b = list(a), list(b)
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label lists")
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(lbl) / n) * (b.count(lbl) / n) for lbl in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def risk_coverage(scores: Sequence[float], errors: Sequence[bool]) -> dict:
    """Selective-prediction curve: answer when score >= tau, sweeping tau over all scores.

    Returns coverage and risk at every distinct threshold (ordered by decreasing coverage)
    and the area under the risk-coverage step curve (AURC; lower is better). Tied scores
    are answered or withheld together, so the result does not depend on tie order.
    (Selective prediction: Geifman & El-Yaniv, 2017.)
    """
    s = np.asarray(scores, float)
    e = np.asarray(errors, bool)
    if s.size == 0:
        return {"coverage": [], "risk": [], "thresholds": [], "aurc": float("nan")}
    order = np.argsort(-s, kind="stable")      # most confident first
    s_sorted, e_sorted = s[order], e[order]
    k = np.arange(1, s.size + 1)
    risk_at_k = np.cumsum(e_sorted) / k
    coverage_at_k = k / s.size
    keep = np.r_[s_sorted[1:] != s_sorted[:-1], True]   # last index of each tied block
    cov, risk, thr = coverage_at_k[keep], risk_at_k[keep], s_sorted[keep]
    aurc = float(np.sum(risk * np.diff(np.r_[0.0, cov])))
    return {"coverage": cov[::-1].tolist(), "risk": risk[::-1].tolist(),
            "thresholds": thr[::-1].tolist(), "aurc": aurc}
