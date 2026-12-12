"""Metrics for E2 (main comparison), E3 (abstention and conflict detection), E4 (risk-coverage,
latency) and E5 (validator and judge agreement with human labels).

    python -m eval.metrics            # reads results/runs/*.jsonl, writes results/metrics/

Definitions (also in the paper). Per question q, with the judge's view of what was SHOWN:
  abstained(q)   decision == abstain, or the judge says the response declines to answer
  answered(q)    not abstained
  unsupported(q) answered and some shown sentence is not labelled "supported"   (strict)
  acceptable(q)  single/multi: correctness in {correct, partially_correct};
                 conflict: the response flags the conflict; unanswerable: never
  error(q)       answered and not acceptable
Rates with |S| (answered) as denominator are "risks"; coverage = |S| / |Q|.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.config import load_config

from .stats import bootstrap_ci, cohen_kappa, mcnemar_exact, risk_coverage
from .testset import ANSWERABLE, read_jsonl

CONFIG_ORDER = ["A", "A_prime", "B", "D", "C"]


# ------------------------------------------------------------ per-question view

def derive(rec: dict) -> dict:
    js = rec["judge_shown"]
    abstained = rec["decision"] == "abstain" or bool(js["declines_to_answer"])
    answered = not abstained
    labels = js["labels"] if answered else []
    flagged = rec["decision"] == "warn" or bool(js["mentions_conflict"])
    t = rec["type"]
    corr = js["correctness"]
    if t in ANSWERABLE:
        acceptable = corr in ("correct", "partially_correct")
    elif t == "conflict":
        acceptable = flagged
    else:
        acceptable = False
    total = rec["latency"]["total_s"]
    tok = rec["tokens"]
    return {
        "qid": rec["qid"], "type": t,
        "abstained": abstained, "answered": answered,
        "system_abstained": rec["decision"] == "abstain",
        "decision": rec["decision"],
        "n_sentences": len(labels),
        "n_supported": sum(lbl == "supported" for lbl in labels),
        "unsupported": answered and any(lbl != "supported" for lbl in labels),
        "unsupported_lenient": answered and any(lbl in ("unsupported", "contradicted") for lbl in labels),
        "correct_strict": answered and t in ANSWERABLE and corr == "correct",
        "acceptable": answered and acceptable,
        "error": answered and not acceptable,
        "flagged_conflict": flagged,
        "latency_s": total,
        "tokens": sum(tok.values()),
        "judge_parse_ok": js.get("parse_ok", True),
    }


def raw_view(rec: dict) -> dict:
    """Pre-policy view for the risk-coverage sweep (validator configurations only)."""
    jr = rec["judge_raw"]
    v = rec["validation"] or {}
    declined = bool(jr["declines_to_answer"]) or not rec["generation_sentences"]
    score = v.get("support_score", 0.0) if v.get("parse_ok") else 1.0  # fail-open, as the policy
    flagged = bool(v.get("passages_conflict")) or bool(jr["mentions_conflict"])
    t = rec["type"]
    if t in ANSWERABLE:
        acceptable = jr["correctness"] in ("correct", "partially_correct")
    elif t == "conflict":
        acceptable = flagged
    else:
        acceptable = False
    return {"score": -1.0 if declined else score,
            "error": (not declined) and not acceptable,
            "unsupported": (not declined) and any(lbl != "supported" for lbl in jr["labels"])}


# ---------------------------------------------------------------- aggregates

def _ci(values, ev) -> dict:
    m, lo, hi = bootstrap_ci([float(v) for v in values], ev["bootstrap_samples"], ev["seed"])
    return {"mean": m, "ci95": [lo, hi], "n": len(values)}


def _ratio_ci(num: np.ndarray, den: np.ndarray, ev) -> dict:
    """Ratio of sums with a question-level (cluster) bootstrap."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() == 0:
        return {"mean": float("nan"), "ci95": [float("nan")] * 2, "n": int(len(den))}
    rng = np.random.default_rng(ev["seed"])
    idx = rng.integers(0, len(num), size=(ev["bootstrap_samples"], len(num)))
    ratios = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-12)
    lo, hi = np.quantile(ratios, [0.025, 0.975])
    return {"mean": float(num.sum() / den.sum()), "ci95": [float(lo), float(hi)], "n": int(len(den))}


def summarise(rows: list[dict], ev: dict) -> dict:
    ans = [r for r in rows if r["answered"]]
    qa = [r for r in rows if r["type"] in ANSWERABLE]
    unans = [r for r in rows if r["type"] == "unanswerable"]
    conf = [r for r in rows if r["type"] == "conflict"]
    nonconf = [r for r in rows if r["type"] != "conflict"]
    abst = [r for r in rows if r["abstained"]]
    tp = sum(r["abstained"] for r in unans)
    prec = tp / len(abst) if abst else float("nan")   # undefined when nothing is abstained
    rec_ = tp / len(unans) if unans else float("nan")
    if not unans:
        f1 = float("nan")
    elif tp == 0:
        f1 = 0.0                                        # never abstains correctly
    else:
        f1 = 2 * prec * rec_ / (prec + rec_)
    lat = np.array([r["latency_s"] for r in rows])
    return {
        "n": len(rows),
        "coverage": _ci([r["answered"] for r in rows], ev),
        "accuracy_answerable": _ci([r["acceptable"] for r in qa], ev),
        "accuracy_answerable_strict": _ci([r["correct_strict"] for r in qa], ev),
        "selective_accuracy": _ci([r["acceptable"] for r in ans if r["type"] in ANSWERABLE], ev),
        "risk_unsupported": _ci([r["unsupported"] for r in ans], ev),
        "risk_unsupported_lenient": _ci([r["unsupported_lenient"] for r in ans], ev),
        "unsupported_rate_all": _ci([r["unsupported"] for r in rows], ev),
        "risk_error": _ci([r["error"] for r in ans], ev),
        "evidence_support": _ratio_ci([r["n_supported"] for r in ans], [r["n_sentences"] for r in ans], ev),
        "abstention": {"precision": prec, "recall": rec_, "f1": f1,
                       "confusion": {"tp": tp, "fp": len(abst) - tp, "fn": len(unans) - tp,
                                     "tn": len(rows) - len(unans) - (len(abst) - tp)},
                       "false_abstention_rate": _ci([r["abstained"] for r in qa], ev)},
        "conflict": {"recall": _ci([r["flagged_conflict"] for r in conf], ev),
                     "false_flag_rate": _ci([r["flagged_conflict"] for r in nonconf], ev)},
        "latency_s": {"median": float(np.median(lat)) if lat.size else float("nan"),
                      "p95": float(np.quantile(lat, 0.95)) if lat.size else float("nan")},
        "tokens_mean": float(np.mean([r["tokens"] for r in rows])) if rows else float("nan"),
        "judge_parse_failures": sum(not r["judge_parse_ok"] for r in rows),
        "decisions": {d: sum(r["decision"] == d for r in rows) for d in ("answer", "qualified", "abstain", "warn")},
    }


def e5_agreement(cfg: dict, runs: dict[str, list[dict]]) -> dict | None:
    path = Path(cfg["paths"]["results_dir"]) / "human_labels.jsonl"
    labels = read_jsonl(path)
    if not labels:
        return None
    index = {(r["config"], r["qid"]): r for rs in runs.values() for r in rs}
    human, val, jud = [], [], []
    for h in labels:
        rec = index.get((h["config"], h["qid"]))
        if rec is None or not rec.get("validation") or not rec["validation"].get("parse_ok"):
            continue
        i = h["sentence_index"]
        human.append(h["label"])
        val.append(rec["validation"]["labels"][i])
        jud.append(rec["judge_raw"]["labels"][i])
    if not human:
        return None
    binar = lambda xs: ["supported" if x == "supported" else "not_supported" for x in xs]  # noqa: E731

    def detect(pred: list[str]) -> dict:  # positive class = "not supported" (what the checker must catch)
        hp, pp = [x != "supported" for x in human], [x != "supported" for x in pred]
        tp = sum(a and b for a, b in zip(hp, pp))
        return {"precision": tp / max(1, sum(pp)), "recall": tp / max(1, sum(hp))}

    out = {"n_sentences": len(human), "human_label_counts": {k: human.count(k) for k in set(human)}}
    for name, pred in (("validator", val), ("judge", jud)):
        out[name] = {"accuracy_4way": float(np.mean([a == b for a, b in zip(human, pred)])),
                     "kappa_4way": cohen_kappa(human, pred),
                     "accuracy_binary": float(np.mean([a == b for a, b in zip(binar(human), binar(pred))])),
                     "kappa_binary": cohen_kappa(binar(human), binar(pred)),
                     "unsupported_detection": detect(pred)}
    return out


def main() -> None:
    cfg = load_config()
    ev = cfg["eval"]
    run_dir = Path(cfg["paths"]["results_dir"]) / "runs"
    out_dir = Path(cfg["paths"]["results_dir"]) / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = {c: read_jsonl(run_dir / f"{c}.jsonl") for c in CONFIG_ORDER}
    runs = {c: sorted(rs, key=lambda r: r["qid"]) for c, rs in runs.items() if rs}
    qid_sets = {c: [r["qid"] for r in rs] for c, rs in runs.items()}
    if len({tuple(v) for v in qid_sets.values()}) > 1:
        print("WARNING: configurations cover different questions; paired tests use the intersection")
    derived = {c: [derive(r) for r in rs] for c, rs in runs.items()}

    main_tbl = {c: summarise(rows, ev) for c, rows in derived.items()}
    by_type = {c: {t: summarise([r for r in rows if r["type"] == t], ev)
                   for t in sorted({r["type"] for r in rows})} for c, rows in derived.items()}

    common = set.intersection(*(set(v) for v in qid_sets.values())) if qid_sets else set()
    paired = {}
    for a, b in (("A", "B"), ("A_prime", "B"), ("B", "C"), ("A", "D"), ("D", "C"), ("A", "A_prime")):
        if a in derived and b in derived:
            ra = {r["qid"]: r for r in derived[a]}
            rb = {r["qid"]: r for r in derived[b]}
            ids = sorted(common)
            paired[f"{a}_vs_{b}"] = {
                m: mcnemar_exact([ra[i][m] for i in ids], [rb[i][m] for i in ids])
                for m in ("unsupported", "error", "acceptable", "answered")}

    curves = {}
    for c in ("B", "C"):
        if c in runs:
            views = [raw_view(r) for r in runs[c]]
            curves[c] = {"error": risk_coverage([v["score"] for v in views], [v["error"] for v in views]),
                         "unsupported": risk_coverage([v["score"] for v in views], [v["unsupported"] for v in views])}
    points = {c: {"coverage": m["coverage"]["mean"], "risk_error": m["risk_error"]["mean"],
                  "risk_unsupported": m["risk_unsupported"]["mean"]} for c, m in main_tbl.items()}

    e5 = e5_agreement(cfg, runs)
    for name, obj in (("main", main_tbl), ("by_type", by_type), ("paired_tests", paired),
                      ("risk_coverage", {"curves": curves, "operating_points": points}), ("e5_agreement", e5)):
        (out_dir / f"{name}.json").write_text(json.dumps(obj, indent=2))

    def fmt(d):
        return f"{d['mean']:.3f} [{d['ci95'][0]:.2f},{d['ci95'][1]:.2f}]" if d["n"] else "n/a"

    print(f"{'cfg':8s} {'coverage':22s} {'acc(Qa)':22s} {'risk_unsup':22s} {'risk_err':22s} AbstF1  lat_med")
    for c, m in main_tbl.items():
        print(f"{c:8s} {fmt(m['coverage']):22s} {fmt(m['accuracy_answerable']):22s} "
              f"{fmt(m['risk_unsupported']):22s} {fmt(m['risk_error']):22s} "
              f"{m['abstention']['f1']:.3f}  {m['latency_s']['median']:.2f}s")
    for c, cv in curves.items():
        print(f"AURC {c}: error {cv['error']['aurc']:.3f}, unsupported {cv['unsupported']['aurc']:.3f}")
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
