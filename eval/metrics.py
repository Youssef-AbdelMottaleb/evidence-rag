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
import re
from pathlib import Path

import numpy as np

from src.config import load_config

from .stats import bootstrap_ci, cohen_kappa, mcnemar_exact, risk_coverage
from .testset import ANSWERABLE, read_jsonl

CONFIG_ORDER = ["A", "A_prime", "B", "D", "C"]
# Extra runs after the freeze, reported separately: label -> (folder under results/, base configuration)
EXTRA_RUNS = {"D_k10": ("runs_k10", "D")}

# Absence statements: sentences that say what the passages do NOT contain ("the provided passages do
# not mention X"). Rule: a negation together with a reference to the passages. Added after the judge
# phase, when E5 showed the judge labelling such true statements "contradicted"; used only for the
# sensitivity analyses below, never for the primary metrics.
_NEG = re.compile(r"\b(not|no|cannot|lacks?|without)\b", re.I)
_SRC = re.compile(r"(\bpassages?\b|\bprovided (text|context|information|documents?)\b|\bgiven (text|context)\b"
                  r"|^\s*(\[P\d\])+|\bno information\b)", re.I)


def states_absence(sentence: str) -> bool:
    return bool(_NEG.search(sentence) and _SRC.search(sentence))


# ------------------------------------------------------------ per-question view

def derive(rec: dict) -> dict:
    js = rec["judge_shown"]
    abstained = rec["decision"] == "abstain" or bool(js["declines_to_answer"])
    answered = not abstained
    labels = js["labels"] if answered else []
    shown = rec.get("shown_sentences") or []
    content = [lbl for i, lbl in enumerate(labels) if not (i < len(shown) and states_absence(shown[i]))]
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
        "unsupported_content": answered and any(lbl != "supported" for lbl in content),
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


AUDIT_VALUES = {"true": True, "false": False}


def read_audit(path: Path) -> list[dict]:
    """Corrections of judge verdicts found by inspecting an extra run's changed questions (TSV)."""
    if not path.exists():
        return []
    lines = [ln for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    head = lines[0].split("\t")
    return [dict(zip(head, ln.split("\t"))) for ln in lines[1:]]


def compare_runs(base_rows: list[dict], rows: list[dict], ev: dict) -> dict:
    """Summary of an extra run and paired tests against its base configuration (same questions)."""
    ra, rb = {r["qid"]: r for r in base_rows}, {r["qid"]: r for r in rows}
    ids = sorted(ra)
    qa_ids = [i for i in ids if ra[i]["type"] in ANSWERABLE]
    return {
        "summary": summarise(rows, ev),
        "paired_vs_base": {m: mcnemar_exact([ra[i][m] for i in ids], [rb[i][m] for i in ids])
                           for m in ("acceptable", "answered", "unsupported", "unsupported_content", "error")},
        "answerable": {"base_correct_now_wrong": sum(ra[i]["acceptable"] and not rb[i]["acceptable"] for i in qa_ids),
                       "base_failed_now_correct": sum(not ra[i]["acceptable"] and rb[i]["acceptable"] for i in qa_ids),
                       "recovered_qids": [i for i in qa_ids if not ra[i]["acceptable"] and rb[i]["acceptable"]],
                       "lost_qids": [i for i in qa_ids if ra[i]["acceptable"] and not rb[i]["acceptable"]]},
        "changed_qids": [i for i in ids if any(ra[i][m] != rb[i][m] for m in ("acceptable", "answered"))],
    }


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
        "risk_unsupported_excl_absence": _ci([r["unsupported_content"] for r in ans], ev),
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


def retrieval_failures(records: list[dict], e1: dict[str, dict], mode: str, top_k: int,
                       ks: tuple[int, ...] = (5, 10, 20)) -> dict:
    """Where answerable questions fail. Added after the run (post-hoc, no model calls): each failure
    (declined or answered incorrectly) is split by whether a gold passage was among the top_k passages
    the generator saw, and the E1 ranking of the same retriever gives how many failed questions have
    a gold passage within k = 5, 10, 20. `ceiling_at_k` assumes each of those would then be answered
    correctly: an upper bound on accuracy at that k, not a measured accuracy."""
    qa = [r for r in records if r["type"] in ANSWERABLE]
    rows = []
    for r in qa:
        d = derive(r)
        gold = set(r["gold_chunk_ids"])
        seen = bool(gold & {h["chunk_id"] for h in r["retrieved"]})
        e = e1.get(r["qid"], {})
        rows.append({"qid": r["qid"], "ok": d["acceptable"], "declined": d["abstained"], "gold_seen": seen,
                     **{f"gold@{k}": e.get(f"{mode}.recall@{k}", 0.0) > 0 for k in ks}})
    n = len(rows)
    ok = sum(x["ok"] for x in rows)
    failed = [x for x in rows if not x["ok"]]
    seen = [x for x in rows if x["gold_seen"]]
    unseen = [x for x in rows if not x["gold_seen"]]
    return {
        "n_answerable": n, "n_acceptable": ok, "retriever": mode, "top_k": top_k,
        "accuracy_gold_seen": {"n": len(seen), "acceptable": sum(x["ok"] for x in seen)},
        "accuracy_gold_not_seen": {"n": len(unseen), "acceptable": sum(x["ok"] for x in unseen)},
        "failed": {"n": len(failed), "declined": sum(x["declined"] for x in failed),
                   "answered_wrong": sum(not x["declined"] for x in failed),
                   "gold_seen": sum(x["gold_seen"] for x in failed),
                   **{f"gold_within_{k}": sum(x[f"gold@{k}"] for x in failed) for k in ks}},
        "ceiling_at_k": {str(k): (ok + sum(x[f"gold@{k}"] for x in failed)) / n if n else float("nan")
                         for k in ks},
        "failed_qids": [x["qid"] for x in failed],
    }


def _agreement(human: list[str], pred: list[str]) -> dict:
    """Agreement of one checker with the human labels. Binary view: supported vs not supported
    (partially_supported, unsupported, contradicted), the same split as the strict risk metric.
    Detection treats "not supported" as the positive class: what the checker must catch."""
    nan = float("nan")
    hb = [x != "supported" for x in human]
    pb = [x != "supported" for x in pred]
    tp = sum(a and b for a, b in zip(hb, pb))
    return {"accuracy_4way": float(np.mean([a == b for a, b in zip(human, pred)])),
            "kappa_4way": cohen_kappa(human, pred),
            "accuracy_binary": float(np.mean([a == b for a, b in zip(hb, pb)])),
            "kappa_binary": cohen_kappa(hb, pb),
            "detect_precision": tp / sum(pb) if sum(pb) else nan,
            "detect_recall": tp / sum(hb) if sum(hb) else nan}


def e5_items(labels: list[dict], runs: dict[str, list[dict]]) -> tuple[list[dict], dict]:
    """Join human labels with the validator's and the judge's labels for the same raw sentence.
    A sentence is kept only if BOTH checkers returned a real label for it, so that the two are
    compared on the same sentences and neither is scored on a fallback: an unparseable output, or
    a sentence the judge skipped, is filled with "unsupported" by the pipeline, which is not a
    judgement. Exclusions are counted and reported."""
    index = {(r["config"], r["qid"]): r for rs in runs.values() for r in rs}
    items, excluded = [], {"no_record": 0, "validator_unparsed": 0, "judge_unparsed_or_incomplete": 0}
    for h in labels:
        rec = index.get((h["config"], h["qid"]))
        if rec is None:
            excluded["no_record"] += 1
            continue
        v, j = rec.get("validation") or {}, rec.get("judge_raw") or {}
        if not v.get("parse_ok"):
            excluded["validator_unparsed"] += 1
            continue
        if not j.get("parse_ok") or j.get("n_missing_labels", 0) or len(j.get("labels", [])) <= h["sentence_index"]:
            excluded["judge_unparsed_or_incomplete"] += 1
            continue
        i = h["sentence_index"]
        items.append({"cluster": h["qid"], "config": h["config"], "type": rec["type"], "human": h["label"],
                      "validator": v["labels"][i], "judge": j["labels"][i],
                      "absence": states_absence(h.get("sentence", ""))})
    return items, excluded


def e5_agreement(cfg: dict, runs: dict[str, list[dict]], ev: dict,
                 label_file: str = "human_labels.jsonl") -> dict | None:
    labels = read_jsonl(Path(cfg["paths"]["results_dir"]) / label_file)
    if not labels:
        return None
    items, excluded = e5_items(labels, runs)
    if not items:
        return None
    out = _e5_summary(items, excluded, ev)
    absent = [it for it in items if it["absence"]]
    out["absence_statements"] = {
        "n": len(absent),
        **{f"{name}_label_counts": {k: [it[name] for it in absent].count(k)
                                    for k in sorted({it[name] for it in absent})}
           for name in ("human", "validator", "judge")}}
    content = [it for it in items if not it["absence"]]
    if absent and content:
        out["excluding_absence_statements"] = _e5_summary(content, excluded, ev)
    return out


def _e5_summary(items: list[dict], excluded: dict, ev: dict) -> dict:
    human = [it["human"] for it in items]
    out = {"n_sentences": len(items), "n_answers": len({(it["config"], it["cluster"]) for it in items}),
           "excluded": excluded,
           "label_counts": {k: human.count(k) for k in sorted(set(human))},
           "ci_note": "95% bootstrap CIs resample questions (a question sampled under B and C is one cluster)"}
    # cluster bootstrap: sentences of one answer, and the B and C answers to one question, are not independent
    clusters = sorted({it["cluster"] for it in items})
    by_cluster = {c: [it for it in items if it["cluster"] == c] for c in clusters}
    rng = np.random.default_rng(ev["seed"])
    draws = rng.integers(0, len(clusters), size=(ev["bootstrap_samples"], len(clusters)))
    for name in ("validator", "judge"):
        pred = [it[name] for it in items]
        point = _agreement(human, pred)
        boot = {k: [] for k in point}
        for row in draws:
            sample = [it for ci in row for it in by_cluster[clusters[ci]]]
            for k, val in _agreement([it["human"] for it in sample], [it[name] for it in sample]).items():
                boot[k].append(val)
        out[name] = {k: {"mean": point[k], "ci95": [float(np.nanquantile(boot[k], 0.025)),
                                                    float(np.nanquantile(boot[k], 0.975))]}
                     for k in point}
        out[name]["predicted_label_counts"] = {k: pred.count(k) for k in sorted(set(pred))}
    return out


def e5_label_agreement(cfg: dict) -> dict | None:
    """Agreement between the human and the reference labels on the sentences both labelled."""
    res = Path(cfg["paths"]["results_dir"])
    ref = {(r["config"], r["qid"], r["sentence_index"]): r["label"] for r in read_jsonl(res / "reference_labels.jsonl")}
    hum = {(r["config"], r["qid"], r["sentence_index"]): r["label"] for r in read_jsonl(res / "human_labels.jsonl")}
    keys = sorted(set(ref) & set(hum))
    if not keys:
        return None
    h, r = [hum[k] for k in keys], [ref[k] for k in keys]
    return {"n_sentences": len(keys), **_agreement(h, r)}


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
                for m in ("unsupported", "unsupported_content", "error", "acceptable", "answered")}

    curves = {}
    for c in ("B", "C"):
        if c in runs:
            views = [raw_view(r) for r in runs[c]]
            curves[c] = {"error": risk_coverage([v["score"] for v in views], [v["error"] for v in views]),
                         "unsupported": risk_coverage([v["score"] for v in views], [v["unsupported"] for v in views])}
    points = {c: {"coverage": m["coverage"]["mean"], "risk_error": m["risk_error"]["mean"],
                  "risk_unsupported": m["risk_unsupported"]["mean"]} for c, m in main_tbl.items()}

    # E5 against the author's labels (reported); the blind LLM reference labels are an extra check
    e5 = {"human": e5_agreement(cfg, runs, ev, "human_labels.jsonl"),
          "reference": e5_agreement(cfg, runs, ev, "reference_labels.jsonl"),
          "human_vs_reference": e5_label_agreement(cfg)}
    # extra experiment after the freeze: D with more passages (eval.run --top-k 10 --out results/runs_k10)
    extra = {}
    for label, (folder, base) in EXTRA_RUNS.items():
        recs = sorted(read_jsonl(Path(cfg["paths"]["results_dir"]) / folder / f"{base}.jsonl"), key=lambda r: r["qid"])
        if base not in derived or {r["qid"] for r in recs} != {r["qid"] for r in derived[base]}:
            if recs:
                print(f"{label}: {len(recs)} of {len(derived.get(base, []))} questions, not reported yet")
            continue
        e = {"base": base, "folder": folder, "top_k": max(len(r["retrieved"]) for r in recs),
             **compare_runs(derived[base], [derive(r) for r in recs], ev)}
        audit = read_audit(Path("data/audit") / f"{label}_changed.tsv")
        if audit:
            fixed = []
            for r in recs:
                r = {**r, "judge_shown": dict(r["judge_shown"])}
                for a in audit:
                    if a["qid"] == r["qid"] and a["field"] != "-":
                        assert str(r["judge_shown"][a["field"]]).lower() == a["judge"], a
                        r["judge_shown"][a["field"]] = AUDIT_VALUES.get(a["audited"], a["audited"])
                fixed.append(r)
            changed = sorted(set(e["changed_qids"]))
            e["audit"] = {"inspected": [a["qid"] for a in audit],
                          "covers_all_changed": set(changed) <= {a["qid"] for a in audit},
                          "corrections": [a for a in audit if a["field"] != "-"],
                          **compare_runs(derived[base], [derive(r) for r in fixed], ev)}
        extra[label] = e
    if extra:
        (out_dir / "extra_runs.json").write_text(json.dumps(extra, indent=2))
        for label, e in extra.items():
            s = e["summary"]
            print(f"{label}: coverage {s['coverage']['mean']:.3f}, acc(Qa) {s['accuracy_answerable']['mean']:.3f}, "
                  f"risk_unsup {s['risk_unsupported']['mean']:.3f}, latency {s['latency_s']['median']:.0f}s")

    # post-hoc failure analysis against the E1 rankings (same index and retrievers as the run)
    from src.pipeline import CONFIGS
    e1 = {r["qid"]: r for r in read_jsonl(Path(cfg["paths"]["results_dir"]) / "e1_per_question.jsonl")}
    failures = ({c: retrieval_failures(rs, e1, CONFIGS[c].retrieval, cfg["retrieval"]["top_k"])
                 for c, rs in runs.items()} if e1 else {})
    for name, obj in (("main", main_tbl), ("by_type", by_type), ("paired_tests", paired),
                      ("risk_coverage", {"curves": curves, "operating_points": points}), ("e5_agreement", e5),
                      ("failure_analysis", failures)):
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
