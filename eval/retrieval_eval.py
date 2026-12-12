"""E1 (RQ1): dense vs BM25 vs hybrid retrieval on questions with gold evidence.

    python -m eval.retrieval_eval

Writes results/e1_retrieval.json and results/e1_per_question.jsonl. No LLM calls.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.config import load_config
from src.retrieve import load_suite

from .stats import bootstrap_ci, paired_bootstrap_diff
from .testset import load_testset, write_jsonl

KS = (1, 3, 5, 10, 20)
MODES = ("vector", "bm25", "hybrid")


def per_question_scores(ranked_ids: list[str], gold: set[str]) -> dict:
    out = {}
    for k in KS:
        top = set(ranked_ids[:k])
        out[f"recall@{k}"] = len(top & gold) / len(gold)
        out[f"all@{k}"] = float(gold <= top)
    rr = 0.0
    for rank, cid in enumerate(ranked_ids, start=1):
        if cid in gold:
            rr = 1.0 / rank
            break
    out["mrr"] = rr
    return out


def evaluate(suite, questions: list[dict], cfg: dict) -> tuple[dict, list[dict]]:
    max_k = max(KS)
    per_q: list[dict] = []
    for q in questions:
        gold = set(q["gold_chunk_ids"])
        missing = gold - set(suite.chunks)
        if missing:
            raise ValueError(f"{q['qid']}: gold chunks not in index {sorted(missing)} (rebuild?)")
        row = {"qid": q["qid"], "type": q["type"]}
        for mode in MODES:
            hits, secs = suite.search(mode, q["question"], max_k)
            scores = per_question_scores([h.chunk_id for h in hits], gold)
            row.update({f"{mode}.{m}": v for m, v in scores.items()})
            row[f"{mode}.seconds"] = secs
        per_q.append(row)

    ev = cfg["eval"]
    summary: dict = {"n_questions": len(per_q), "by_type": {}, "overall": {}, "paired": {}}
    metric_names = [f"recall@{k}" for k in KS] + [f"all@{k}" for k in KS] + ["mrr", "seconds"]

    def summarise(rows: list[dict]) -> dict:
        res = {}
        for mode in MODES:
            res[mode] = {}
            for m in metric_names:
                vals = [r[f"{mode}.{m}"] for r in rows]
                if m == "seconds":
                    res[mode]["median_seconds"] = float(np.median(vals))
                    continue
                mean, lo, hi = bootstrap_ci(vals, ev["bootstrap_samples"], ev["seed"])
                res[mode][m] = {"mean": mean, "ci95": [lo, hi]}
        return res

    summary["overall"] = summarise(per_q)
    for t in sorted({r["type"] for r in per_q}):
        summary["by_type"][t] = {"n": sum(r["type"] == t for r in per_q),
                                 **summarise([r for r in per_q if r["type"] == t])}
    for metric in ("recall@3", "recall@5", "mrr"):  # recall@3 = the generator's context (top_k)
        for a, b in (("vector", "hybrid"), ("bm25", "hybrid"), ("vector", "bm25")):
            d, lo, hi, p = paired_bootstrap_diff([r[f"{a}.{metric}"] for r in per_q],
                                                 [r[f"{b}.{metric}"] for r in per_q],
                                                 ev["bootstrap_samples"], ev["seed"])
            summary["paired"][f"{b}-minus-{a}.{metric}"] = {"diff": d, "ci95": [lo, hi], "p": p}
    return summary, per_q


def main() -> None:
    cfg = load_config()
    questions = [q for q in load_testset(cfg["paths"]["testset"]) if q["gold_chunk_ids"]]
    suite = load_suite(cfg)
    summary, per_q = evaluate(suite, questions, cfg)
    out = Path(cfg["paths"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "e1_retrieval.json").write_text(json.dumps(summary, indent=2))
    write_jsonl(per_q, out / "e1_per_question.jsonl")
    o = summary["overall"]
    print(f"E1 on {summary['n_questions']} questions with gold evidence")
    for mode in MODES:
        r3, r5, mrr = o[mode]["recall@3"], o[mode]["recall@5"], o[mode]["mrr"]
        print(f"  {mode:7s} Recall@3 {r3['mean']:.3f}  Recall@5 {r5['mean']:.3f} [{r5['ci95'][0]:.3f}, {r5['ci95'][1]:.3f}]"
              f"   MRR {mrr['mean']:.3f}")


if __name__ == "__main__":
    main()
