"""E5 reference annotation: sentence labels from an LLM annotator, kept apart from human labels.

    python -m eval.reference_labels --export-blind out.txt   # the E5 sample, blind (no config, no checker labels)
    python -m eval.reference_labels                          # data/e5/reference_labels.tsv -> results/reference_labels.jsonl

The annotator sees only the question, the retrieved passages and the answer sentences of the same
sample that `eval.label_support` shows a human (`e5_sample`), and labels them with the same
definitions the validator and the judge are given. Item k in the TSV is the k-th answer of that
sample; sentence s is its s-th sentence (1-based). Two rules were fixed before the first label:
  * a sentence stated by one passage is supported even if another passage disagrees (conflict
    questions): the disagreement is what the separate conflict flag is for;
  * a sentence saying the passages do not contain X is supported if they indeed do not, and
    contradicted if they do.
A sentence that only states what the passages contain or omit ("the passages do not mention X")
is marked about_passages=1, so that agreement can also be reported without such statements, whose
labelling the shared definitions leave open (a sensitivity analysis, chosen after seeing the
disagreements). These labels measure agreement with a stronger model, not with a person.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.config import load_config

from .label_support import KEYS, e5_sample

ANNOTATOR = "claude-opus-5-5 (blind, written rules)"
TSV = Path("data/e5/reference_labels.tsv")


def export_blind(sample: list[dict], path: Path) -> None:
    blocks = []
    for k, r in enumerate(sample, start=1):
        sents = "\n".join(f"  S{i + 1}: {s}" for i, s in enumerate(r["generation_sentences"]))
        blocks.append(f"=== ITEM {k} ({r['type']})\nQUESTION: {r['question']}\nPASSAGES:\n"
                      f"{r['passages_text']}\nSENTENCES:\n{sents}")
    path.write_text("\n\n".join(blocks), encoding="utf-8")


def build(sample: list[dict], rows: list[dict]) -> list[dict]:
    valid = set(KEYS.values())
    seen, out = set(), []
    for row in rows:
        k, s, label = int(row["item"]), int(row["sentence"]), row["label"].strip()
        if label not in valid:
            raise ValueError(f"item {k} S{s}: unknown label {label!r}")
        if not 1 <= k <= len(sample) or not 1 <= s <= len(sample[k - 1]["generation_sentences"]):
            raise ValueError(f"item {k} S{s}: not in the E5 sample")
        if (k, s) in seen:
            raise ValueError(f"item {k} S{s}: labelled twice")
        seen.add((k, s))
        r = sample[k - 1]
        out.append({"config": r["config"], "qid": r["qid"], "sentence_index": s - 1,
                    "sentence": r["generation_sentences"][s - 1], "label": label,
                    "about_passages": row.get("about_passages", "0") == "1",
                    "reason": row.get("reason", ""), "annotator": ANNOTATOR})
    missing = sum(len(r["generation_sentences"]) for r in sample) - len(out)
    if missing:
        raise ValueError(f"{missing} sentences of the E5 sample have no label")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=70)
    ap.add_argument("--export-blind", type=Path)
    args = ap.parse_args()
    cfg = load_config()
    sample = e5_sample(cfg, args.n)
    if args.export_blind:
        export_blind(sample, args.export_blind)
        print(f"{len(sample)} answers -> {args.export_blind}")
        return
    with open(TSV, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    labels = build(sample, rows)
    out = Path(cfg["paths"]["results_dir"]) / "reference_labels.jsonl"
    out.write_text("".join(json.dumps(x) + "\n" for x in labels), encoding="utf-8")
    print(f"{len(labels)} reference labels -> {out}")


if __name__ == "__main__":
    main()
