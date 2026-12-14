"""E5: human support labels for answer sentences, to measure the validator and the judge.

    python -m eval.label_support --n 70

Samples (question, configuration) pairs from the B and C system outputs (available once
`eval.run --phase system` has finished, before judging), stratified by question type,
and asks you to label every sentence of the RAW generated answer against the retrieved
passages. Your labels are ground truth; neither the validator's nor the judge's labels are
shown, so they cannot anchor you. Saves to results/human_labels.jsonl after every sentence.

Labels: [s]upported  [p]artially_supported  [u]nsupported  [c]ontradicted  [q]uit
"""
from __future__ import annotations

import argparse
import json
import random
import textwrap
from pathlib import Path

from src.config import load_config
from src.prompts import SUPPORT_DEFINITIONS

from .testset import read_jsonl, with_passages

KEYS = {"s": "supported", "p": "partially_supported", "u": "unsupported", "c": "contradicted"}


def e5_sample(cfg: dict, n: int) -> list[dict]:
    """The E5 sample: (question, configuration) answers from the B and C system outputs,
    stratified by question type with a fixed seed. Shared by the human labelling tool and the
    reference annotation export, so both label exactly the same sentences."""
    res = Path(cfg["paths"]["results_dir"])
    pool = []
    for c in ("B", "C"):
        # system-phase outputs: labelling can start while the judge phase is still running
        for r in with_passages(read_jsonl(res / "runs" / "system" / f"{c}.jsonl"), cfg):
            if r["generation_sentences"] and r.get("validation") and r["validation"].get("parse_ok"):
                pool.append(r)
    rng = random.Random(cfg["eval"]["seed"])
    by_type: dict[str, list] = {}
    for r in pool:
        by_type.setdefault(r["type"], []).append(r)
    for lst in by_type.values():
        rng.shuffle(lst)
    sample, types = [], sorted(by_type)
    while len(sample) < n and any(by_type.values()):
        for t in types:
            if by_type[t] and len(sample) < n:
                sample.append(by_type[t].pop())
    return sample


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=70)
    args = ap.parse_args()
    cfg = load_config()
    res = Path(cfg["paths"]["results_dir"])
    out_path = res / "human_labels.jsonl"
    done = {(r["config"], r["qid"], r["sentence_index"]) for r in read_jsonl(out_path)}

    sample = e5_sample(cfg, args.n)
    n_sent = sum(len(r["generation_sentences"]) for r in sample)
    print(f"{len(sample)} answers, {n_sent} sentences, {len(done)} already labelled; [q] saves and quits, "
          "and the next run resumes where you stopped.")
    # the same definitions the validator and the judge are given, so that E5 measures judgement,
    # not a difference in definitions
    print("\n" + SUPPORT_DEFINITIONS + "\nUse only the passages shown, not what you know about the papers.")
    with open(out_path, "a", encoding="utf-8") as fh:
        for k, r in enumerate(sample, start=1):
            todo = [i for i in range(len(r["generation_sentences"])) if (r["config"], r["qid"], i) not in done]
            if not todo:
                continue
            print("\n" + "=" * 100)
            print(f"[{k}/{len(sample)}] {r['qid']} ({r['type']}), config {r['config']}")
            print("QUESTION: " + r["question"])
            print("PASSAGES:")
            print(textwrap.indent(r["passages_text"], "    "))
            for i in todo:
                print(f"\nSENTENCE {i + 1}/{len(r['generation_sentences'])}: {r['generation_sentences'][i]}")
                key = ""
                while key not in KEYS and key != "q":
                    key = input("[s]upported [p]artial [u]nsupported [c]ontradicted [q]uit > ").strip().lower()
                if key == "q":
                    print(f"saved to {out_path}")
                    return
                fh.write(json.dumps({"config": r["config"], "qid": r["qid"], "sentence_index": i,
                                     "sentence": r["generation_sentences"][i], "label": KEYS[key]}) + "\n")
                fh.flush()
    print(f"done -> {out_path}")


if __name__ == "__main__":
    main()
