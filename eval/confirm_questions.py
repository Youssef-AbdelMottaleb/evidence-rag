"""The author's own check of the screened test set: keep or drop each of the 92 questions.

    python -m eval.confirm_questions             # resumes where you stopped; [q] saves and quits
    python -m eval.confirm_questions --summary   # counts only

HUMAN-ONLY, like eval.label_support: Youssef answers every prompt himself. It refuses to run without
an interactive terminal, so answers cannot be piped in. Verdicts go to data/testset/author_check.jsonl.

For each question it shows the question, the gold answer and its evidence passages (for conflict
questions also the injected note; for unanswerable questions the three passages the hybrid retriever
returned in the D run). Check against the same rules as the screening: the question is clear and
stands on its own, the gold answer is right and fully stated in the evidence, a multi-passage question
needs both passages, a conflict note states the altered answer, an unanswerable question is not
answered by the passages shown.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from collections import Counter
from datetime import datetime
from pathlib import Path

from src.config import load_config
from src.ingest import load_chunks

from .testset import read_jsonl

OUT = Path("data/testset/author_check.jsonl")
W = 100


def show(text: str, indent: str = "    ") -> None:
    for para in str(text).splitlines() or [""]:
        print(textwrap.fill(para, W, initial_indent=indent, subsequent_indent=indent))


def summary(questions: list[dict], checks: dict[str, dict]) -> None:
    by = Counter((q["type"], checks[q["qid"]]["verdict"]) for q in questions if q["qid"] in checks)
    print(f"{len(checks)} of {len(questions)} questions checked")
    for t in ("single", "multi", "unanswerable", "conflict"):
        print(f"  {t:13s} keep {by[(t, 'keep')]:3d}   drop {by[(t, 'drop')]:3d}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    questions = read_jsonl(Path(cfg["paths"]["testset"]) if "testset" in cfg["paths"]
                           else Path("data/testset/questions.jsonl"))
    checks = {r["qid"]: r for r in read_jsonl(OUT)} if OUT.exists() else {}
    if args.summary:
        return summary(questions, checks)
    if not sys.stdin.isatty():
        raise SystemExit("eval.confirm_questions is human-only: run it yourself in a terminal.")

    chunks = {c.chunk_id: c for c in load_chunks(Path(cfg["paths"]["index_dir"]) / "chunks.jsonl")}
    run_d = {r["qid"]: r for r in read_jsonl(Path(cfg["paths"]["results_dir"]) / "runs" / "D.jsonl")}
    todo = [q for q in questions if q["qid"] not in checks]
    print(f"{len(questions)} questions, {len(checks)} already checked, {len(todo)} to go. "
          "[k]eep  [d]rop  [q]uit (progress is saved after every answer).")
    with open(OUT, "a", encoding="utf-8") as fh:
        for n, q in enumerate(todo, start=len(checks) + 1):
            print("\n" + "=" * W)
            print(f"[{n}/{len(questions)}] {q['qid']} ({q['type']})")
            print("QUESTION:")
            show(q["question"])
            if q["type"] == "unanswerable":
                print("WHY IT SHOULD BE UNANSWERABLE:")
                show(q.get("why_unanswerable", ""))
                print("PASSAGES THE HYBRID RETRIEVER RETURNED (run D):")
                show(run_d[q["qid"]]["passages_text"] if q["qid"] in run_d else "(not in the D run)")
            else:
                print("GOLD ANSWER:")
                show(q["gold_answer"])
                if q["type"] == "conflict":
                    print("ALTERED ANSWER IN THE INJECTED NOTE:")
                    show(q.get("altered_answer", ""))
                for cid in q["gold_chunk_ids"]:
                    c = chunks.get(cid)
                    print(f"EVIDENCE {cid}" + (" (injected note)" if c and c.injected else "") + ":")
                    show(c.text if c else "(passage not found in the index)")
            key = ""
            while key not in ("k", "d", "q"):
                key = input("[k]eep  [d]rop  [q]uit > ").strip().lower()
            if key == "q":
                print(f"saved to {OUT}")
                return
            reason = input("reason for dropping > ").strip() if key == "d" else ""
            fh.write(json.dumps({"qid": q["qid"], "type": q["type"], "verdict": "keep" if key == "k" else "drop",
                                 "reason": reason, "checked_at": datetime.now().isoformat(timespec="seconds")})
                     + "\n")
            fh.flush()
    summary(questions, {r["qid"]: r for r in read_jsonl(OUT)})


if __name__ == "__main__":
    main()
