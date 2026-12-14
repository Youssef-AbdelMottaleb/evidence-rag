"""Remove the passage text from run logs before they are published.

    python scripts/strip_passages.py results/runs results/runs_k10 results/smoke
    python scripts/strip_passages.py --check results      # exit 1 if any record still has the text

`passages_text` is the retrieved papers' own text; the corpus is not redistributed
(data/corpus/manifest.csv). Chunk IDs, answers, labels and timings stay, and eval.testset.with_passages
rebuilds the identical text from the local index. Other fields and line formatting are left unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def strip_text(text: str) -> tuple[str, int]:
    out, n = [], 0
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\n")
        if '"passages_text"' in body:
            rec = json.loads(body)
            if "passages_text" in rec:
                del rec["passages_text"]
                n += 1
                line = json.dumps(rec, ensure_ascii=False) + ("\n" if line.endswith("\n") else "")
        out.append(line)
    return "".join(out), n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    files = sorted({f for p in map(Path, args.paths) for f in ([p] if p.is_file() else p.rglob("*.jsonl"))})
    total = 0
    for f in files:
        new, n = strip_text(f.read_text(encoding="utf-8"))
        total += n
        if n and not args.check:
            f.write_text(new, encoding="utf-8")
            print(f"{f}: {n} records stripped")
    if args.check:
        print(f"{total} records with passage text in {len(files)} files")
        sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
