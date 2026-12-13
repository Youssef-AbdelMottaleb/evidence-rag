"""Human verification of drafted questions (the step that makes the test set "manually verified").

    python -m eval.review_questions                 # review all pending candidates
    python -m eval.review_questions --type unanswerable
    python -m eval.review_questions --export        # write accepted ones to the test set

Keys: [a]ccept  [e]dit then accept  [r]eject  [s]kip  [q]uit. Progress is saved after every key.
With a pre-review file (--suggestions, default logs/review_notes.md), each candidate also shows that
second opinion, and [u] accepts it with the suggested replacement text. The suggestion is advice
only: the decision is still the reviewer's, and records accepted this way are marked in `notes`.
Check: is the question clear and standalone? Is the answer right and fully supported by the
evidence shown? For unanswerable: do the top passages really NOT answer it? For conflict: does
the injected note contradict the original on exactly the point asked?
"""
from __future__ import annotations

import argparse
import re
import textwrap
from collections import Counter
from pathlib import Path

from src.config import load_config
from src.ingest import load_chunks

from .draft_questions import drafting_lock, review_lock
from .testset import read_jsonl, write_jsonl

W = 100


def show(text: str, indent: str = "    ") -> None:
    print(textwrap.fill(text, W, initial_indent=indent, subsequent_indent=indent))


def progress(rows: list[dict], targets: dict) -> str:
    acc = Counter(r["type"] for r in rows if r["status"] == "accepted")
    return "  ".join(f"{t}: {acc[t]}/{targets[t]}" for t in ("single", "multi", "unanswerable", "conflict"))


_SECTION_TYPES = {"single": "single", "multi": "multi", "conflict": "conflict", "unanswerable": "unanswerable"}
_ROW = re.compile(r"^\| (\d{3}) \| ([^|]+?) \| (.*) \|\s*$")


def load_suggestions(path: Path) -> dict[str, dict]:
    """Parse the pre-review tables: '## <Type> ...' headings, rows '| 005 | E | ... Q: `..` A: `..` |'."""
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    qtype = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            head = line[3:].lower()
            qtype = next((t for k, t in _SECTION_TYPES.items() if head.startswith(k)), None)
            continue
        m = _ROW.match(line)
        if qtype and m:
            num, rec, text = m.groups()
            q = re.search(r"Q: `([^`]+)`", text)
            a = re.search(r"A: `([^`]+)`", text)
            out[f"{qtype}-{num}"] = {"rec": rec.strip(), "text": text.strip(),
                                     "question": q.group(1) if q else None,
                                     "answer": a.group(1) if a else None}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", default=None)
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--no-retrieval", action="store_true", help="skip the top-3 passages for unanswerable")
    ap.add_argument("--suggestions", default="logs/review_notes.md",
                    help="pre-review notes to show next to each candidate ('' to hide them)")
    args = ap.parse_args()
    cfg = load_config()
    path = cfg["paths"]["candidates"]
    lock = drafting_lock(cfg)
    if lock.exists():
        raise SystemExit(f"Drafting is still running ({lock} exists). It rewrites {path} when it ends, "
                         "which would erase this review. Wait for it to finish. If no drafting job is "
                         "running (it crashed), delete the lock file and start again.")
    rows = read_jsonl(path)
    targets = cfg["testset_targets"]

    if args.export:
        accepted = [r for r in rows if r["status"] == "accepted"]
        write_jsonl(accepted, cfg["paths"]["testset"])
        n_edit = sum(r["edited"] for r in accepted)
        reviewed = sum(r["status"] in ("accepted", "rejected") for r in rows)
        print(f"{len(accepted)} accepted ({n_edit} edited) of {reviewed} reviewed -> {cfg['paths']['testset']}")
        print(progress(rows, targets))
        return

    rlock = review_lock(cfg)
    rlock.touch()
    try:
        chunks = {c.chunk_id: c for c in load_chunks(Path(cfg["paths"]["index_dir"]) / "chunks.jsonl")}
        suite = None
        if not args.no_retrieval and any(r["type"] == "unanswerable" and r["status"] == "pending" for r in rows):
            from src.retrieve import load_suite
            suite = load_suite(cfg)

        sugg = load_suggestions(Path(args.suggestions)) if args.suggestions else {}
        todo = [i for i, r in enumerate(rows) if r["status"] == "pending" and (args.type in (None, r["type"]))]
        for n, i in enumerate(todo, start=1):
            r = rows[i]
            print("\n" + "=" * W)
            print(f"[{n}/{len(todo)}] {r['qid']}  ({r['type']})   flags: {', '.join(r.get('draft_flags', [])) or 'none'}")
            print(progress(rows, targets))
            print("QUESTION:")
            show(r["question"])
            if r["type"] != "unanswerable":
                print("ANSWER:")
                show(r["gold_answer"])
            if r["type"] == "conflict":
                print(f"ALTERED ANSWER in injected note {r['conflict_doc']}:")
                show(r.get("altered_answer", ""))
            for cid in r["gold_chunk_ids"]:
                c = chunks.get(cid)
                print(f"EVIDENCE {cid}:" + ("" if c else "  (not in index yet: re-run src.ingest)"))
                if c:
                    show(c.text)
            if r["type"] == "unanswerable":
                show("Why unanswerable (drafter): " + r.get("why_unanswerable", ""))
                if suite:
                    hits, _ = suite.search("hybrid", r["question"], 3)
                    for h in hits:
                        print(f"TOP-{h.rank} {h.chunk_id}:")
                        show(suite.chunks[h.chunk_id].text[:700])
            sg = sugg.get(r["qid"])
            keys = {"a", "e", "r", "s", "q"}
            prompt = "[a]ccept [e]dit [r]eject [s]kip [q]uit > "
            if sg:
                print(f"PRE-REVIEW SUGGESTION (advice, check it against the evidence): {sg['rec']}")
                show(sg["text"])
                if sg["question"] or sg["answer"]:
                    keys.add("u")
                    prompt = "[a]ccept as is [u]se suggested edit [e]dit [r]eject [s]kip [q]uit > "
            while True:
                key = input(prompt).strip().lower()
                if key in keys:
                    break
            if key == "q":
                break
            if key == "s":
                continue
            if key == "u":
                if sg["question"]:
                    r["question"] = sg["question"]
                if sg["answer"] and r["type"] != "unanswerable":
                    r["gold_answer"] = sg["answer"]
                r["edited"] = True
                r["notes"] = "suggested edit applied"
                key = "a"
            if key == "e":
                q = input("New question (Enter keeps): ").strip()
                a = input("New answer (Enter keeps): ").strip() if r["type"] != "unanswerable" else ""
                note = input("Note (optional): ").strip()
                if q:
                    r["question"] = q
                if a:
                    r["gold_answer"] = a
                r["edited"] = bool(q or a)
                r["notes"] = note
                key = "a"
            r["status"] = "accepted" if key == "a" else "rejected"
            write_jsonl(rows, path)
        print("\n" + progress(rows, targets))
        print("When done: python -m eval.review_questions --export")
    finally:
        rlock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
