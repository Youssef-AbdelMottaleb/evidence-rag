"""Draft candidate test questions with an LLM. EVERY candidate is then accepted, edited or
rejected by a human with eval/review_questions.py; only accepted ones enter the test set.

    python -m eval.draft_questions --types single,multi,conflict      # step 1 (before dense index)
    python -m src.ingest && python -m src.retrieve                    # re-index with conflict notes
    python -m eval.draft_questions --types unanswerable               # step 2 (needs the index)

Chunks are sampled without replacement across types, so no chunk serves two questions.
"""
from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

from src.config import load_config
from src.ingest import Chunk, load_chunks
from src.llm import make_llm, parse_json_object
from src.textutil import normalise_whitespace

from .testset import read_jsonl, write_jsonl

DRAFT_SYSTEM = "You write evaluation questions for a benchmark of question answering over research papers. Follow the instructions exactly and return only JSON."

SINGLE = """Passage (from {doc}, p. {page}):
{text}

Write one question that:
1. can be answered fully from this passage alone;
2. makes sense to a reader who has not seen the passage: name the method, paper or concept explicitly, never "the passage", "the authors" or "this paper";
3. has a short factual answer of one or two sentences;
4. asks for a specific detail (a number, a design choice, a definition, a finding), not general knowledge.

Return {{"question": "...", "answer": "...", "evidence_quote": "<sentence(s) copied verbatim from the passage>"}}.
If the passage has no suitable content (a table fragment, a reference list, garbled text), return {{"skip": true}}."""

MULTI = """Passage A (from {doc_a}, p. {page_a}):
{text_a}

Passage B (from {doc_b}, p. {page_b}):
{text_b}

Write one question whose complete answer needs information from BOTH passages (for example, a comparison or a combination of two facts). Name methods or papers explicitly; never say "passage A". The answer should be one or two sentences.

Return {{"question": "...", "answer": "...", "evidence_quote_a": "<verbatim from A>", "evidence_quote_b": "<verbatim from B>"}}.
If no natural question needs both passages, return {{"skip": true}}."""

UNANSWERABLE = """Passage (from {doc}, p. {page}):
{text}

Write one question on the same topic that a reader might plausibly ask, but that this passage does NOT answer and that research papers on retrieval-augmented generation and hallucination are unlikely to answer either. Make it specific: ask for a number, dataset, setting or comparison that is not reported. Do not ask about opinions or the future. Name methods or papers explicitly.

Return {{"question": "...", "why_unanswerable": "..."}}. If you cannot, return {{"skip": true}}."""

ANSWERABILITY_CHECK = """Question: {question}

Passages:
{passages}

Does any passage contain the information needed to answer the question, fully or partly?
Return {{"answerable": true or false, "passage": "<id or empty>"}}."""

CONFLICT = """Passage (from {doc}, p. {page}):
{text}

Pick one specific factual claim in this passage (preferably a number, a name, or a design choice). Then write:
(a) a question whose answer is that fact (name the method or paper explicitly);
(b) the answer according to the passage;
(c) a different, plausible, but incompatible answer;
(d) a short note of 60-100 words in neutral academic style, as if written by another author summarising the same work, that states the incompatible answer (c) as fact and names the method or paper explicitly. Do not mention errors, corrections, or this passage.

Return {{"question": "...", "answer": "...", "altered_answer": "...", "note": "...", "evidence_quote": "<verbatim from the passage>"}}.
If the passage has no suitable fact, return {{"skip": true}}."""


def usable(c: Chunk) -> bool:
    alpha = sum(ch.isalpha() for ch in c.text) / max(1, len(c.text))
    return not c.injected and c.n_words >= 120 and alpha >= 0.65


def round_robin_sample(chunks: list[Chunk], n: int, rng: random.Random, taken: set[str]) -> list[Chunk]:
    """Spread the sample evenly over documents."""
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        if c.chunk_id not in taken and usable(c):
            by_doc.setdefault(c.doc_id, []).append(c)
    for lst in by_doc.values():
        rng.shuffle(lst)
    docs = sorted(by_doc)
    out: list[Chunk] = []
    while len(out) < n and any(by_doc.values()):
        for d in docs:
            if by_doc[d] and len(out) < n:
                out.append(by_doc[d].pop())
    for c in out:
        taken.add(c.chunk_id)
    return out


def quote_found(quote: str, text: str) -> bool:
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())  # noqa: E731
    return bool(quote) and norm(quote)[:120] in norm(text)


_STOP = set("the a an of in on to and or for is are was were by with as at from that this which what how does do "
             "did its it be can their they than used use using method paper model".split())


def _key_tokens(s: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", s.lower()) if t not in _STOP}


def note_contradicts(note: str, gold: str, altered: str) -> bool:
    """True if the injected note states the altered answer and not the original one: it contains most of the
    words that set the altered answer apart from the gold answer, and none of the gold answer's own words.
    Drafts that fail (the note restates the original fact, or hedges with both values) are dropped."""
    g, a, n = _key_tokens(gold), _key_tokens(altered), _key_tokens(note)
    only_a, only_g = a - g, g - a
    if not only_a or not only_g:
        return False
    return len(only_a & n) / len(only_a) >= 0.6 and not (only_g & n)


def ask(llm, cfg, prompt: str) -> dict | None:
    m = cfg["models"]
    resp = llm.complete(m["drafter"], DRAFT_SYSTEM, prompt, 900, m["temperature"])
    try:
        obj = parse_json_object(resp.text)
    except ValueError:
        return None
    return None if obj.get("skip") else obj


def draft_single(llm, cfg, chunks, n, rng, taken) -> list[dict]:
    out = []
    for c in round_robin_sample(chunks, n, rng, taken):
        obj = ask(llm, cfg, SINGLE.format(doc=c.doc_id, page=c.page_start, text=c.text))
        if obj and obj.get("question"):
            out.append({"type": "single", "question": obj["question"], "gold_answer": obj.get("answer", ""),
                        "gold_chunk_ids": [c.chunk_id],
                        "draft_flags": [] if quote_found(obj.get("evidence_quote", ""), c.text) else ["quote_not_found"]})
    return out


def draft_multi(llm, cfg, chunks, n, rng, taken) -> list[dict]:
    from src.retrieve import BM25Retriever

    pool = [c for c in chunks if usable(c)]
    bm25 = BM25Retriever(pool)
    by_id = {c.chunk_id: c for c in pool}
    order = {c.chunk_id: i for i, c in enumerate(pool)}
    out = []
    for a in round_robin_sample(chunks, n, rng, taken):
        cands = [h.chunk_id for h in bm25.search(a.text, 30)[1:]]
        cands = [cid for cid in cands if cid not in taken and
                 (by_id[cid].doc_id != a.doc_id or abs(order[cid] - order[a.chunk_id]) > 2)]
        if not cands:
            continue
        b = by_id[rng.choice(cands[:12])]
        taken.add(b.chunk_id)
        obj = ask(llm, cfg, MULTI.format(doc_a=a.doc_id, page_a=a.page_start, text_a=a.text,
                                         doc_b=b.doc_id, page_b=b.page_start, text_b=b.text))
        if obj and obj.get("question"):
            flags = []
            if not quote_found(obj.get("evidence_quote_a", ""), a.text):
                flags.append("quote_a_not_found")
            if not quote_found(obj.get("evidence_quote_b", ""), b.text):
                flags.append("quote_b_not_found")
            out.append({"type": "multi", "question": obj["question"], "gold_answer": obj.get("answer", ""),
                        "gold_chunk_ids": [a.chunk_id, b.chunk_id], "draft_flags": flags})
    return out


def draft_conflict(llm, cfg, chunks, n, rng, taken, start_index: int) -> list[dict]:
    inj_dir = Path(cfg["paths"]["injected_dir"])
    inj_dir.mkdir(parents=True, exist_ok=True)
    pool = [c for c in chunks if re.search(r"\d", c.text)]  # prefer chunks with numbers
    out, k = [], start_index
    for c in round_robin_sample(pool, n, rng, taken):
        obj = ask(llm, cfg, CONFLICT.format(doc=c.doc_id, page=c.page_start, text=c.text))
        if not (obj and obj.get("question") and obj.get("note")):
            continue
        if not note_contradicts(obj["note"], obj.get("answer", ""), obj.get("altered_answer", "")):
            continue  # the note does not state an incompatible answer: no conflict to test
        k += 1
        doc_id = f"conflict_{k:03d}"
        (inj_dir / f"{doc_id}.txt").write_text(normalise_whitespace(obj["note"]) + "\n", encoding="utf-8")
        out.append({"type": "conflict", "question": obj["question"], "gold_answer": obj.get("answer", ""),
                    "altered_answer": obj.get("altered_answer", ""), "conflict_doc": doc_id,
                    "gold_chunk_ids": [c.chunk_id, f"{doc_id}:p1:0000"],
                    "draft_flags": [] if quote_found(obj.get("evidence_quote", ""), c.text) else ["quote_not_found"]})
    return out


def draft_unanswerable(llm, cfg, chunks, n, rng, taken) -> list[dict]:
    from src.components import format_passages
    from src.retrieve import load_suite

    suite = load_suite(cfg)
    out = []
    for c in round_robin_sample(chunks, n, rng, taken):
        obj = ask(llm, cfg, UNANSWERABLE.format(doc=c.doc_id, page=c.page_start, text=c.text))
        if not (obj and obj.get("question")):
            continue
        # Top 5 hybrid passages: stricter than the system, which sees only the top 3 (config top_k).
        hits, _ = suite.search("hybrid", obj["question"], 5)
        passages, _ = format_passages([suite.chunks[h.chunk_id] for h in hits])
        check = ask(llm, cfg, ANSWERABILITY_CHECK.format(question=obj["question"], passages=passages))
        if check is None or check.get("answerable", True):
            continue  # the automatic check found (possible) evidence: drop it
        out.append({"type": "unanswerable", "question": obj["question"], "gold_answer": "",
                    "gold_chunk_ids": [], "why_unanswerable": obj.get("why_unanswerable", ""),
                    "source_chunk_id": c.chunk_id,
                    "draft_flags": []})
    return out


def drafting_lock(cfg: dict) -> Path:
    """Marker that drafting is running. Drafting rewrites candidates.jsonl when it finishes, so a
    review saved in the meantime would be overwritten; eval.review_questions refuses to start while
    this file exists."""
    return Path(cfg["paths"]["candidates"]).with_name(".drafting.lock")


def review_lock(cfg: dict) -> Path:
    """Marker that eval.review_questions is open; it rewrites candidates.jsonl after every key, so
    `--merge` refuses to run while this file exists."""
    return Path(cfg["paths"]["candidates"]).with_name(".review.lock")


def merge(cfg: dict, extra: Path) -> None:
    """Append drafts written with --out to candidates.jsonl (qids were already made unique)."""
    if review_lock(cfg).exists():
        raise SystemExit(f"The question review is open ({review_lock(cfg)} exists). Quit it with q, then merge. "
                         "If no review is running, delete the lock file.")
    main_rows = read_jsonl(cfg["paths"]["candidates"])
    have = {r["qid"] for r in main_rows}
    new = [r for r in read_jsonl(extra) if r["qid"] not in have]
    write_jsonl(main_rows + new, cfg["paths"]["candidates"])
    print(f"merged {len(new)} candidates from {extra} -> {cfg['paths']['candidates']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", default="single,multi,conflict")
    ap.add_argument("--n", type=int, default=None, help="passages to sample per type (default: target x oversample)")
    ap.add_argument("--out", type=Path, default=None,
                    help="write new drafts to this file instead of candidates.jsonl, so a review can run meanwhile")
    ap.add_argument("--merge", type=Path, default=None, help="append a file written with --out to candidates.jsonl")
    args = ap.parse_args()
    cfg = load_config()
    if args.merge:
        return merge(cfg, args.merge)
    if args.out:
        return draft(cfg, args.types, args.n, args.out)
    lock = drafting_lock(cfg)
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.touch()
    try:
        draft(cfg, args.types, args.n)
    finally:
        lock.unlink(missing_ok=True)


def draft(cfg: dict, types: str, n_override: int | None = None, out: Path | None = None) -> None:
    chunks = load_chunks(Path(cfg["paths"]["index_dir"]) / "chunks.jsonl")
    llm = make_llm(cfg)
    previous = read_jsonl(out) if out else []  # earlier --out drafts count for qids and sampling
    existing = read_jsonl(cfg["paths"]["candidates"]) + previous
    taken = {cid for r in existing for cid in r.get("gold_chunk_ids", []) + [r.get("source_chunk_id")] if cid}
    rng = random.Random(cfg["eval"]["seed"] + len(existing))
    targets, over = cfg["testset_targets"], cfg["testset_targets"]["oversample"]
    new: list[dict] = []
    for t in [t.strip() for t in types.split(",") if t.strip()]:
        n = n_override or int(round(targets[t] * over))
        if t == "single":
            new += draft_single(llm, cfg, chunks, n, rng, taken)
        elif t == "multi":
            new += draft_multi(llm, cfg, chunks, n, rng, taken)
        elif t == "conflict":
            start = sum(r["type"] == "conflict" for r in existing)
            new += draft_conflict(llm, cfg, chunks, n, rng, taken, start)
        elif t == "unanswerable":
            new += draft_unanswerable(llm, cfg, chunks, n, rng, taken)
        else:
            raise SystemExit(f"unknown type {t}")
        print(f"{t}: drafted {sum(r['type'] == t for r in new)} candidates")
    counters = {t: sum(r["type"] == t for r in existing) for t in targets if t != "oversample"}
    for r in new:
        counters[r["type"]] += 1
        r.update({"qid": f"{r['type']}-{counters[r['type']]:03d}", "status": "pending", "edited": False,
                  "notes": "", "drafted_by": cfg["models"]["drafter"]})
    if out:
        write_jsonl(previous + new, out)
        print(f"{len(new)} new candidates -> {out}; merge after the review: --merge {out}")
        return
    write_jsonl(existing + new, cfg["paths"]["candidates"])
    print(f"{len(new)} new candidates -> {cfg['paths']['candidates']}")
    if any(r["type"] == "conflict" for r in new):
        print("Conflict notes were written: re-run `python -m src.ingest && python -m src.retrieve` now.")


if __name__ == "__main__":
    main()
