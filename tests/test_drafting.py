import json
import random

from eval.draft_questions import draft_conflict, draft_multi, draft_single, quote_found
from src.ingest import ingest_corpus
from src.llm import LLM, stub_backend

from .conftest import CHUNK_CFG


def drafter(model, system, user):
    if "Passage A" in user:
        return json.dumps({"question": "How do BM25 and RRF differ?", "answer": "...",
                           "evidence_quote_a": "x", "evidence_quote_b": "y"})
    if "incompatible answer" in user:
        return json.dumps({"question": "Which k1 value?", "answer": "1.5", "altered_answer": "9",
                           "note": "Technical summary. BM25 uses k1 = 9 in this method.", "evidence_quote": ""})
    quote = user.split("\n")[1][:80]
    return json.dumps({"question": "What does BM25 use?", "answer": "k1 and b", "evidence_quote": quote})


def test_drafting_paths(tmp_path, tiny_corpus):
    chunks = ingest_corpus(tiny_corpus / "pdfs", None, CHUNK_CFG)
    assert len(chunks) >= 6
    for c in chunks:  # relax the length filter for the tiny corpus
        c.n_words = max(c.n_words, 150)
    cfg = {"models": {"drafter": "d", "temperature": 0.0},
           "paths": {"injected_dir": str(tmp_path / "inj")}}
    llm = LLM(stub_backend(drafter))
    taken: set[str] = set()
    rng = random.Random(0)
    singles = draft_single(llm, cfg, chunks, 2, rng, taken)
    assert singles and all(r["type"] == "single" and len(r["gold_chunk_ids"]) == 1 for r in singles)
    conflicts = draft_conflict(llm, cfg, chunks, 1, rng, taken, 0)
    assert conflicts and conflicts[0]["gold_chunk_ids"][1] == "conflict_001:p1:0000"
    assert (tmp_path / "inj" / "conflict_001.txt").exists()
    multis = draft_multi(llm, cfg, chunks, 1, rng, taken)
    assert all(len(r["gold_chunk_ids"]) == 2 for r in multis)
    used = [cid for r in singles + conflicts + multis for cid in r["gold_chunk_ids"] if "conflict" not in cid]
    assert len(used) == len(set(used))   # no chunk reused across questions


def test_quote_found_is_whitespace_and_case_insensitive():
    assert quote_found("BM25  is LEXICAL", "Intro. bm25 is lexical, and fast.")
    assert not quote_found("", "anything")
