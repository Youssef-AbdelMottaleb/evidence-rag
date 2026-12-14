"""Test-set schema and I/O.

One JSON object per line:
{
  "qid": "single-007",
  "type": "single" | "multi" | "unanswerable" | "conflict",
  "question": "...",
  "gold_answer": "..." ,            # "" for unanswerable
  "gold_chunk_ids": ["doc:p3:0012"],  # evidence chunks; [] for unanswerable
  "conflict_doc": "conflict_003",    # injected document id (conflict type only)
  "status": "pending" | "accepted" | "rejected",
  "edited": false,                   # human changed the drafted text
  "notes": ""
}
"""
from __future__ import annotations

import json
from pathlib import Path

TYPES = ("single", "multi", "unanswerable", "conflict")
ANSWERABLE = ("single", "multi")


def read_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def with_passages(records: list[dict], cfg: dict) -> list[dict]:
    """Fill in `passages_text` where a run record leaves it out.

    The released run logs omit the passage text, because it is the papers' own text
    (scripts/strip_passages.py). It is rebuilt from the local index (scripts/download_corpus.py, then
    python -m src.ingest) with the pipeline's own formatting; for all 1,184 released records the
    rebuilt text is identical to the text the models saw.
    """
    missing = [r for r in records if "passages_text" not in r and "retrieved" in r]
    if not missing:
        return records
    from src.components import format_passages
    from src.ingest import load_chunks
    chunks = {c.chunk_id: c for c in load_chunks(Path(cfg["paths"]["index_dir"]) / "chunks.jsonl")}
    for r in missing:
        r["passages_text"] = format_passages([chunks[p["chunk_id"]] for p in r["retrieved"]])[0]
    return records


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def load_testset(path: str | Path) -> list[dict]:
    rows = [r for r in read_jsonl(path) if r.get("status", "accepted") == "accepted"]
    ids = [r["qid"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate qid in test set")
    for r in rows:
        if r["type"] not in TYPES:
            raise ValueError(f"{r['qid']}: unknown type {r['type']}")
    return rows
