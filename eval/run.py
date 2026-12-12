"""E2 (and the raw material for E3, E4): run configurations end to end and judge them.

    python -m eval.run --limit 10 --configs A,B          # smoke test (Sunday)
    python -m eval.run                                   # all five configurations, full test set

Output: results/runs/<config>.jsonl, one line per question. Re-running resumes: questions
already present are skipped, and every LLM call is cached.
"""
from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.config import load_config
from src.llm import make_llm
from src.pipeline import CONFIGS, Pipeline
from src.retrieve import load_suite

from .judge import judge_response
from .testset import load_testset, read_jsonl


def run_one(pipe: Pipeline, llm, cfg: dict, q: dict, config) -> dict:
    rec = pipe.answer(q["question"], config)
    rec["judge_shown"] = judge_response(llm, cfg, q, rec["passages_text"], rec["shown_sentences"])
    # The raw (pre-policy) answer is judged too, for the risk-coverage sweep. For configs
    # without a validator, raw == shown unless the generator emitted a control token.
    if config.use_validator:
        rec["judge_raw"] = judge_response(llm, cfg, q, rec["passages_text"], rec["generation_sentences"])
    else:
        rec["judge_raw"] = rec["judge_shown"]
    rec.update({"qid": q["qid"], "type": q["type"], "gold_answer": q.get("gold_answer", ""),
                "gold_chunk_ids": q.get("gold_chunk_ids", [])})
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--limit", type=int, default=None, help="first N questions per type (smoke test)")
    ap.add_argument("--out", default=None, help="output folder (default results/runs)")
    args = ap.parse_args()

    cfg = load_config()
    questions = load_testset(cfg["paths"]["testset"])
    if args.limit:
        by_type: dict[str, list] = {}
        for q in questions:
            by_type.setdefault(q["type"], []).append(q)
        questions = [q for lst in by_type.values() for q in lst[:args.limit]]
    out_dir = Path(args.out) if args.out else Path(cfg["paths"]["results_dir"]) / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_config.json").write_text(json.dumps(
        {"models": cfg["models"], "retrieval": cfg["retrieval"], "policy": cfg["policy"],
         "chunking": cfg["chunking"], "n_questions": len(questions)}, indent=2))

    suite = load_suite(cfg)
    llm = make_llm(cfg)
    pipe = Pipeline(suite, llm, cfg)

    for name in [c.strip() for c in args.configs.split(",") if c.strip()]:
        config = CONFIGS[name]
        path = out_dir / f"{name}.jsonl"
        done = {r["qid"] for r in read_jsonl(path)}
        todo = [q for q in questions if q["qid"] not in done]
        print(f"[{name}] {len(done)} done, {len(todo)} to run")
        lock = threading.Lock()
        errors = 0
        with ThreadPoolExecutor(max_workers=cfg["eval"]["workers"]) as pool, open(path, "a", encoding="utf-8") as fh:
            futures = {pool.submit(run_one, pipe, llm, cfg, q, config): q["qid"] for q in todo}
            for i, fut in enumerate(as_completed(futures), start=1):
                try:
                    rec = fut.result()
                except Exception as exc:  # logged and retried on the next invocation
                    errors += 1
                    print(f"  ! {futures[fut]}: {type(exc).__name__}: {exc}")
                    continue
                with lock:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                if i % 10 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)}")
        if errors:
            print(f"[{name}] {errors} questions failed; run the same command again to retry them")


if __name__ == "__main__":
    main()
