"""E2 (and the raw material for E3, E4): run configurations end to end and judge them.

    python -m eval.run --limit 2 --out results/smoke      # smoke test
    python -m eval.run                                     # both phases, all configurations
    python -m eval.run --phase system                      # generator + validator only
    python -m eval.run --phase judge                       # judge only (after --phase system)

Two phases, because the system models and the judge model do not fit in RAM together on a
laptop: phase "system" keeps only the generator/validator loaded, phase "judge" only the judge.
Phase 1 writes <out>/system/<config>.jsonl; phase 2 adds the judge fields and writes the final
<out>/<config>.jsonl (one line per question, the file eval.metrics reads).

Configurations run in priority order (A, B, A_prime, C, D), so if time runs out the one dropped
is the last. Both phases resume: finished questions are skipped and every LLM call is cached.
"""
from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.config import load_config
from src.llm import ModelUnavailable, make_llm, ollama_model_digests
from src.pipeline import CONFIGS, Pipeline

from .judge import judge_response
from .testset import load_testset, read_jsonl, with_passages

PRIORITY = ["A", "B", "A_prime", "C", "D"]


def system_one(pipe: Pipeline, q: dict, config) -> dict:
    rec = pipe.answer(q["question"], config)
    rec.update({"qid": q["qid"], "type": q["type"], "gold_answer": q.get("gold_answer", ""),
                "gold_chunk_ids": q.get("gold_chunk_ids", [])})
    return rec


def judge_one(llm, cfg: dict, q: dict, rec: dict) -> dict:
    rec = dict(rec)
    rec["judge_shown"] = judge_response(llm, cfg, q, rec["passages_text"], rec["shown_sentences"])
    # The raw (pre-policy) answer is judged too, for the risk-coverage sweep. For configs
    # without a validator, raw == shown unless the generator emitted a control token.
    if CONFIGS[rec["config"]].use_validator:
        rec["judge_raw"] = judge_response(llm, cfg, q, rec["passages_text"], rec["generation_sentences"])
    else:
        rec["judge_raw"] = rec["judge_shown"]
    return rec


def run_one(pipe: Pipeline, llm, cfg: dict, q: dict, config) -> dict:
    """Both phases for one question (used by the tests)."""
    return judge_one(llm, cfg, q, system_one(pipe, q, config))


def _run_pool(name: str, todo: list, fn, out_path: Path, workers: int) -> None:
    print(f"[{name}] {len(todo)} to run -> {out_path}")
    if not todo:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lock, errors = threading.Lock(), 0
    with ThreadPoolExecutor(max_workers=workers) as pool, open(out_path, "a", encoding="utf-8") as fh:
        futures = {pool.submit(fn, item): key for key, item in todo}
        for i, fut in enumerate(as_completed(futures), start=1):
            try:
                rec = fut.result()
            except ModelUnavailable as exc:  # RUNBOOK.md rule 6: stop, never substitute
                pool.shutdown(wait=False, cancel_futures=True)
                raise SystemExit(f"STOP: {exc}")
            except Exception as exc:  # logged and retried on the next invocation
                errors += 1
                print(f"  ! {futures[fut]}: {type(exc).__name__}: {exc}")
                continue
            with lock:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
            if i % 5 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)
    if errors:
        print(f"[{name}] {errors} failed; run the same command again to retry them")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default=",".join(PRIORITY))
    ap.add_argument("--phase", choices=["system", "judge", "all"], default="all")
    ap.add_argument("--limit", type=int, default=None, help="first N questions per type (smoke test)")
    ap.add_argument("--out", default=None, help="output folder (default results/runs)")
    ap.add_argument("--top-k", type=int, default=None,
                    help="post-freeze extra experiment: override retrieval.top_k (requires --out)")
    args = ap.parse_args()

    cfg = load_config()
    if args.top_k is not None:
        if not args.out:
            raise SystemExit("--top-k needs --out, so the frozen runs in results/runs are never overwritten")
        cfg["retrieval"]["top_k"] = args.top_k
    questions = load_testset(cfg["paths"]["testset"])
    if args.limit:
        by_type: dict[str, list] = {}
        for q in questions:
            by_type.setdefault(q["type"], []).append(q)
        questions = [q for lst in by_type.values() for q in lst[:args.limit]]
    by_qid = {q["qid"]: q for q in questions}
    out_dir = Path(args.out) if args.out else Path(cfg["paths"]["results_dir"]) / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [c.strip() for c in args.configs.split(",") if c.strip()]
    unknown = [n for n in names if n not in CONFIGS]
    if unknown:
        raise SystemExit(f"unknown configurations: {unknown}")

    m = cfg["models"]
    digests = (ollama_model_digests(m.get("ollama", {}).get("host", "http://localhost:11434"),
                                    sorted({m["generator"], m["validator"], m["judge"]} - {None}))
               if m.get("backend") == "ollama" else {})
    (out_dir / "run_config.json").write_text(json.dumps(
        {"models": m, "model_digests": digests, "retrieval": cfg["retrieval"],
         "policy": cfg["policy"], "chunking": cfg["chunking"], "n_questions": len(questions)},
        indent=2))
    llm = make_llm(cfg)
    workers = cfg["eval"]["workers"]

    if args.phase in ("system", "all"):
        from src.retrieve import load_suite  # loads the embedding model; not needed for judging

        pipe = Pipeline(load_suite(cfg), llm, cfg)
        for name in names:
            path = out_dir / "system" / f"{name}.jsonl"
            done = {r["qid"] for r in read_jsonl(path)}
            todo = [(q["qid"], q) for q in questions if q["qid"] not in done]
            _run_pool(f"system {name}", todo, lambda q, c=CONFIGS[name]: system_one(pipe, q, c),
                      path, workers)

    if args.phase in ("judge", "all"):
        for name in names:
            sys_recs = [r for r in with_passages(read_jsonl(out_dir / "system" / f"{name}.jsonl"), cfg)
                        if r["qid"] in by_qid]
            path = out_dir / f"{name}.jsonl"
            done = {r["qid"] for r in read_jsonl(path)}
            todo = [(r["qid"], r) for r in sys_recs if r["qid"] not in done]
            missing = len(questions) - len(sys_recs)
            if missing:
                print(f"[judge {name}] {missing} questions have no system output yet; run --phase system")
            _run_pool(f"judge {name}", todo, lambda r: judge_one(llm, cfg, by_qid[r["qid"]], r),
                      path, workers)


if __name__ == "__main__":
    main()
