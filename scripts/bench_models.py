"""Benchmark candidate Ollama models on the real prompts, before choosing the model assignment.

For each model it times the generator prompt and the validator prompt on 5 passages, checks
that the validator reply parses as JSON with one label per sentence, and projects the hours a
full run would take. Calls bypass the cache, so the timings are fresh. Results are written to
results/bench_models.json (used to justify the model choice, not reported as experiment results).

    python scripts/bench_models.py --models qwen3:8b
    python scripts/bench_models.py --models qwen3:8b,qwen3:4b --n 3 --questions 100

Run it with the laptop on AC power: on battery the CPU is throttled and timings are meaningless.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import prompts  # noqa: E402
from src.components import format_sentences  # noqa: E402
from src.config import load_config  # noqa: E402
from src.llm import ModelUnavailable, ollama_backend, parse_json_object  # noqa: E402
from src.textutil import split_answer_sentences  # noqa: E402

SYNTHETIC = ("Retrieval-augmented generation conditions a language model on passages returned by a "
             "retriever. Dense retrievers embed the question and each passage into one vector space "
             "and rank passages by cosine similarity, while lexical methods such as BM25 score exact "
             "term overlap with saturation and length normalisation. ")


def sample_passages(cfg: dict, rng: random.Random, k: int) -> tuple[str, str]:
    """Five real chunks if the index exists (question taken from the first), else synthetic text."""
    chunks_path = Path(cfg["paths"]["index_dir"]) / "chunks.jsonl"
    if chunks_path.exists():
        rows = [json.loads(line) for line in chunks_path.open(encoding="utf-8")]
        picked = rng.sample(rows, k)
        texts = [(r["doc_id"], r["page_start"], r["text"]) for r in picked]
        first = picked[0]["text"].split(". ")[0][:150]
        question = f"What does the paper say about the following: {first}?"
    else:
        texts = [(f"doc{i}", i, SYNTHETIC * 3) for i in range(k)]
        question = "How do dense and lexical retrievers rank passages?"
    blocks = [f"[P{i}] (source: {d}, p. {p})\n{t}" for i, (d, p, t) in enumerate(texts, start=1)]
    return "\n\n".join(blocks), question


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="comma-separated Ollama model tags")
    ap.add_argument("--n", type=int, default=3, help="timed calls per role and model")
    ap.add_argument("--questions", type=int, default=100, help="test-set size for the projection")
    args = ap.parse_args()

    cfg = load_config()
    m, o = cfg["models"], cfg["models"].get("ollama", {})
    k = cfg["retrieval"]["top_k"]
    rng = random.Random(cfg["eval"]["seed"])
    report = {"settings": {"num_ctx": o.get("num_ctx"), "think": o.get("think"), "top_k": k,
                           "max_tokens": m["max_tokens"]}, "models": {}}

    for model in [s.strip() for s in args.models.split(",") if s.strip()]:
        call = ollama_backend(host=o.get("host", "http://localhost:11434"), num_ctx=o.get("num_ctx", 8192),
                              think=o.get("think", False), seed=o.get("seed"),
                              keep_alive=o.get("keep_alive", "30m"))

        def req(system: str, user: str) -> dict:
            return {"model": model, "system": system, "user": user,
                    "max_tokens": m["max_tokens"], "temperature": m["temperature"]}

        print(f"\n== {model}")
        try:
            t0 = time.perf_counter()
            warm = call(req("Reply with OK.", "OK?"))
            print(f"  warm-up {time.perf_counter() - t0:.1f}s (load {warm.load_s:.1f}s)")
        except ModelUnavailable as exc:
            print(f"  STOP: {exc}")
            report["models"][model] = {"error": str(exc)}
            continue

        rows = {"generator": [], "validator": []}
        json_ok = 0
        for i in range(args.n):
            passages, question = sample_passages(cfg, rng, k)
            gen = call(req(prompts.GENERATOR_BASE,
                           prompts.GENERATOR_USER.format(passages=passages, question=question)))
            sentences = split_answer_sentences(gen.text) or ["(empty answer)"]
            val = call(req(prompts.VALIDATOR_SYSTEM, prompts.VALIDATOR_USER.format(
                question=question, passages=passages, sentences=format_sentences(sentences))))
            try:
                obj = parse_json_object(val.text)
                ok = len(obj.get("sentences", [])) == len(sentences)
            except (ValueError, TypeError):
                ok = False
            json_ok += ok
            for role, r in (("generator", gen), ("validator", val)):
                rows[role].append({"seconds": r.latency_s, "in_tokens": r.input_tokens,
                                   "out_tokens": r.output_tokens, "stop_reason": r.stop_reason})
            print(f"  call {i + 1}: generator {gen.latency_s:.1f}s ({gen.input_tokens} in / {gen.output_tokens} out), "
                  f"validator {val.latency_s:.1f}s ({val.input_tokens} in / {val.output_tokens} out), "
                  f"JSON {'ok' if ok else 'FAILED'}")

        med = {role: statistics.median(x["seconds"] for x in r) for role, r in rows.items()}
        # Unique local calls per question: generation for A(=B), A_prime, D(=C); validation for B, C.
        hours = args.questions * (3 * med["generator"] + 2 * med["validator"]) / 3600
        report["models"][model] = {"calls": rows, "median_s": med, "json_ok": f"{json_ok}/{args.n}",
                                   "projected_hours_full_run": round(hours, 1)}
        print(f"  median: generator {med['generator']:.1f}s, validator {med['validator']:.1f}s, "
              f"validator JSON {json_ok}/{args.n}")
        print(f"  projected local time for {args.questions} questions x 5 configs: {hours:.1f} h "
              f"(judge calls on a cloud model not included)")

    out = ROOT / "results" / "bench_models.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwritten {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
