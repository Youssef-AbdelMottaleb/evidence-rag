# Runbook for the evidence-aware RAG experiments

Project: CSCE 5261 (AUC) research project, "Improving the Reliability of Retrieval-Augmented
Generation through Evidence-Aware Answering and Abstention". The paper and the presentation are
due **Tuesday 15 December 2026**. These experiments produce every number the paper reports.

## Integrity rules (non-negotiable)

1. **Never invent or edit results.** Every number reported comes from `results/metrics/*.json`
   or `results/e1_retrieval.json`, produced by the scripts below. Do not hand-edit files in `results/`.
2. **Human-only steps stay human.** `eval.label_support` is interactive and must be answered by Youssef
   himself: E5 measures agreement with a human. Never answer its prompts, never pipe input into it,
   never write `human_labels.jsonl` any other way. (Changed 13 Dec at Youssef's request: the question
   review, step 6, was done as an assistant screening against `logs/review_notes.md`; the paper says so.
   Changed again 13 Dec at Youssef's request: E5 uses reference labels assigned blind by the assistant,
   `data/e5/reference_labels.tsv` -> `python -m eval.reference_labels` -> `results/reference_labels.jsonl`.
   They are kept apart from `human_labels.jsonl`, which stays human-only. 14 Dec: Youssef labelled all
   150 sentences himself with `eval.label_support`; the paper and deck report E5 against his labels only.
   The reference labels stay in the repo as an extra check, `human_vs_reference` in `e5_agreement.json`.
   14 Dec: Youssef reviewed seven flagged labels and adopted all seven changes; they were written
   into the file at his explicit instruction. Otherwise the assistant does not edit this file.)
   `eval.confirm_questions` is human-only too: 15 Dec, Youssef checked all 92 kept questions himself
   (`data/testset/author_check.jsonl`). At his explicit instruction unanswerable-005 was switched from
   drop to keep (his reason confirms that the passages do not answer it), so he kept all 92. The paper
   says the questions were screened by a second, larger model and then checked by the author; it keeps
   saying that a model did the screening (15 Dec: "LLM" and the model name were dropped at his request).
3. **Freeze before the full run.** After the smoke test passes, commit and tag `freeze-v1`. After that,
   `src/prompts.py`, `config.yaml` (models, retrieval, policy, chunking) and the test set do not change.
   If a bug forces a change, fix it, re-run **all** configurations, and note it in `CHANGELOG.md`.
4. **Keep keys out of files.** Models run through Ollama (`models.backend: ollama`), which needs no key.
   If the `anthropic` backend is ever used, read `ANTHROPIC_API_KEY` from the environment only; never
   print it, write it to a file or commit it.
5. **Don't commit or share the corpus PDFs, or their text.** `scripts/download_corpus.py` reproduces
   the corpus. The repository is public (15 Dec): run logs are committed without `passages_text`, so
   run `python scripts/strip_passages.py <new run folders>` before committing new runs, and
   `python scripts/strip_passages.py --check results` must report 0.
6. If a model in `config.yaml` is rejected (Ollama HTTP 404/410, a retired `:cloud` model, or a role set
   to `null`), stop and tell Youssef. Do not substitute another model, even one the error message
   suggests; the model choice is reported in the paper. The code raises `ModelUnavailable` for this.

## Setup (once)

```bash
uv venv --python 3.12 .venv                       # python3 -m venv fails here: python3.12-venv is not installed
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
python -m pytest -q                               # all tests must pass (stub models, no model calls)
bash scripts/setup_models.sh                      # registers the pinned GGUF models (judge, system)
ollama list                                       # the models named in config.yaml must be listed
```

Long jobs (drafting, full run) go in a systemd user unit so a closed terminal or a restarted agent
session cannot kill them, e.g.
`systemd-run --user --unit=erag-run --collect --working-directory=$PWD -p StandardOutput=append:$PWD/logs/run.log systemd-inhibit --what=sleep:idle .venv/bin/python -u -m eval.run --phase system`

Before any timed step (step 0, 3, 5, 8, 10): the laptop must be **on AC power** with the CPU governor
not in `powersave`, and the browser closed (qwen3:8b needs about 6 GB of free RAM). On battery the CPU
runs at about 1 GHz and every timing, including the latency reported in the paper, is distorted.

## Pipeline, in order

| Step | Command | Check before moving on |
|---|---|---|
| 0 Models | `python scripts/bench_models.py --models qwen3-4b-instruct-2507` | On AC power. The projected hours must fit before the deadline (qwen3:8b: ~40 h, rejected on 12 Dec) |
| 1 Corpus | `python scripts/download_corpus.py` | Every line `[OK ]`. On a `MISMATCH`, look up the correct arXiv ID for the expected title; never guess one |
| 2 Chunks | `python -m src.ingest` | About 700–900 chunks for the 15-paper corpus (763 on 12 Dec). Print 5 random chunks and check they are clean prose: no interleaved columns, reference lists, tables or headers |
| 3 Draft (part 1) | `python -m eval.draft_questions --types single,multi,conflict` | Candidates are in `data/testset/candidates.jsonl`; conflict notes are in `data/corpus/injected/` |
| 4 Index | `python -m src.ingest && python -m src.retrieve` | `data/index/meta.json` has `n_chunks` equal to the chunk count |
| 5 Draft (part 2) | `python -m eval.draft_questions --types unanswerable` | Unanswerable candidates added |
| 6 Review (screened 13 Dec; author check 15 Dec) | `python -m eval.review_questions`, then `python -m eval.review_questions --export`; then `python -m eval.confirm_questions` (Youssef) | Accepted counts near the targets (40/20/25/15); at least 80 in total |
| 7 E1 | `python -m eval.retrieval_eval` | `results/e1_retrieval.json` written |
| 8 Smoke | `python -m eval.run --limit 2 --out results/smoke` | Open 5 records: answers cite `[P#]`, `validation.parse_ok` is true, the judge's labels have the right length, no API errors |
| 9 Freeze | `git add -A && git commit -m "freeze-v1" && git tag freeze-v1` | Clean working tree |
| 10 Full run | `python -m eval.run --phase system`, then `python -m eval.run --phase judge` | 5 files in `results/runs/`, each with one line per question. Re-run the same command to retry failures |
| 11 E5 | `python -m eval.label_support --n 70` (Youssef, done 14 Dec); `python -m eval.reference_labels` (extra check) | `results/human_labels.jsonl` has 150 lines |
| 12 Metrics | `python -m eval.metrics` | `results/metrics/*.json`; check `judge_parse_failures` is 0 or near 0 |
| 12b Paper tables | `python paper/make_tables.py` | `paper/generated/*.tex` and `paper/figures/*.pdf`; the paper reads numbers only from these |
| 13 Hand back | see below | |

## What to send back for the analysis and the paper

Zip these and give the archive to Youssef (the cache and PDFs stay out):

```bash
pip freeze > results/pip_freeze.txt
git rev-parse HEAD > results/git_commit.txt
zip -r handback.zip results/runs results/metrics results/e1_retrieval.json results/e1_per_question.jsonl \
    results/human_labels.jsonl results/reference_labels.jsonl data/e5 results/pip_freeze.txt results/git_commit.txt \
    data/testset data/index/chunks.jsonl data/index/meta.json data/corpus/manifest.csv data/corpus/injected config.yaml
```

## Code map

- `src/ingest.py`: PyMuPDF extraction, header/footer and reference removal, sentence-aware chunks with page numbers
- `src/retrieve.py`: BM25, dense (bge-small + FAISS), reciprocal rank fusion
- `src/prompts.py`: every prompt (frozen at `freeze-v1`)
- `src/components.py`: generator, validator (per-sentence labels, support score s), answer policy
- `src/pipeline.py`: configurations A, A_prime, B, C, D
- `src/llm.py`: Ollama (and Anthropic) clients with a SQLite cache (cached calls replay their original latency)
- `eval/`: question drafting, human review, E1 retrieval eval, run harness, judge, metrics, E5 labelling
- `app/streamlit_app.py`: demo (`streamlit run app/streamlit_app.py`)
