# Evidence-aware RAG: evidence checking and abstention for document QA

Code and data for the CSCE 5261 (Advanced AI, AUC, Fall 2026) project *Improving the Reliability
of Retrieval-Augmented Generation through Evidence-Aware Answering and Abstention* by Youssef
Abdel Mottaleb. The paper is [`paper/main.pdf`](paper/main.pdf); its LaTeX source is in `paper/`.

A retrieval-augmented question-answering system over PDF documents. A post-hoc **evidence
validator** labels every sentence of a generated answer as supported, partially supported,
unsupported or contradicted by the retrieved passages. An **answer policy** then answers, keeps
only the supported sentences, abstains, or warns about conflicting evidence. Five configurations
isolate what hybrid retrieval and the validator each contribute:

| Config | Retrieval | Abstention mechanism |
|---|---|---|
| A | dense (vector) | none |
| A_prime | dense | prompt instruction only (control) |
| B | dense | validator + policy |
| C | hybrid (BM25 + dense, reciprocal rank fusion) | validator + policy |
| D | hybrid | none |

## Research questions

- **RQ1**: Does hybrid retrieval find gold evidence more often than dense retrieval? (E1: Recall@k, MRR)
- **RQ2**: Do evidence checking and abstention reduce unsupported answers versus baseline RAG and versus a prompt-only instruction? (E2)
- **RQ3**: How well does the system separate answerable from unanswerable or conflicting questions? (E3)
- **RQ4**: What do these mechanisms cost in coverage, correctness and latency? (E4: risk–coverage curves, AURC, latency)
- **Validity**: How accurate are the validator and the judge against human labels? (E5: Cohen's κ on 150 answer sentences, `results/human_labels.jsonl`)

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q
ollama list        # models run locally through Ollama; see config.yaml (models section)
```

Then follow the step table in [`RUNBOOK.md`](RUNBOOK.md), from corpus download to metrics.

## Try the demo

Everything runs locally through [Ollama](https://ollama.com) on a CPU; no API key is needed.

```bash
git clone https://github.com/Youssef-AbdelMottaleb/evidence-rag && cd evidence-rag
pip install -r requirements.txt
bash scripts/setup_models.sh                      # downloads and registers the pinned Qwen3-4B and Gemma 3 4B models
python scripts/download_corpus.py                 # the 15 open-access papers, each checked against its title
python -m src.ingest && python -m src.retrieve    # passages and the BM25 + dense index
streamlit run app/streamlit_app.py
```

Ask a question about the corpus, or upload your own PDF. The demo shows the answer, the passages it
cites, the validator's label for every sentence, and whether the system answers, qualifies,
abstains or warns about conflicting evidence. The sidebar switches between the five configurations
and sets the abstention threshold and the number of passages.

## Method details

- **Chunking:** about 220 words (~300 tokens), 40-word overlap, sentence boundaries, page numbers kept; reference lists removed.
- **Retrieval:** BM25 (k1 = 1.5, b = 0.75); `BAAI/bge-small-en-v1.5` embeddings with exact cosine search; RRF with k = 60 over the top 50 of each list; top 3 passages go to the generator.
- **Models (local, Ollama, CPU):** generator and validator Qwen3-4B-Instruct-2507; judge Gemma 3 4B (a different family); question drafter qwen3:8b. Weights pinned by SHA-256 in `scripts/setup_models.sh`.
- **Generation:** cites passages per sentence (`[P2]`); temperature 0.
- **Validation:** one LLM call; support score *s* = share of sentences labelled *supported*.
- **Policy:** abstain if *s* < τ (0.5); keep supported sentences only if τ ≤ *s* < 1; answer if *s* = 1; warn if the passages conflict.
- **Evaluation:** a judge from a different model family labels the sentences shown to the user and grades correctness against the reference answers. Bootstrap 95% CIs, exact McNemar tests on paired outcomes, risk–coverage curves with AURC.

## Test set

LLM-drafted candidates over four question types (single-passage, multi-passage, unanswerable,
conflicting), each screened against its evidence under written rules and accepted, edited or
rejected (`eval/review_questions.py`; decisions and reasons are kept in each record's `notes`). The
author then checked all 92 kept questions himself and kept every one (`eval/confirm_questions.py`,
`data/testset/author_check.jsonl`). The
conflict subset uses short **synthetic counterfactual notes** (`data/corpus/injected/`) that
contradict one fact in a real paper. They exist only to test conflict handling, live only in the
local index, and must never be presented as statements about the real papers.

## Results

Every number in the paper is computed by `python -m eval.metrics` (`results/metrics/*.json`) and
`python paper/make_tables.py` from the logs in `results/`. An extra run after the freeze, D with 10
passages instead of 3, is in `results/runs_k10/` and `results/metrics/extra_runs.json`; the judge
errors found there are listed in `data/audit/D_k10_changed.tsv`.

## Reproducibility

All model calls are cached locally in `results/cache/llm_cache.sqlite` (not in the repository),
keyed by the exact request.
Model IDs, retrieval and policy settings are in `config.yaml` and copied to
`results/runs/run_config.json` for every run. The corpus is listed in `data/corpus/manifest.csv`
and re-downloaded by `scripts/download_corpus.py`; the PDFs themselves are not redistributed.
For the same reason the released run logs leave out the retrieved passage text
(`scripts/strip_passages.py`): each record keeps the chunk IDs, and after
`python scripts/download_corpus.py && python -m src.ingest` the tools rebuild the identical text
(`eval.testset.with_passages`).

## License

[MIT](LICENSE). The 15 papers of the corpus are not part of this repository and stay under their
authors' licences; short quotations from them in the test set and the logged answers are included
for research and are credited to their sources in `data/corpus/manifest.csv`.
