# Evidence-aware RAG: evidence checking and abstention for document QA

Code and data for the CSCE 5261 (Advanced AI, AUC, Fall 2026) project *Improving the Reliability
of Retrieval-Augmented Generation through Evidence-Aware Answering and Abstention* by Youssef
Abdel Mottaleb.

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
- **Validity**: How accurate are the validator and the judge against blind reference labels? (E5: Cohen's κ; reference labels from a larger LLM, `data/e5/reference_labels.tsv`)

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q
ollama list        # models run locally through Ollama; see config.yaml (models section)
```

Then follow the step table in [`RUNBOOK.md`](RUNBOOK.md), from corpus download to metrics.

## Method details

- **Chunking:** about 220 words (~300 tokens), 40-word overlap, sentence boundaries, page numbers kept; reference lists removed.
- **Retrieval:** BM25 (k1 = 1.5, b = 0.75); `BAAI/bge-small-en-v1.5` embeddings with exact cosine search; RRF with k = 60 over the top 50 of each list; top 3 passages go to the generator.
- **Models (local, Ollama, CPU):** generator and validator Qwen3-4B-Instruct-2507; judge Gemma 3 4B (a different family); question drafter qwen3:8b. Weights pinned by SHA-256 in `scripts/setup_models.sh`.
- **Generation:** cites passages per sentence (`[P2]`); temperature 0.
- **Validation:** one LLM call; support score *s* = share of sentences labelled *supported*.
- **Policy:** abstain if *s* < τ (0.5); keep supported sentences only if τ ≤ *s* < 1; answer if *s* = 1; warn if the passages conflict.
- **Evaluation:** a separate, larger judge model labels the sentences shown to the user and grades correctness against the reference answers. Bootstrap 95% CIs, exact McNemar tests on paired outcomes, risk–coverage curves with AURC.

## Test set

LLM-drafted candidates over four question types (single-passage, multi-passage, unanswerable,
conflicting), each screened against its evidence under written rules and accepted, edited or
rejected (`eval/review_questions.py`; decisions and reasons are kept in each record's `notes`). The
conflict subset uses short **synthetic counterfactual notes** (`data/corpus/injected/`) that
contradict one fact in a real paper. They exist only to test conflict handling, live only in the
local index, and must never be presented as statements about the real papers.

## Reproducibility

All model calls are cached in `results/cache/llm_cache.sqlite`, keyed by the exact request.
Model IDs, retrieval and policy settings are in `config.yaml` and copied to
`results/runs/run_config.json` for every run. The corpus is listed in `data/corpus/manifest.csv`
and re-downloaded by `scripts/download_corpus.py`; the PDFs themselves are not redistributed.
