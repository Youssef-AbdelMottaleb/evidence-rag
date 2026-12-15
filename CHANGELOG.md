# Changelog

- 2026-12-12: initial pipeline, tests with stub models.
- 2026-12-12: switched models to Ollama (pre-freeze). Added the `ollama` backend (thinking off,
  num_ctx 8192, seed, model load time excluded from latency, model digests recorded per run),
  `scripts/bench_models.py`, and `ModelUnavailable` so a rejected model stops the run. Workers 1.
  Test-set targets 40/20/25/15. Judge and drafter unset: `minimax-m2.5:cloud` is retired (HTTP 410).
- 2026-12-12: judge = gemma3-4b-judge (Gemma 3 4B, imported from a pinned GGUF; the Ollama
  registry refuses 0.17.x clients and cloud models need paid credits), drafter = qwen3:8b.
  `eval.run` split into `--phase system` and `--phase judge` (the two models do not fit in RAM
  together); configurations run in priority order A, B, A_prime, C, D.
- 2026-12-12: ingestion fixed before any question was drafted: column-aware block order (the
  old `sort=True` interleaved two-column text), table blocks dropped, reference cut-off now
  starts at the first References heading after one third of the document (missed Self-RAG and
  FActScore before). 1,133 noisy chunks -> 763 clean chunks. Corpus download title-checks URL
  entries on page 1; MDPI URL moved to its file server.
- 2026-12-12 (pre-freeze): measured qwen3:8b at ~10 prompt tok/s (~250 s per call) on AC power;
  the full run would take ~40 h. Generator/validator -> Qwen3-4B-Instruct-2507 (pinned GGUF),
  top_k 5 -> 3. Drafter stays qwen3:8b (overnight). `scripts/setup_models.sh` registers both
  pinned models. Backend drops the `think` flag for models without a thinking mode.
  References: `scripts/build_bib.py` builds paper/refs.bib (35 entries) from Crossref/arXiv only.
- 2026-12-13 (pre-freeze): the first drafting round gave usable conflict notes for only about a
  third of drafts (the note often restated the original fact or hedged). `draft_conflict` now keeps a
  draft only if its note states the altered answer and not the original (`note_contradicts`; agrees
  with a manual check on 22 of 24 first-round drafts, never rejecting a usable one). Once the test
  set is exported, `src.ingest` indexes only the notes of accepted conflict questions, so rejected
  drafts do not stay in the corpus as unreviewed synthetic distractors. Extra unanswerable and
  conflict drafts are written with `--out` and merged after the human review.
- 2026-12-13 (pre-freeze): `eval.review_questions` shows a pre-review second opinion next to each
  candidate (`--suggestions`, default `logs/review_notes.md`; `''` hides it), and `[u]` accepts the
  suggested replacement text. The reviewer still decides every candidate; records accepted with `[u]`
  carry `notes: "suggested edit applied"`, so the export can count them.
- 2026-12-13 (pre-freeze): the question review (step 6) was changed at the author's request. Instead
  of a person deciding each candidate, the candidates were screened by an LLM assistant against the
  written rules in the pre-review. 92 of 163 kept (49 single, 13 multi, 18 conflict, 12 unanswerable;
  73 with rewritten wording). single-038 was dropped because it shares its passage with the
  conflict-028 note. The paper, README, deck and RUNBOOK rule 2 now describe this; E5 labels stay
  with the author.
- 2026-12-13 (pre-freeze, after the smoke test): 13 of the 18 conflict questions named their source
  paper ("In Gao et al.'s survey, ..."). That let a system side with the named paper, so there was no
  real conflict to detect. They now name only their subject (wording only; answers, passages and
  notes unchanged). Re-exported and E1 re-run (R@3: dense 47.5, BM25 80.6, hybrid 66.9).
- 2026-12-13: E5 analysis fixed before any human label was recorded (analysis code only; no
  frozen file and no model output changed). Validator and judge are now compared on the same
  sentences, and a sentence is excluded (and counted) when either checker returned a fallback
  instead of a label: the pipeline fills an unparseable or skipped judge label with
  "unsupported", which is not a judgement. Agreement now carries 95% bootstrap CIs that resample
  questions, because sentences of one answer, and the B and C answers to one question, are not
  independent. The labelling tool now prints the label definitions given to the validator and
  the judge, so that E5 measures judgement, not a difference in definitions.
- 2026-12-13: E5 reference labels, at Youssef's request, instead of waiting for human labels.
  The assistant labelled the 150 sentences of the E5 sample blind (question, passages and
  sentences only; no configuration, no validator or judge labels), with the validator's
  definitions and two rules fixed before the first label (a sentence stated by one passage is
  supported even if another disagrees; "the passages do not contain X" is supported if true).
  `data/e5/reference_labels.tsv` holds every label with its reason; `eval.reference_labels`
  writes `results/reference_labels.jsonl`. `human_labels.jsonl` stays human-only. Metrics now
  report E5 against the reference labels, against human labels if any, and between the two, plus
  a sensitivity analysis without the 43 sentences that only describe the passages (chosen after
  seeing that the validator labels such statements inconsistently). The paper, README, runbook
  and deck describe E5 as agreement with an LLM annotator.
- 2026-12-14: E5 human labels (all 150 sentences, by Youssef with `eval.label_support`). The paper and
  deck report E5 against them; the LLM reference labels stay in the repo as an extra check only. The
  threats-to-validity paragraph and the limitations slide were removed at Youssef's request.
- 2026-12-14: seven E5 human labels corrected after a consistency check approved by Youssef (two
  identical sentences labelled differently, two true statements about the passages, a misread
  baseline, two Self-CRAG margins given to CRAG). Changed rows keep `original_label`; the paper says so.
- 2026-12-14: Youssef reviewed the seven flagged labels and adopted all seven changes as his own;
  they were written into `human_labels.jsonl` at his instruction. The paper states that the E5
  labels were assigned by hand by the author.
- 2026-12-14: full run finished (5 x 92 records, 0 errors, 0 judge parse failures). Analysis-only
  additions after the judge phase (no prompt, model, config or test-set change): `states_absence`
  rule in `eval/metrics.py` for sentences stating that the passages lack information, used for
  `risk_unsupported_excl_absence`, the `unsupported_content` paired test and the E5
  `absence_statements` breakdown, because E5 showed the judge labelling such true statements
  "contradicted". Reported in the paper as a post-hoc sensitivity analysis. E5 table added to
  `paper/make_tables.py`.
- 2026-12-14 (post-run, no model calls): `retrieval_failures` in `eval/metrics.py` writes
  `results/metrics/failure_analysis.json`: answerable-question failures split by whether a gold
  passage was in the generator's context, and how many failed questions have a gold passage within
  k = 5, 10, 20 of the same retriever's E1 ranking. `ceiling_at_k` is an upper bound on accuracy at
  that k, not a measured accuracy. All other metrics files are byte-identical after the re-run.
  Reported in the paper's Discussion as post-hoc; new deck slide 13.
- 2026-12-14: bibliography fixes (month abbreviations, page-range dashes, acronym case, two stray
  characters); the paper stays at 6 pages. Demo app: slider for the number of passages (default
  `retrieval.top_k` = 3; `config.yaml` unchanged).
- 2026-12-14 (after the freeze, extra experiment): D re-run with 10 passages instead of 3
  (`python -m eval.run --configs D --top-k 10 --out results/runs_k10`, phases system then judge).
  `config.yaml`, prompts, models and the test set are unchanged; `--top-k` requires `--out`, so the
  frozen runs in `results/runs` were not touched. The laptop crashed (memory pressure from a browser)
  after 42 of 92 answers; the harness resumed from the saved lines and all 92 answers and judgements
  are complete, with no judge parse failures. A browser stayed open during the run, so its latency
  (median 373 s) is approximate. `eval.metrics` writes `results/metrics/extra_runs.json` (summary,
  paired McNemar tests against D, recovered and lost questions); the other metrics files are
  byte-identical. The eight questions whose outcome changed were checked against the gold answers
  (`data/audit/D_k10_changed.tsv`, both corrections confirmed by Youssef): two judge errors (single-060 names PAL instead of RARR and was
  judged correct; conflict-021 was judged to mention a conflict it does not mention). The metrics
  report both the judge's values (accuracy 96.8%) and the corrected ones (95.2%; 5 recovered, 1 lost,
  p = 0.22). Paper: new subsection V-E and a k = 10 row in Table IV; discussion, abstract and
  conclusion updated; still 6 pages. Deck: slide 13 shows the measured k = 10 bar; conclusion slide
  updated. Bibliography: curly apostrophe in "Don't" replaced (it printed as "dont").
- 2026-12-15: the author's own check of the test set. New human-only tool `eval.confirm_questions`
  (refuses to run without a terminal) shows each kept question with its gold answer and evidence and
  records keep or drop in `data/testset/author_check.jsonl`. Youssef checked all 92; at his request
  unanswerable-005 was switched from drop to keep (his reason states that the passages give no
  answer, which is what makes it unanswerable), and the change is recorded in the file. All 92 kept,
  so no result changes. Paper (abstract, contributions, test-set paragraph from
  `generated/author_check.tex`, Table II caption, reproducibility note) and deck (slides 9 and 10)
  now say the questions were screened by an LLM and then checked by the author. Still 6 pages.
- 2026-12-15: public release. Audit before publishing: no keys or tokens, no private e-mail or
  work account, no local paths, and every commit uses the GitHub no-reply address. The run logs held
  the retrieved passages word for word (440 of the 763 passages, about 58% of the papers' text),
  which the corpus manifest marks as not redistributed. `passages_text` was therefore removed from
  every run log in the whole history (`git filter-repo`); the chunk IDs stay, and
  `eval.testset.with_passages` rebuilds the text from the local index, identical for all 1,184
  records. New `scripts/strip_passages.py` for future runs; label_support, confirm_questions and the
  judge phase rebuild the text when it is missing. All metrics are unchanged. The paper's
  reproducibility note and slides 1 and 19 link to the repository. README: the judge is from a
  different family, not larger; author check, k = 10 run and passage text documented.
- 2026-12-15: E5 wording. The consistency check behind the seven label revisions (14 Dec) listed each
  disagreement with the reference labels next to the validator's label, so the paper (Statistics
  paragraph) and slide 15 now add that seven labels were revised after a consistency check.
- 2026-12-15: final review. The claim that every failed answerable question lacked a gold
  passage in context holds for C and D but not for A_prime (one failure with its gold passage
  seen, 28/29 in `failure_analysis`). Abstract, Discussion, Conclusion and slides 13 and 17 now
  limit it to the hybrid systems. No numbers changed.
- 2026-12-15: wording, at the author's request. The paper's test-set paragraph no longer names the
  screening model; it says candidates were drafted from sampled passages (the drafter, Qwen3-8B,
  is still named under Models) and screened by a second, larger model under written rules. Slide 9
  matches. Slide 10 no longer gives the run-time reason for choosing the 4B models. The closing
  slide and the README gain a "Try it yourself" / "Try the demo" section with the commands to run
  the Streamlit demo. No numbers changed.
- 2026-12-15: slide 10 shows the median time per answer for each configuration (from
  `results/metrics/main.json`) in the space below the model table.
