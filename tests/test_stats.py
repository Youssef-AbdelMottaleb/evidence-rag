import json
import math

from eval.retrieval_eval import per_question_scores
from eval.stats import bootstrap_ci, cohen_kappa, mcnemar_exact, paired_bootstrap_diff, risk_coverage


def test_bootstrap_ci_contains_mean():
    m, lo, hi = bootstrap_ci([0, 1] * 50, n_samples=2000)
    assert m == 0.5 and lo < 0.5 < hi and hi - lo < 0.25


def test_paired_diff_detects_shift():
    d, lo, hi, p = paired_bootstrap_diff([0] * 60, [1] * 30 + [0] * 30, n_samples=2000)
    assert d == 0.5 and lo > 0 and p < 0.01


def test_mcnemar_counts_discordant_pairs():
    r = mcnemar_exact([True, True, False, False], [False, True, False, True])
    assert r["only_first"] == 1 and r["only_second"] == 1 and r["p_value"] == 1.0


def test_kappa_perfect_and_chance():
    assert cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert abs(cohen_kappa(list("abab"), list("aabb"))) < 1e-9


def test_risk_coverage_handles_ties_and_aurc():
    rc = risk_coverage([1.0, 1.0, 0.5, 0.0], [False, True, False, True])
    assert rc["coverage"] == [1.0, 0.75, 0.5]
    assert rc["risk"] == [0.5, 1 / 3, 0.5]
    # AURC = 0.5*0.5 + (1/3)*0.25 + 0.5*0.25
    assert math.isclose(rc["aurc"], 0.25 + 1 / 12 + 0.125)


def test_retrieval_scores():
    s = per_question_scores(["a", "b", "c", "d"], {"b", "z"})
    assert s["recall@1"] == 0 and s["recall@3"] == 0.5 and s["all@20"] == 0 and s["mrr"] == 0.5


def _e5_rec(config, qid, val_labels, judge_labels, judge_ok=True, missing=0):
    return {"config": config, "qid": qid, "type": "single",
            "validation": {"parse_ok": True, "labels": val_labels},
            "judge_raw": {"parse_ok": judge_ok, "labels": judge_labels, "n_missing_labels": missing}}


def test_e5_excludes_fallback_labels_and_reports_cluster_cis(tmp_path):
    from eval.metrics import e5_agreement, e5_items
    S, U = "supported", "unsupported"
    runs = {"B": [_e5_rec("B", "q1", [S, U], [S, U]),
                  _e5_rec("B", "q2", [S, S], [U, U], judge_ok=False),      # judge fallback: excluded
                  _e5_rec("B", "q3", [S, U], [S, U], missing=1)],          # judge skipped a sentence: excluded
            "C": [_e5_rec("C", "q1", [S, S], [S, U]),
                  _e5_rec("C", "q4", [U], [U])]}
    labels = [{"config": c, "qid": q, "sentence_index": i, "label": lab} for c, q, i, lab in
              [("B", "q1", 0, S), ("B", "q1", 1, U), ("B", "q2", 0, S), ("B", "q3", 0, S),
               ("C", "q1", 0, S), ("C", "q1", 1, U), ("C", "q4", 0, U), ("C", "q9", 0, S)]]
    items, excluded = e5_items(labels, runs)
    assert len(items) == 5
    assert excluded == {"no_record": 1, "validator_unparsed": 0, "judge_unparsed_or_incomplete": 2}
    assert {it["cluster"] for it in items} == {"q1", "q4"}

    (tmp_path / "human_labels.jsonl").write_text("\n".join(json.dumps(x) for x in labels))
    out = e5_agreement({"paths": {"results_dir": str(tmp_path)}}, runs, {"seed": 1, "bootstrap_samples": 200})
    assert out["n_sentences"] == 5 and out["n_answers"] == 3
    assert out["judge"]["accuracy_binary"]["mean"] == 1.0
    assert out["validator"]["accuracy_binary"]["mean"] == 0.8          # misses C/q1 sentence 2
    assert out["validator"]["detect_recall"]["mean"] == 2 / 3
    lo, hi = out["validator"]["accuracy_binary"]["ci95"]
    assert lo <= 0.8 <= hi


def test_reference_labels_map_items_to_sample_and_reject_gaps():
    import pytest

    from eval.reference_labels import build
    sample = [{"config": "B", "qid": "q1", "generation_sentences": ["a.", "b."]},
              {"config": "C", "qid": "q2", "generation_sentences": ["c."]}]
    rows = [{"item": "1", "sentence": "1", "label": "supported", "reason": ""},
            {"item": "1", "sentence": "2", "label": "unsupported", "reason": "x"},
            {"item": "2", "sentence": "1", "label": "contradicted", "reason": "y"}]
    out = build(sample, rows)
    assert [(o["config"], o["qid"], o["sentence_index"], o["label"]) for o in out] == [
        ("B", "q1", 0, "supported"), ("B", "q1", 1, "unsupported"), ("C", "q2", 0, "contradicted")]
    with pytest.raises(ValueError):
        build(sample, rows[:2])                                   # a sentence left unlabelled
    with pytest.raises(ValueError):
        build(sample, rows + [rows[0]])                           # labelled twice
    with pytest.raises(ValueError):
        build(sample, [dict(rows[0], label="maybe")] + rows[1:])  # unknown label


def test_states_absence_flags_statements_about_missing_information():
    from eval.metrics import states_absence
    assert states_absence("The provided passages do not mention the exact value. [P1][P2]")
    assert states_absence("[P2][P3] discuss SELF-RAG but not Selfmem.")
    assert states_absence("Therefore, no information is available to answer the question [P1].")
    assert not states_absence("DPR is not slower than BM25 on GPUs [P1].")
    assert not states_absence("The passages report an AUC-PR of 83.21 [P2].")
