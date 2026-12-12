import json

from eval.judge import judge_response
from eval.metrics import derive, raw_view, summarise
from eval.run import run_one
from src.components import Validation, decide
from src.encoders import HashingEncoder
from src.ingest import ingest_corpus
from src.llm import LLM, LLMCache, parse_json_object, stub_backend
from src.pipeline import CONFIGS, Pipeline
from src.retrieve import RetrievalSuite

from .conftest import CHUNK_CFG

CFG = {
    "models": {"generator": "gen", "validator": "val", "judge": "judge", "drafter": "d",
               "max_tokens": 300, "temperature": 0.0},
    "retrieval": {"top_k": 3},
    "policy": {"tau": 0.5, "tau_high": 1.0},
    "eval": {"bootstrap_samples": 500, "seed": 1},
}

CALLS = {"gen": 0, "val": 0, "judge": 0}


def fake_model(model, system, user):
    CALLS[model] += 1
    if model == "gen":
        if "INSUFFICIENT_EVIDENCE" in system and "moon" in user.split("Question:")[-1]:
            return "INSUFFICIENT_EVIDENCE"
        return "BM25 uses the parameters k1 and b [P1]. BM25 was invented on the moon [P2]."
    if model == "val":
        return '```json\n{"sentences": [{"id": "S1", "label": "supported"}, {"id": "S2", "label": "unsupported"}], "passages_conflict": false}\n```'
    if model == "judge":
        n = user.count("\nS")
        labels = [{"id": f"S{i}", "label": "supported" if i == 1 else "unsupported"} for i in range(1, n + 1)]
        return json.dumps({"declines_to_answer": False, "correctness": "partially_correct",
                           "sentences": labels, "mentions_conflict": False, "rationale": "ok"})
    raise AssertionError(model)


def make(tmp_path, tiny_corpus):
    chunks = ingest_corpus(tiny_corpus / "pdfs", None, CHUNK_CFG)
    suite = RetrievalSuite(chunks, HashingEncoder(), None, rrf_k=60, candidate_k=10)
    llm = LLM(stub_backend(fake_model), LLMCache(tmp_path / "cache.sqlite"))
    return suite, llm


def test_policy_branches():
    v = lambda s, labels, conflict=False: Validation(True, labels, conflict, "", s, "x")  # noqa: E731
    two = "One fact [P1]. Two fact [P2]."
    assert decide("INSUFFICIENT_EVIDENCE", None, .5, 1).action == "abstain"
    assert decide("CONFLICTING_EVIDENCE: X [P1]. Y [P2].", None, .5, 1).action == "warn"
    assert decide(two, None, .5, 1).action == "answer"
    assert decide(two, v(1.0, ["supported"] * 2), .5, 1).action == "answer"
    q = decide(two, v(0.5, ["supported", "unsupported"]), .5, 1)
    assert q.action == "qualified" and q.content_sentences == ["One fact [P1]."]
    assert decide(two, v(0.0, ["unsupported"] * 2), .5, 1).action == "abstain"
    assert decide(two, v(1.0, ["supported"] * 2, conflict=True), .5, 1).action == "warn"
    assert decide(two, Validation(False), .5, 1).action == "answer"  # fail-open, counted later


def test_parse_json_object_handles_fences_and_braces_in_strings():
    assert parse_json_object('text {"a": "x}y", "b": {"c": 1}} tail') == {"a": "x}y", "b": {"c": 1}}


def test_five_configs_end_to_end(tmp_path, tiny_corpus):
    suite, llm = make(tmp_path, tiny_corpus)
    pipe = Pipeline(suite, llm, CFG)
    qs = [{"qid": "single-001", "type": "single", "question": "What parameters does BM25 use?",
           "gold_answer": "k1 and b", "gold_chunk_ids": []},
          {"qid": "unanswerable-001", "type": "unanswerable", "question": "Was BM25 invented on the moon?",
           "gold_answer": "", "gold_chunk_ids": []}]
    recs = {name: [run_one(pipe, llm, CFG, q, cfg) for q in qs] for name, cfg in CONFIGS.items()}

    # A and B send identical generation requests -> identical raw answers (cache)
    assert recs["A"][0]["generation"] == recs["B"][0]["generation"]
    assert recs["B"][0]["generation_cached"] is True
    # validator halves the support score -> qualified answer showing only the supported sentence
    assert recs["B"][0]["decision"] == "qualified"
    assert len(recs["B"][0]["shown_sentences"]) == 1
    assert recs["A"][0]["decision"] == "answer"
    # A' abstains on the "moon" question through the prompt instruction
    assert recs["A_prime"][1]["decision"] == "abstain"
    assert recs["A_prime"][1]["judge_shown"]["declines_to_answer"] is True

    rows_a = [derive(r) for r in recs["A"]]
    rows_b = [derive(r) for r in recs["B"]]
    assert rows_a[0]["unsupported"] and not rows_b[0]["unsupported"]
    assert rows_a[1]["error"]                       # answering an unanswerable question is an error
    m = summarise(rows_b, CFG["eval"])
    assert m["coverage"]["mean"] == 1.0 and m["risk_unsupported"]["mean"] == 0.0
    assert m["decisions"]["qualified"] == 2
    rv = raw_view(recs["B"][0])
    assert rv["score"] == 0.5 and rv["unsupported"] is True


def test_judge_skips_empty_response(tmp_path, tiny_corpus):
    _, llm = make(tmp_path, tiny_corpus)
    before = CALLS["judge"]
    j = judge_response(llm, CFG, {"question": "q", "type": "single", "gold_answer": "a"}, "", [])
    assert j["declines_to_answer"] and CALLS["judge"] == before
