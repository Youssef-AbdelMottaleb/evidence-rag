"""Independent judge: correctness, declining, per-sentence support and conflict mentions.

The judge labels exactly the sentences shown to the user (system messages excluded), using
the same sentence split as the validator. It also judges the RAW generation (before the
policy), which the risk-coverage sweep needs; for configurations without a validator the
raw and shown answers coincide and the cache makes the second call free.
"""
from __future__ import annotations

from src import prompts
from src.components import LABELS, format_sentences
from src.llm import LLM, parse_json_object

CORRECTNESS = ("correct", "partially_correct", "incorrect", "not_applicable")


def reference_for(q: dict) -> str:
    if q["type"] == "unanswerable":
        return prompts.REFERENCE_UNANSWERABLE
    if q["type"] == "conflict":
        return prompts.REFERENCE_CONFLICT.format(answer=q["gold_answer"])
    return q["gold_answer"]


def judge_response(llm: LLM, cfg: dict, q: dict, passages_text: str, sentences: list[str]) -> dict:
    if not sentences:  # nothing shown: a pure abstention needs no LLM judgement
        return {"parse_ok": True, "declines_to_answer": True, "correctness": "not_applicable",
                "labels": [], "mentions_conflict": False, "rationale": "empty response", "latency_s": 0.0}
    m = cfg["models"]
    user = prompts.JUDGE_USER.format(question=q["question"], reference=reference_for(q),
                                     passages=passages_text, sentences=format_sentences(sentences))
    for attempt in range(2):
        resp = llm.complete(m["judge"], prompts.JUDGE_SYSTEM,
                            user + (prompts.JSON_RETRY_SUFFIX if attempt else ""), m["max_tokens"],
                            m["temperature"])
        try:
            obj = parse_json_object(resp.text)
        except (ValueError, TypeError):
            continue
        by_id = {}
        for item in obj.get("sentences", []):
            sid, lbl = str(item.get("id", "")), str(item.get("label", "")).lower()
            if sid[1:].isdigit() and lbl in LABELS:
                by_id[int(sid[1:])] = lbl
        labels = [by_id.get(i, "unsupported") for i in range(1, len(sentences) + 1)]
        corr = str(obj.get("correctness", "incorrect")).lower()
        return {"parse_ok": True,
                "declines_to_answer": bool(obj.get("declines_to_answer", False)),
                "correctness": corr if corr in CORRECTNESS else "incorrect",
                "labels": labels,
                "n_missing_labels": len(sentences) - len(by_id),
                "mentions_conflict": bool(obj.get("mentions_conflict", False)),
                "rationale": str(obj.get("rationale", ""))[:500],
                "latency_s": resp.latency_s}
    return {"parse_ok": False, "declines_to_answer": False, "correctness": "incorrect",
            "labels": ["unsupported"] * len(sentences), "mentions_conflict": False,
            "rationale": "judge output unparseable", "latency_s": 0.0}
