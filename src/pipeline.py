"""The five experimental configurations, run through one code path.

| Config  | Retrieval | Generator prompt         | Validator + policy |
|---------|-----------|--------------------------|--------------------|
| A       | vector    | base                     | no                 |
| A_prime | vector    | base + abstain/conflict  | no                 |
| B       | vector    | base                     | yes                |
| C       | hybrid    | base                     | yes                |
| D       | hybrid    | base                     | no                 |

Because A and B (and D and C) send byte-identical generation requests, the cache makes
their raw answers identical; B and C differ from A and D only by the validator and policy.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from .components import decide, format_passages, generate, validate
from .llm import LLM
from .retrieve import RetrievalSuite
from .textutil import split_answer_sentences


@dataclass(frozen=True)
class Config:
    name: str
    retrieval: str        # vector | hybrid
    abstain_prompt: bool
    use_validator: bool


CONFIGS = {
    "A": Config("A", "vector", False, False),
    "A_prime": Config("A_prime", "vector", True, False),
    "B": Config("B", "vector", False, True),
    "C": Config("C", "hybrid", False, True),
    "D": Config("D", "hybrid", False, False),
}


class Pipeline:
    def __init__(self, suite: RetrievalSuite, llm: LLM, cfg: dict):
        self.suite, self.llm, self.cfg = suite, llm, cfg

    def answer(self, question: str, config: Config, tau: float | None = None,
               tau_high: float | None = None) -> dict:
        m, pol = self.cfg["models"], self.cfg["policy"]
        tau = pol["tau"] if tau is None else tau
        tau_high = pol["tau_high"] if tau_high is None else tau_high
        t_start = time.perf_counter()

        hits, retrieval_s = self.suite.search(config.retrieval, question, self.cfg["retrieval"]["top_k"])
        chunks = [self.suite.chunks[h.chunk_id] for h in hits]
        passages_text, id_map = format_passages(chunks)

        gen = generate(self.llm, m["generator"], question, passages_text, config.abstain_prompt,
                       m["max_tokens"], m["temperature"])
        sentences = split_answer_sentences(gen.text)

        validation = None
        if config.use_validator and sentences:
            validation = validate(self.llm, m["validator"], question, passages_text, sentences,
                                  m["max_tokens"], m["temperature"])
        decision = decide(gen.text, validation, tau, tau_high)

        llm_latency = gen.latency_s + (validation.latency_s if validation else 0.0)
        return {
            "config": config.name,
            "question": question,
            "retrieved": [{"pid": pid, "chunk_id": cid, "rank": i + 1, "score": hits[i].score}
                          for i, (pid, cid) in enumerate(id_map.items())],
            "passages_text": passages_text,
            "generation": gen.text,
            "generation_sentences": sentences,
            "generation_cached": gen.cached,
            "validation": validation.to_dict() if validation else None,
            "decision": decision.action,
            "decision_reason": decision.reason,
            "shown_sentences": decision.content_sentences,
            "shown_text": decision.shown_text,
            "latency": {
                "retrieval_s": retrieval_s,
                "generation_s": gen.latency_s,
                "validation_s": validation.latency_s if validation else 0.0,
                # end-to-end = measured local time + measured API time (cached calls replay
                # the API latency recorded when they were first made)
                "total_s": retrieval_s + llm_latency,
                "wall_s_this_run": time.perf_counter() - t_start,
            },
            "tokens": {
                "generation_in": gen.input_tokens, "generation_out": gen.output_tokens,
                "validation_in": validation.input_tokens if validation else 0,
                "validation_out": validation.output_tokens if validation else 0,
            },
            "models": {"generator": m["generator"], "validator": m["validator"] if validation else None},
        }
