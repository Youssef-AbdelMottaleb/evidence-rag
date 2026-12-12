"""Generator, evidence validator and answer policy."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from . import prompts
from .ingest import Chunk
from .llm import LLM, parse_json_object
from .textutil import split_answer_sentences, strip_citations

LABELS = ("supported", "partially_supported", "unsupported", "contradicted")


def format_passages(chunks: list[Chunk]) -> tuple[str, dict[str, str]]:
    """Number passages P1..Pk and return the prompt text and the id map."""
    blocks, id_map = [], {}
    for i, c in enumerate(chunks, start=1):
        pid = f"P{i}"
        id_map[pid] = c.chunk_id
        pages = f"p. {c.page_start}" if c.page_start == c.page_end else f"pp. {c.page_start}-{c.page_end}"
        blocks.append(f"[{pid}] (source: {c.doc_id}, {pages})\n{c.text}")
    return "\n\n".join(blocks), id_map


def format_sentences(sentences: list[str]) -> str:
    return "\n".join(f"S{i}: {s}" for i, s in enumerate(sentences, start=1)) or "(empty response)"


# ------------------------------------------------------------------ generator

def generate(llm: LLM, model: str, question: str, passages_text: str, abstain_prompt: bool,
             max_tokens: int, temperature: float | None):
    system = prompts.GENERATOR_ABSTAIN if abstain_prompt else prompts.GENERATOR_BASE
    user = prompts.GENERATOR_USER.format(passages=passages_text, question=question)
    return llm.complete(model, system, user, max_tokens, temperature)


# ------------------------------------------------------------------ validator

@dataclass
class Validation:
    parse_ok: bool
    labels: list[str] = field(default_factory=list)   # one per answer sentence
    passages_conflict: bool = False
    conflict_explanation: str = ""
    support_score: float = 0.0                          # fraction of sentences "supported"
    overall: str = "unsupported"                        # supported|partially_supported|unsupported|conflicting
    n_missing_labels: int = 0
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _labels_from_json(obj: dict, n: int) -> tuple[list[str], int]:
    by_id = {}
    for item in obj.get("sentences", []):
        sid, label = str(item.get("id", "")), str(item.get("label", "")).strip().lower()
        if sid.startswith("S") and sid[1:].isdigit() and label in LABELS:
            by_id[int(sid[1:])] = label
    labels = [by_id.get(i, "unsupported") for i in range(1, n + 1)]  # missing -> conservative
    return labels, sum(1 for i in range(1, n + 1) if i not in by_id)


def summarise_labels(labels: list[str], conflict: bool) -> tuple[float, str]:
    if not labels:
        return 0.0, "unsupported"
    score = sum(lbl == "supported" for lbl in labels) / len(labels)
    if conflict:
        overall = "conflicting"
    elif score == 1.0:
        overall = "supported"
    elif score > 0 or "partially_supported" in labels:
        overall = "partially_supported"
    else:
        overall = "unsupported"
    return score, overall


def validate(llm: LLM, model: str, question: str, passages_text: str, sentences: list[str],
             max_tokens: int, temperature: float | None) -> Validation:
    user = prompts.VALIDATOR_USER.format(question=question, passages=passages_text,
                                         sentences=format_sentences(sentences))
    latency = in_tok = out_tok = 0
    for attempt in range(2):
        resp = llm.complete(model, prompts.VALIDATOR_SYSTEM,
                            user + (prompts.JSON_RETRY_SUFFIX if attempt else ""), max_tokens, temperature)
        latency += resp.latency_s
        in_tok += resp.input_tokens
        out_tok += resp.output_tokens
        try:
            obj = parse_json_object(resp.text)
        except (ValueError, TypeError):
            continue
        labels, missing = _labels_from_json(obj, len(sentences))
        conflict = bool(obj.get("passages_conflict", False))
        score, overall = summarise_labels(labels, conflict)
        return Validation(True, labels, conflict, str(obj.get("conflict_explanation", "")), score,
                          overall, missing, latency, in_tok, out_tok)
    return Validation(False, latency_s=latency, input_tokens=in_tok, output_tokens=out_tok)


# --------------------------------------------------------------------- policy

ABSTAIN_MESSAGE = "The documents do not contain enough evidence to answer this question."
QUALIFY_PREFIX = "Partial answer (some statements could not be verified against the documents):"
CONFLICT_PREFIX = "Warning: the retrieved passages contain conflicting information."


@dataclass
class Decision:
    action: str                 # answer | qualified | abstain | warn
    reason: str
    content_sentences: list[str]  # the answer sentences actually shown to the user
    shown_text: str               # what the user sees, including system messages


def decide(generation: str, validation: Validation | None, tau: float, tau_high: float) -> Decision:
    """Answer policy pi(q). `validation is None` means the configuration has no validator."""
    text = generation.strip()
    sentences = split_answer_sentences(text)
    if text.startswith(prompts.ABSTAIN_TOKEN) or not sentences:
        return Decision("abstain", "generator abstained" if text else "empty generation", [], ABSTAIN_MESSAGE)
    if text.startswith(prompts.CONFLICT_TOKEN):
        body = text[len(prompts.CONFLICT_TOKEN):].lstrip(" :")
        sents = split_answer_sentences(body)
        return Decision("warn", "generator flagged conflict", sents, f"{CONFLICT_PREFIX} {body}")
    if validation is None:
        return Decision("answer", "no validator", sentences, text)
    if not validation.parse_ok:
        return Decision("answer", "validator output unparseable (fail-open)", sentences, text)
    if validation.passages_conflict:
        note = validation.conflict_explanation or ""
        return Decision("warn", "validator flagged conflict", sentences, f"{CONFLICT_PREFIX} {note}\n{text}".strip())
    s = validation.support_score
    if s >= tau_high:
        return Decision("answer", f"s={s:.2f}>=tau_high", sentences, text)
    if s >= tau:
        kept = [sent for sent, lbl in zip(sentences, validation.labels) if lbl == "supported"]
        return Decision("qualified", f"tau<=s={s:.2f}<tau_high", kept, f"{QUALIFY_PREFIX} " + " ".join(kept))
    return Decision("abstain", f"s={s:.2f}<tau", [], ABSTAIN_MESSAGE)


def plain_sentences(sentences: list[str]) -> list[str]:
    return [strip_citations(s) for s in sentences]
