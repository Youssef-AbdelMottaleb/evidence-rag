"""Deterministic text helpers shared by ingestion, retrieval, validation and judging.

Sentence splitting matters twice: chunks are built from sentences, and answers are split
into sentences that the validator and the judge label one by one. Both must use this
same function so that they label exactly the same units.
"""
from __future__ import annotations

import re

_ABBREVIATIONS = [
    "e.g.", "i.e.", "et al.", "etc.", "vs.", "cf.", "Fig.", "Figs.", "Eq.", "Eqs.",
    "Sec.", "Tab.", "No.", "Dr.", "Prof.", "Mr.", "Ms.", "approx.", "resp.", "Ref.", "Refs.",
]
_PLACEHOLDER = "\u0000"
_SENT_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
_CITATION = re.compile(r"\s*(\[(?:P\d+)(?:\s*,\s*P\d+)*\])+")

STOPWORDS = frozenset(
    """a an and are as at be been being but by can could did do does for from had has have
    how i if in into is it its of on or our so such than that the their them then there these
    they this those to was we were what when where which while who whom why will with would
    you your not no nor also may might must shall should""".split()
)


def normalise_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences, protecting common abbreviations and decimals."""
    text = normalise_whitespace(text)
    if not text:
        return []
    protected = text
    for abbr in _ABBREVIATIONS:
        protected = protected.replace(abbr, abbr.replace(".", _PLACEHOLDER))
    parts = _SENT_BOUNDARY.split(protected)
    sentences = [p.replace(_PLACEHOLDER, ".").strip() for p in parts]
    return [s for s in sentences if s]


def split_answer_sentences(answer: str) -> list[str]:
    """Split a generated answer into claim units (sentences).

    Citation brackets such as "[P1][P3]" that follow a sentence stay attached to it.
    """
    answer = answer.strip()
    if not answer:
        return []
    # Treat bullet/numbered lines as separate sentences too.
    lines = [ln.strip(" -*\t") for ln in answer.splitlines() if ln.strip(" -*\t")]
    out: list[str] = []
    for line in lines:
        line = re.sub(r"^\d+[.)]\s+", "", line)
        out.extend(split_sentences(line))
    # Re-attach a citation-only fragment to the previous sentence.
    merged: list[str] = []
    for s in out:
        if merged and re.fullmatch(r"(\[P\d+\]\s*)+", s):
            merged[-1] = f"{merged[-1]} {s}"
        else:
            merged.append(s)
    return merged


def strip_citations(sentence: str) -> str:
    return normalise_whitespace(_CITATION.sub("", sentence))


def cited_passages(sentence: str) -> list[str]:
    return re.findall(r"P\d+", " ".join(re.findall(r"\[[^\]]*\]", sentence)))


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens for BM25, stopwords removed, hyphenated words kept whole."""
    tokens = re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


def word_count(text: str) -> int:
    return len(text.split())
