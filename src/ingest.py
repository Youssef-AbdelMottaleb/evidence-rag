"""PDF extraction, cleaning and sentence-aware chunking with page metadata.

Run:  python -m src.ingest            (writes data/index/chunks.jsonl)
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import load_config
from .textutil import normalise_whitespace, split_sentences, word_count


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    page_start: int  # 1-based
    page_end: int
    text: str
    n_words: int
    injected: bool = False


# ---------------------------------------------------------------- extraction

_CITE_TOKEN = re.compile(r"^\[\d+(?:[,–-]\s*\d+)*\][.,;]?$")


def is_prose(text: str, max_nonprose: float = 0.4) -> bool:
    """False for table-like blocks: mostly numbers, symbols or bracketed citation numbers."""
    tokens = text.split()
    if len(tokens) < 8:
        return True  # short blocks (headings, single lines) are kept; sentence packing handles them
    nonprose = sum(1 for t in tokens if _CITE_TOKEN.match(t) or sum(ch.isalpha() for ch in t) < 2)
    return nonprose / len(tokens) <= max_nonprose


def order_blocks(blocks: list[tuple[float, float, float, float, str]], width: float) -> list[str]:
    """Column-aware reading order for text blocks (x0, y0, x1, y1, text).

    A block crossing the vertical midline is full-width (title, abstract, wide figure caption) and
    separates bands; within a band the left column is read top to bottom, then the right column.
    Single-column pages degenerate to plain top-to-bottom order.
    """
    mid, tol = width / 2, width * 0.03
    out: list[str] = []
    band: list[tuple[float, float, float, float, str]] = []

    def flush() -> None:
        left = sorted((b for b in band if b[0] < mid - tol), key=lambda b: (b[1], b[0]))
        right = sorted((b for b in band if b[0] >= mid - tol), key=lambda b: (b[1], b[0]))
        out.extend(b[4] for b in left + right)
        band.clear()

    for b in sorted(blocks, key=lambda b: (b[1], b[0])):
        full_width = b[0] < mid - tol and b[2] > mid + tol
        if full_width:
            flush()
            out.append(b[4])
        else:
            band.append(b)
    flush()
    return out


def extract_pages(pdf_path: str | Path) -> list[str]:
    """Text of each page in reading order, with table-like blocks removed.

    `get_text(sort=True)` sorts lines by height only, which interleaves the two columns of a
    two-column paper; reading blocks column by column avoids that.
    """
    import pymupdf  # imported lazily so tests of other modules do not need it

    pages = []
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            blocks = [(b[0], b[1], b[2], b[3], b[4]) for b in page.get_text("blocks")
                      if b[6] == 0 and b[4].strip()]
            ordered = order_blocks(blocks, page.rect.width)
            pages.append("\n".join(t.strip() for t in ordered if is_prose(t)))
    return pages


def _line_key(line: str) -> str:
    """Normalise a line for header/footer detection (page numbers removed)."""
    return re.sub(r"\d+", "#", line.strip().lower())


def strip_repeated_lines(pages: list[str], min_fraction: float = 0.5) -> list[str]:
    """Remove short lines (running headers, footers, page numbers) repeated on many pages."""
    if len(pages) < 4:
        return pages
    counts: Counter[str] = Counter()
    for page in pages:
        counts.update({_line_key(ln) for ln in page.splitlines() if 0 < len(ln.strip()) < 100})
    repeated = {k for k, c in counts.items() if c >= min_fraction * len(pages)}
    repeated.add("#")  # bare page numbers
    return ["\n".join(ln for ln in page.splitlines() if _line_key(ln) not in repeated)
            for page in pages]


_REF_HEADING = re.compile(r"^\s*(?:\d+\.?\s*)?(references|bibliography|reference list)\s*$",
                          re.IGNORECASE | re.MULTILINE)


def truncate_references(pages: list[str]) -> list[str]:
    """Drop everything from the first References heading after the first third of the document.

    Searching only the second half missed papers with long appendices (Self-RAG, FActScore),
    whose references start before the middle. Appendices after the references are dropped too;
    this is a documented limitation.
    """
    for idx in range(len(pages) // 3, len(pages)):
        match = _REF_HEADING.search(pages[idx])
        if match:
            return pages[:idx] + [pages[idx][:match.start()]]
    return pages


def clean_page(text: str) -> str:
    text = text.replace("­", "")                      # soft hyphens
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)           # re-join hyphenated line breaks
    text = re.sub(r"[‐‑]", "-", text)
    text = re.sub(r"ﬁ", "fi", text)
    text = re.sub(r"ﬂ", "fl", text)
    return normalise_whitespace(text)


# ------------------------------------------------------------------ chunking

def chunk_document(doc_id: str, pages: list[str], target_words: int, overlap_words: int,
                   min_words: int, injected: bool = False) -> list[Chunk]:
    """Greedy sentence packing: ~target_words per chunk, ~overlap_words carried over."""
    sents: list[tuple[int, str]] = []
    for page_no, page in enumerate(pages, start=1):
        sents.extend((page_no, s) for s in split_sentences(page))
    if not sents:
        return []

    wc = [word_count(s) for _, s in sents]
    spans: list[list[int]] = []  # [start, end) sentence indices
    i, n_sents = 0, len(sents)
    while i < n_sents:
        j, words = i, 0
        while j < n_sents and words < target_words:
            words += wc[j]
            j += 1
        if spans and words < min_words and j >= n_sents:
            spans[-1][1] = j          # short tail: merge into the previous chunk
            break
        spans.append([i, j])
        if j >= n_sents:
            break
        k, carried = j, 0             # step back to carry ~overlap_words, always progressing
        while k > i + 1 and carried < overlap_words:
            k -= 1
            carried += wc[k]
        i = k

    chunks = []
    for i, (a, b) in enumerate(spans):
        group = sents[a:b]
        text = " ".join(s for _, s in group)
        p0, p1 = group[0][0], group[-1][0]
        chunks.append(Chunk(chunk_id=f"{doc_id}:p{p0}:{i:04d}", doc_id=doc_id, page_start=p0,
                            page_end=p1, text=text, n_words=word_count(text), injected=injected))
    return chunks


def ingest_pdf(pdf_path: Path, chunk_cfg: dict) -> list[Chunk]:
    pages = strip_repeated_lines(extract_pages(pdf_path))
    if chunk_cfg.get("drop_references", True):
        pages = truncate_references(pages)
    pages = [clean_page(p) for p in pages]
    return chunk_document(pdf_path.stem, pages, chunk_cfg["target_words"],
                          chunk_cfg["overlap_words"], chunk_cfg["min_words"])


def ingest_text(txt_path: Path, chunk_cfg: dict) -> list[Chunk]:
    text = clean_page(txt_path.read_text(encoding="utf-8"))
    return chunk_document(txt_path.stem, [text], chunk_cfg["target_words"],
                          chunk_cfg["overlap_words"], chunk_cfg["min_words"], injected=True)


def ingest_corpus(corpus_dir: str | Path, injected_dir: str | Path | None,
                  chunk_cfg: dict, keep_injected: set[str] | None = None) -> list[Chunk]:
    """keep_injected: if given, only these injected notes (by file stem) are indexed."""
    chunks: list[Chunk] = []
    for pdf in sorted(Path(corpus_dir).glob("*.pdf")):
        chunks.extend(ingest_pdf(pdf, chunk_cfg))
    if injected_dir and Path(injected_dir).exists():
        for txt in sorted(Path(injected_dir).glob("*.txt")):
            if keep_injected is None or txt.stem in keep_injected:
                chunks.extend(ingest_text(txt, chunk_cfg))
    ids = [c.chunk_id for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate chunk ids: two documents share a file stem")
    return chunks


def save_chunks(chunks: list[Chunk], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: str | Path) -> list[Chunk]:
    with open(path, encoding="utf-8") as fh:
        return [Chunk(**json.loads(line)) for line in fh if line.strip()]


def accepted_conflict_docs(testset_path: str | Path) -> set[str] | None:
    """Injected notes that belong to an accepted conflict question. Before the test set is exported
    (no file yet) every note is kept, so drafted questions can be reviewed against their note. After the
    export, notes of rejected questions are left out: they would otherwise sit in the corpus as unreviewed
    synthetic distractors for every other question."""
    path = Path(testset_path)
    if not path.exists() or not path.read_text().strip():
        return None
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return {r["conflict_doc"] for r in rows if r.get("type") == "conflict" and r.get("conflict_doc")}


def main() -> None:
    cfg = load_config()
    keep = accepted_conflict_docs(cfg["paths"]["testset"])
    chunks = ingest_corpus(cfg["paths"]["corpus_dir"], cfg["paths"]["injected_dir"], cfg["chunking"], keep)
    if keep is not None:
        n_notes = len(list(Path(cfg["paths"]["injected_dir"]).glob("*.txt")))
        print(f"test set exported: indexing {len(keep)} injected notes of accepted conflict questions "
              f"({n_notes - len(keep)} notes of rejected drafts left out)")
    out = Path(cfg["paths"]["index_dir"]) / "chunks.jsonl"
    save_chunks(chunks, out)
    docs = Counter(c.doc_id for c in chunks)
    print(f"{len(chunks)} chunks from {len(docs)} documents -> {out}")
    for doc, n in sorted(docs.items()):
        print(f"  {doc:40s} {n:5d}")


if __name__ == "__main__":
    main()
