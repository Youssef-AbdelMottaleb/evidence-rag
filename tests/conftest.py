import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PAGES = [
    "Retrieval-augmented generation combines a retriever with a generator. "
    "The retriever selects passages from a document collection. "
    "Dense retrievers encode queries and passages into vectors.",
    "BM25 is a lexical ranking function based on term frequency. "
    "It uses the parameters k1 and b to control saturation and length normalisation. "
    "Reciprocal rank fusion merges several ranked lists without score normalisation.",
    "Hallucination refers to generated content that is not supported by the source. "
    "Abstention lets a system decline to answer when evidence is insufficient. "
    "The validator labels each sentence as supported or unsupported.",
    "References\n[1] A. Author. A paper title. 2020.\n[2] B. Author. Another title. 2021.",
]


def make_pdf(path: Path, pages: list[str], header: str = "Journal of Tests") -> Path:
    import pymupdf

    doc = pymupdf.open()
    for i, text in enumerate(pages, start=1):
        page = doc.new_page()
        page.insert_text((72, 40), header, fontsize=9)
        page.insert_textbox(pymupdf.Rect(72, 72, 520, 760), text, fontsize=11)
        page.insert_text((300, 800), str(i), fontsize=9)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def tiny_corpus(tmp_path):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    make_pdf(pdf_dir / "docA.pdf", PAGES)
    make_pdf(pdf_dir / "docB.pdf", [
        "Self-reflection tokens let a model critique its own retrieval and generation. "
        "Corrective retrieval evaluates retrieved documents before generation.",
        "Selective prediction trades coverage for lower risk by abstaining on uncertain inputs. "
        "The risk-coverage curve plots error rate against the fraction of inputs answered.",
        "A third page talks about latency and the cost of extra model calls.",
        "A fourth page closes the document with a short conclusion.",
    ])
    inj = tmp_path / "injected"
    inj.mkdir()
    (inj / "conflict_001.txt").write_text(
        "Technical note. BM25 uses the parameters k1 and b; in this note k1 is fixed to 9.")
    return tmp_path


CHUNK_CFG = {"target_words": 25, "overlap_words": 6, "min_words": 8, "drop_references": True}
