from src.encoders import HashingEncoder
from src.ingest import chunk_document, ingest_corpus
from src.retrieve import Hit, RetrievalSuite, reciprocal_rank_fusion
from src.textutil import split_answer_sentences, split_sentences, strip_citations

from .conftest import CHUNK_CFG


def test_sentence_split_protects_abbreviations():
    s = split_sentences("Lewis et al. proposed RAG. It retrieves passages, e.g. from Wikipedia. Done!")
    assert s == ["Lewis et al. proposed RAG.", "It retrieves passages, e.g. from Wikipedia.", "Done!"]


def test_answer_split_keeps_citations_with_sentence():
    ans = "BM25 is lexical [P1]. RRF fuses lists [P2][P3].\n- It needs no normalisation [P2]."
    sents = split_answer_sentences(ans)
    assert len(sents) == 3
    assert sents[1].endswith("[P2][P3].") or "[P2][P3]" in sents[1]
    assert strip_citations("RRF fuses lists [P2][P3].") == "RRF fuses lists."


def test_chunking_covers_every_sentence_with_overlap():
    pages = [" ".join(f"Sentence number {i} has five words." for i in range(p * 10, p * 10 + 10))
             for p in range(3)]
    chunks = chunk_document("d", pages, target_words=30, overlap_words=10, min_words=8)
    text = " ".join(c.text for c in chunks)
    for i in range(30):
        assert f"number {i} " in text
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert chunks[0].page_start == 1 and chunks[-1].page_end == 3
    # consecutive chunks overlap
    assert chunks[0].text.split(".")[-2] in chunks[1].text


def test_ingest_drops_headers_and_references(tiny_corpus):
    chunks = ingest_corpus(tiny_corpus / "pdfs", tiny_corpus / "injected", CHUNK_CFG)
    all_text = " ".join(c.text for c in chunks)
    assert "Journal of Tests" not in all_text          # repeated header removed
    assert "A paper title" not in all_text             # reference list removed
    assert "Reciprocal rank fusion" in all_text
    assert any(c.injected and c.doc_id == "conflict_001" for c in chunks)
    assert {c.doc_id for c in chunks} == {"docA", "docB", "conflict_001"}


def test_rrf_formula_and_tie_break():
    a = [Hit("x", 0, 1), Hit("y", 0, 2)]
    b = [Hit("y", 0, 1), Hit("z", 0, 2)]
    fused = reciprocal_rank_fusion([a, b], k=60)
    assert [h.chunk_id for h in fused] == ["y", "x", "z"]
    assert abs(fused[0].score - (1 / 62 + 1 / 61)) < 1e-12


def test_retrievers_find_the_relevant_chunk(tiny_corpus):
    chunks = ingest_corpus(tiny_corpus / "pdfs", None, CHUNK_CFG)
    suite = RetrievalSuite(chunks, HashingEncoder(), None, rrf_k=60, candidate_k=10)
    for mode in ("vector", "bm25", "hybrid"):
        hits, secs = suite.search(mode, "parameters k1 and b saturation length normalisation", 3)
        assert "k1" in suite.chunks[hits[0].chunk_id].text, mode
        assert [h.rank for h in hits] == [1, 2, 3]
        assert secs >= 0


def test_two_column_reading_order():
    from src.ingest import order_blocks
    W = 600
    blocks = [
        (50, 10, 550, 40, "TITLE"),            # full width
        (320, 60, 560, 200, "right-top"),
        (40, 60, 280, 200, "left-top"),
        (40, 210, 280, 400, "left-bottom"),
        (320, 210, 560, 400, "right-bottom"),
        (50, 420, 550, 450, "FIGURE CAPTION"),  # full width ends the band
        (40, 460, 280, 600, "left-2"),
        (320, 460, 560, 600, "right-2"),
    ]
    assert order_blocks(blocks, W) == ["TITLE", "left-top", "left-bottom", "right-top", "right-bottom",
                                       "FIGURE CAPTION", "left-2", "right-2"]


def test_table_blocks_are_not_prose():
    from src.ingest import is_prose
    assert is_prose("Dense retrievers encode the question and each passage into one vector space and rank them.")
    assert not is_prose("72.96 29.72 27.04 81.3 [12] [13] 0.45 0.61 12.2 - 33.1 44.0")
    assert not is_prose("[118] [123] [121] [123] Internet [126] AI [123] [116] [119] [121] [122]")
    assert is_prose("Short heading 3.2")
