"""Build paper/refs.bib from authoritative records only (no entry is typed by hand).

Every reference is identified by a DOI (BibTeX fetched from doi.org via content negotiation, i.e.
the publisher's Crossref record) or an arXiv id (built from the arXiv API record). The script also
writes paper/refs_verification.md listing the title each identifier resolves to, so a wrong
identifier is visible before the reference is cited. Identifiers that do not resolve are reported
and left out of the .bib file.

    python scripts/build_bib.py
"""
from __future__ import annotations

import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UA = {"User-Agent": "evidence-rag-bib/1.0 (academic reference check)"}
ATOM = "{http://www.w3.org/2005/Atom}"

# key -> ("doi" | "arxiv", identifier, short note on why the paper is cited)
REFS: dict[str, tuple[str, str, str]] = {
    # proposal references
    "huang2025survey": ("doi", "10.1145/3703155", "hallucination survey; faithfulness vs factuality"),
    "zhang2025mitigation": ("doi", "10.3390/math13050856", "hallucination mitigation in RAG (review)"),
    "brown2025slr": ("doi", "10.3390/bdcc9120320", "systematic review of RAG techniques and metrics"),
    "malin2025faithfulness": ("doi", "10.1109/JSTSP.2025.3579203", "faithfulness metrics review"),
    "alkhalaf2024clinical": ("doi", "10.1016/j.jbi.2024.104662", "RAG on clinical records (application)"),
    # RAG and retrieval foundations
    "lewis2020rag": ("arxiv", "2005.11401", "RAG"),
    "karpukhin2020dpr": ("doi", "10.18653/v1/2020.emnlp-main.550", "dense passage retrieval"),
    "gao2023ragsurvey": ("arxiv", "2312.10997", "RAG survey"),
    "robertson2009bm25": ("doi", "10.1561/1500000019", "BM25 / probabilistic relevance framework"),
    "cormack2009rrf": ("doi", "10.1145/1571941.1572114", "reciprocal rank fusion"),
    "reimers2019sbert": ("doi", "10.18653/v1/D19-1410", "Sentence-BERT bi-encoders"),
    "xiao2024cpack": ("doi", "10.1145/3626772.3657878", "BGE embedding models (C-Pack)"),
    "douze2024faiss": ("arxiv", "2401.08281", "FAISS library"),
    # hallucination, verification, attribution
    "ji2023survey": ("doi", "10.1145/3571730", "hallucination survey (NLG)"),
    "asai2024selfrag": ("arxiv", "2310.11511", "Self-RAG"),
    "yan2024crag": ("arxiv", "2401.15884", "Corrective RAG"),
    "manakul2023selfcheckgpt": ("doi", "10.18653/v1/2023.emnlp-main.557", "SelfCheckGPT"),
    "gao2023alce": ("doi", "10.18653/v1/2023.emnlp-main.398", "ALCE: citations in LLM answers"),
    "min2023factscore": ("doi", "10.18653/v1/2023.emnlp-main.741", "FActScore: atomic-fact precision"),
    # RAG evaluation and LLM judges
    "es2024ragas": ("doi", "10.18653/v1/2024.eacl-demo.16", "RAGAS"),
    "saadfalcon2024ares": ("doi", "10.18653/v1/2024.naacl-long.20", "ARES"),
    "zheng2023judge": ("arxiv", "2306.05685", "LLM-as-a-judge (MT-Bench)"),
    "chen2024rgb": ("doi", "10.1609/aaai.v38i16.29728", "RGB benchmark: noise, negative rejection, counterfactuals"),
    "liu2024lost": ("doi", "10.1162/tacl_a_00638", "lost in the middle"),
    "xu2024conflicts": ("doi", "10.18653/v1/2024.emnlp-main.486", "knowledge conflicts survey"),
    # abstention and selective prediction
    "rajpurkar2018squad2": ("doi", "10.18653/v1/P18-2124", "SQuAD 2.0: unanswerable questions"),
    "kamath2020selective": ("doi", "10.18653/v1/2020.acl-main.503", "selective QA under domain shift"),
    "geifman2017selective": ("arxiv", "1705.08500", "selective classification, risk-coverage"),
    "wen2025abstention": ("arxiv", "2407.18418", "abstention in LLMs survey"),
    "joren2025sufficient": ("arxiv", "2411.06037", "sufficient context in RAG"),
    # statistics and models
    "cohen1960kappa": ("doi", "10.1177/001316446002000104", "Cohen's kappa"),
    "mcnemar1947": ("doi", "10.1007/BF02295996", "McNemar's test"),
    "efron1979bootstrap": ("doi", "10.1214/aos/1176344552", "bootstrap"),
    "qwen3": ("arxiv", "2505.09388", "Qwen3 technical report (generator/validator)"),
    "gemma3": ("arxiv", "2503.19786", "Gemma 3 technical report (judge)"),
}


def get(url: str, accept: str | None = None) -> bytes:
    headers = dict(UA)
    if accept:
        headers["Accept"] = accept
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as resp:
        return resp.read()


def doi_bib(key: str, doi: str) -> tuple[str, str]:
    bib = get(f"https://doi.org/{doi}", "application/x-bibtex; charset=utf-8").decode("utf-8").strip()
    bib = re.sub(r"^@(\w+)\{[^,]*,", lambda m: f"@{m.group(1)}{{{key},", bib, count=1)
    title = re.search(r"title\s*=\s*\{(.+?)\},?\s*(?:\w+\s*=|\})", bib, re.S)
    return bib, re.sub(r"\s+", " ", title.group(1)) if title else "?"


def arxiv_bib(key: str, ident: str) -> tuple[str, str]:
    root = ET.fromstring(get(f"https://export.arxiv.org/api/query?id_list={ident}"))
    entry = root.find(f"{ATOM}entry")
    if entry is None or entry.find(f"{ATOM}title") is None:
        raise RuntimeError("no arXiv entry")
    title = re.sub(r"\s+", " ", entry.find(f"{ATOM}title").text).strip()
    names = [a.find(f"{ATOM}name").text.strip() for a in entry.findall(f"{ATOM}author")]
    # an organisation ("Gemma Team") is braced so BibTeX does not read it as a first and last name
    authors = " and ".join("{" + n + "}" if n.endswith(" Team") else n for n in names)
    year = entry.find(f"{ATOM}published").text[:4]
    bib = (f"@misc{{{key},\n  title = {{{title}}},\n  author = {{{authors}}},\n  year = {{{year}}},\n"
           f"  eprint = {{{ident}}},\n  archivePrefix = {{arXiv}},\n"
           f"  howpublished = {{arXiv preprint arXiv:{ident}}},\n  url = {{https://arxiv.org/abs/{ident}}}\n}}")
    return bib, title


def main() -> int:
    out_bib, report, failed = [], ["| key | id | resolved title | cited for |", "|---|---|---|---|"], 0
    for key, (kind, ident, note) in REFS.items():
        for attempt in range(3):  # the network can be flaky; a resolver error is not a wrong id
            try:
                bib, title = doi_bib(key, ident) if kind == "doi" else arxiv_bib(key, ident)
                break
            except Exception as exc:  # noqa: BLE001 - reported per entry below
                err = exc
                time.sleep(5 * (attempt + 1))
        else:
            bib = None
        if bib is not None:
            out_bib.append(bib)
            report.append(f"| {key} | {kind}:{ident} | {title} | {note} |")
            print(f"[OK ] {key}: {title[:90]}")
        else:
            exc = err
            failed += 1
            report.append(f"| {key} | {kind}:{ident} | **NOT RESOLVED: {exc}** | {note} |")
            print(f"[ERR] {key}: {kind}:{ident}: {exc}")
        time.sleep(1 if kind == "doi" else 3)
    paper = ROOT / "paper"
    paper.mkdir(exist_ok=True)
    (paper / "refs.bib").write_text("% Generated by scripts/build_bib.py from Crossref/arXiv records. Do not edit by hand.\n\n"
                                    + "\n\n".join(out_bib) + "\n", encoding="utf-8")
    (paper / "refs_verification.md").write_text("# Reference verification\n\nGenerated by `scripts/build_bib.py`.\n\n"
                                                + "\n".join(report) + "\n", encoding="utf-8")
    print(f"\n{len(out_bib)} resolved, {failed} failed -> paper/refs.bib, paper/refs_verification.md")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
