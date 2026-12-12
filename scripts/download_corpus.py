"""Download the corpus listed in data/corpus/manifest.csv.

For arXiv entries the script first asks the arXiv API for the paper's title and refuses to
download when it does not match `expected_title` (guards against a wrong identifier).
PDFs are saved as data/corpus/pdfs/<doc_id>.pdf and are NOT committed to git.

    python scripts/download_corpus.py            # download everything missing
    python scripts/download_corpus.py --check    # only verify titles
"""
from __future__ import annotations

import argparse
import csv
import difflib
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data/corpus/manifest.csv"
OUT_DIR = ROOT / "data/corpus/pdfs"
UA = {"User-Agent": "evidence-rag-coursework/1.0 (AUC CSCE 5261; academic use)"}
ATOM = "{http://www.w3.org/2005/Atom}"


def _norm(t: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", t.lower())).strip()


def arxiv_title(arxiv_id: str) -> str:
    url = f"https://export.arxiv.org/api/query?id_list={arxiv_id}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as resp:
        root = ET.fromstring(resp.read())
    entry = root.find(f"{ATOM}entry")
    title = entry.find(f"{ATOM}title") if entry is not None else None
    if title is None or not title.text:
        raise RuntimeError(f"arXiv returned no entry for {arxiv_id}")
    return re.sub(r"\s+", " ", title.text).strip()


def download(url: str, dest: Path) -> None:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as resp:
        data = resp.read()
    if not data.startswith(b"%PDF"):
        raise RuntimeError(f"{url} did not return a PDF")
    dest.write_bytes(data)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify titles only")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    problems = 0
    with open(MANIFEST, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        doc_id, src, ident, expected = row["doc_id"], row["source"], row["identifier"], row["expected_title"]
        dest = OUT_DIR / f"{doc_id}.pdf"
        try:
            if src == "arxiv":
                found = arxiv_title(ident)
                ratio = difflib.SequenceMatcher(None, _norm(found), _norm(expected)).ratio()
                status = "OK " if ratio >= 0.85 else "MISMATCH"
                print(f"[{status}] {doc_id}: arXiv:{ident} -> '{found}' (similarity {ratio:.2f})")
                if ratio < 0.85:
                    problems += 1
                    continue
                url = f"https://arxiv.org/pdf/{ident}"
                time.sleep(3)  # arXiv asks for at most one request every 3 s
            else:
                url = ident
                print(f"[URL] {doc_id}: {url} (title not machine-checked: '{expected}')")
            if args.check or dest.exists():
                continue
            download(url, dest)
            print(f"      saved {dest.relative_to(ROOT)} ({dest.stat().st_size // 1024} KB)")
            time.sleep(3)
        except Exception as exc:  # report and continue with the rest
            problems += 1
            print(f"[ERROR] {doc_id}: {exc}")
    print(f"\n{len(rows) - problems}/{len(rows)} entries OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
