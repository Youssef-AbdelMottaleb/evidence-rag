"""Interactive demo: ask questions over the indexed corpus (or an uploaded PDF) and see the
answer, its supporting passages, per-sentence validator labels and any abstention or conflict
warning.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.ingest import ingest_pdf  # noqa: E402
from src.llm import make_llm  # noqa: E402
from src.pipeline import CONFIGS, Pipeline  # noqa: E402
from src.retrieve import RetrievalSuite, load_suite  # noqa: E402

BADGE = {"supported": "🟢 supported", "partially_supported": "🟡 partial",
         "unsupported": "🔴 unsupported", "contradicted": "🔴 contradicted"}

st.set_page_config(page_title="Evidence-aware RAG", layout="wide")
cfg = load_config()


@st.cache_resource
def corpus_suite():
    return load_suite(cfg)


@st.cache_resource
def llm():
    return make_llm(cfg)


st.title("Evidence-aware document QA")
with st.sidebar:
    name = st.selectbox("Configuration", list(CONFIGS), index=list(CONFIGS).index("C"),
                        help="A: vector RAG · A_prime: + abstain prompt · B: + validator · "
                             "C: hybrid + validator · D: hybrid only")
    tau = st.slider("Abstention threshold τ", 0.0, 1.0, float(cfg["policy"]["tau"]), 0.05)
    top_k = st.slider("Passages given to the generator (k)", 1, 10, int(cfg["retrieval"]["top_k"]),
                      help=f"The experiments use k = {cfg['retrieval']['top_k']}. A larger k finds the gold "
                           "passage more often but makes every answer slower on a CPU.")
    upload = st.file_uploader("Or ask about your own PDF", type="pdf")

if upload is not None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload_{Path(upload.name).stem[:40]}.pdf"
        path.write_bytes(upload.getvalue())
        chunks = ingest_pdf(path, cfg["chunking"])
    base = corpus_suite()
    suite = RetrievalSuite(chunks, base.dense.encoder, None, cfg["retrieval"]["rrf_k"],
                           cfg["retrieval"]["candidate_k"])
    st.caption(f"Using the uploaded PDF only: {len(chunks)} chunks.")
else:
    suite = corpus_suite()
    st.caption(f"Corpus: {len(suite.chunks)} chunks.")

question = st.text_input("Question")
if question:
    with st.spinner("Retrieving, generating and checking evidence..."):
        run_cfg = {**cfg, "retrieval": {**cfg["retrieval"], "top_k": top_k}}  # demo only; config.yaml unchanged
        rec = Pipeline(suite, llm(), run_cfg).answer(question, CONFIGS[name], tau=tau)
    action = rec["decision"]
    if action == "abstain":
        st.warning(rec["shown_text"])
    elif action == "warn":
        st.error("Conflicting evidence detected")
        st.write(rec["shown_text"])
    elif action == "qualified":
        st.info(rec["shown_text"])
    else:
        st.success(rec["shown_text"])

    v = rec["validation"]
    if v and v["parse_ok"]:
        st.subheader(f"Evidence check: support score s = {v['support_score']:.2f}")
        for sent, lbl in zip(rec["generation_sentences"], v["labels"]):
            st.markdown(f"- {BADGE.get(lbl, lbl)}: {sent}")
    lat = rec["latency"]
    st.caption(f"Latency {lat['total_s']:.2f}s (retrieval {lat['retrieval_s']:.2f}s, generation "
               f"{lat['generation_s']:.2f}s, validation {lat['validation_s']:.2f}s)")

    st.subheader(f"Retrieved passages (k = {len(rec['retrieved'])})")
    for r in rec["retrieved"]:
        c = suite.chunks[r["chunk_id"]]
        with st.expander(f"[{r['pid']}] {c.doc_id}, p. {c.page_start}"):
            st.write(c.text)
