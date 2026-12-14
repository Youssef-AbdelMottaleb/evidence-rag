"""Write every number and figure the paper reports from the experiment outputs (never by hand).

Reads   results/metrics/*.json, results/e1_retrieval.json, data/testset/*.jsonl, data/index/
Writes  paper/generated/{corpus_stats,testset_table,e1_table,main_table}.tex
        paper/figures/{risk_coverage,recall_at_k}.pdf

    python paper/make_tables.py        # after `python -m eval.metrics`

Missing inputs are skipped with a message, so the paper shows "[pending: ...]" for them.
"""
from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "paper" / "generated"
FIG = ROOT / "paper" / "figures"
RES = ROOT / "results"
NAMES = {"A": "A", "A_prime": "A$'$", "B": "B", "D": "D", "C": "C"}
ORDER = ["A", "A_prime", "B", "D", "C"]
TYPES = [("single", "Single-passage"), ("multi", "Multi-passage"),
         ("unanswerable", "Unanswerable"), ("conflict", "Conflicting evidence")]


def jl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def js(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def pct(d: dict | float | None, ci: bool = True) -> str:
    """Percentage with its 95% CI, e.g. 41.2 {\\scriptsize[32.0, 50.1]}."""
    if d is None:
        return "--"
    if isinstance(d, (int, float)):
        return "--" if d != d else f"{100 * d:.1f}"
    if d.get("n", 1) == 0 or d["mean"] != d["mean"]:
        return "--"
    if not ci:
        return f"{100 * d['mean']:.1f}"
    lo, hi = d["ci95"]
    return f"{100 * d['mean']:.1f} {{\\scriptsize[{100 * lo:.0f}, {100 * hi:.0f}]}}"


def write(name: str, text: str) -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / f"{name}.tex").write_text(text.strip() + "\n", encoding="utf-8")
    print(f"  wrote generated/{name}.tex")


def corpus_stats() -> None:
    chunks = jl(ROOT / "data/index/chunks.jsonl")
    if not chunks:
        return print("  skip corpus_stats: no data/index/chunks.jsonl")
    real = [c for c in chunks if not c.get("injected")]
    inj = [c for c in chunks if c.get("injected")]
    docs = Counter(c["doc_id"] for c in real)
    write("corpus_stats", (
        f"extraction yields {len(real)} passages (median {statistics.median(c['n_words'] for c in real):.0f} "
        f"words; {min(docs.values())}--{max(docs.values())} per paper), plus {len(inj)} injected notes "
        f"for the conflict subset."))


def testset_table() -> None:
    cands = jl(ROOT / "data/testset/candidates.jsonl")
    final = [q for q in jl(ROOT / "data/testset/questions.jsonl") if q.get("status", "accepted") == "accepted"]
    if not final:
        return print("  skip testset_table: no accepted questions yet")
    rows = []
    for t, label in TYPES:
        drafted = sum(c["type"] == t for c in cands)
        acc = sum(q["type"] == t for q in final)
        edited = sum(q["type"] == t and q.get("edited") for q in final)
        rate = f"{100 * acc / drafted:.0f}\\%" if drafted else "--"
        rows.append(f"{label} & {drafted} & {acc} & {edited} & {rate} \\\\")
    tot_d, tot_a = len(cands), len(final)
    rows.append("\\midrule")
    rows.append(f"Total & {tot_d} & {tot_a} & {sum(bool(q.get('edited')) for q in final)} & "
                f"{100 * tot_a / max(1, tot_d):.0f}\\% \\\\")
    write("testset_table", "\\footnotesize\n\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n"
          "Type & Drafted & Accepted & Edited & Acceptance \\\\\n\\midrule\n" + "\n".join(rows) +
          "\n\\bottomrule\n\\end{tabular}")


def author_check() -> None:
    """One sentence on the author's own check of the kept questions (eval.confirm_questions)."""
    final = [q for q in jl(ROOT / "data/testset/questions.jsonl") if q.get("status", "accepted") == "accepted"]
    path = ROOT / "data/testset/author_check.jsonl"
    checks = {r["qid"]: r for r in jl(path)} if path.exists() else {}
    if not final or any(q["qid"] not in checks for q in final):
        write("author_check", "")
        return print(f"  author_check: {len(checks)} of {len(final)} questions checked, sentence left out")
    kept = sum(checks[q["qid"]]["verdict"] == "keep" for q in final)
    if kept < len(final):
        print(f"  WARNING: the author dropped {len(final) - kept} questions; results still use all {len(final)}")
    write("author_check", f"The author then checked each of the {len(final)} kept questions against its gold "
          f"answer and evidence passages (for unanswerable questions, the passages retrieved for it) and kept "
          + (f"all {kept}." if kept == len(final) else f"{kept}."))


def e1_table() -> None:
    e1 = js(RES / "e1_retrieval.json")
    if not e1:
        return print("  skip e1_table: no results/e1_retrieval.json")
    o = e1["overall"]
    head = "Retrieval & R@1 & R@3 & R@5 & R@10 & MRR \\\\"
    rows = []
    for mode, label in (("vector", "Dense"), ("bm25", "BM25"), ("hybrid", "Hybrid (RRF)")):
        m = o[mode]
        rows.append(f"{label} & " + " & ".join(pct(m[f"recall@{k}"], ci=(k == 3)) for k in (1, 3, 5, 10))
                    + f" & {m['mrr']['mean']:.3f} \\\\")
    write("e1_table", "\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n"
          + head + "\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\n"
          f"\\smallskip{{\\scriptsize $n={e1['n_questions']}$ questions with gold passages; 95\\% CI shown for R@3, "
          f"the generator's context size. Values in \\%.}}")
    if FIG.exists() or True:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        FIG.mkdir(parents=True, exist_ok=True)
        ks = [1, 3, 5, 10, 20]
        fig, ax = plt.subplots(figsize=(3.4, 2.2))
        for mode, label, st in (("vector", "Dense", "o-"), ("bm25", "BM25", "s--"), ("hybrid", "Hybrid (RRF)", "^-")):
            ax.plot(ks, [100 * o[mode][f"recall@{k}"]["mean"] for k in ks], st, label=label, ms=4)
        ax.axvline(3, color="0.7", lw=0.8, ls=":")
        ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels(ks)
        ax.set_xlabel("k (passages retrieved)"); ax.set_ylabel("Recall@k (%)")
        ax.grid(alpha=0.3); ax.legend(fontsize=7, frameon=False)
        fig.tight_layout(); fig.savefig(FIG / "recall_at_k.pdf"); plt.close(fig)
        print("  wrote figures/recall_at_k.pdf")


def main_table() -> None:
    main = js(RES / "metrics/main.json")
    if not main:
        return print("  skip main_table: no results/metrics/main.json")
    head = ("Config & Coverage & Accuracy ($Q_a$) & Risk$_{\\mathrm{unsup}}$ & Risk$_{\\mathrm{unsup}}^{\\neg\\mathrm{abs}}$ & "
            "Risk$_{\\mathrm{err}}$ & Support & Abst.\\ F1 & False abst. & Latency (s) \\\\")
    def row(name: str, m: dict) -> str:
        return " & ".join([
            name, pct(m["coverage"]), pct(m["accuracy_answerable"]), pct(m["risk_unsupported"]),
            pct(m["risk_unsupported_excl_absence"]), pct(m["risk_error"]), pct(m["evidence_support"]),
            "--" if m["abstention"]["f1"] != m["abstention"]["f1"] else f"{m['abstention']['f1']:.2f}",
            pct(m["abstention"]["false_abstention_rate"], ci=False),
            f"{m['latency_s']['median']:.0f} / {m['latency_s']['p95']:.0f}"]) + " \\\\"

    rows = [row(NAMES[c], main[c]) for c in ORDER if c in main]
    extra = js(RES / "metrics/extra_runs.json") or {}
    note = ""
    if "D_k10" in extra:
        e = extra["D_k10"]
        rows += ["\\midrule", row(f"D, $k{{=}}{e['top_k']}$\\textsuperscript{{$\\dagger$}}", e["summary"])]
        note = f" $^\\dagger$Extra run after the freeze with {e['top_k']} passages (Section~\\ref{{sec:k10}})"
        if "audit" in e:
            note += (f"; with the {len(e['audit']['corrections'])} judge errors found there corrected, accuracy is "
                     f"{100 * e['audit']['summary']['accuracy_answerable']['mean']:.1f}\\%")
        note += "."
    write("main_table", "\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{@{}lccccccccc@{}}\n\\toprule\n"
          + head + "\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\n"
          "\\smallskip{\\scriptsize Values in \\% with 95\\% bootstrap CIs. Accuracy counts correct and partially "
          "correct answers over all answerable questions; risks are over answered questions; "
          "Risk$_{\\mathrm{unsup}}^{\\neg\\mathrm{abs}}$ ignores sentences stating that the passages lack "
          "something (Section~\\ref{sec:e5}); latency is median / 95th percentile per question." + note + "}")


def e5_table() -> None:
    e5 = (js(RES / "metrics/e5_agreement.json") or {}).get("human")
    if not e5:
        return print("  skip e5_table: no human E5 labels")

    def block(title: str, s: dict) -> list[str]:
        out = [f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{title} (n = {s['n_sentences']})}}}} \\\\"]
        for name in ("validator", "judge"):
            r = s[name]
            k = r["kappa_binary"]
            def num(x: float) -> str:
                return f"{x:.2f}".replace("-", "$-$")
            out.append(f"{name.capitalize()} & {pct(r['accuracy_binary'])} & {num(k['mean'])} "
                       f"{{\\scriptsize[{num(k['ci95'][0])}, {num(k['ci95'][1])}]}} & {pct(r['detect_recall'])} \\\\")
        return out

    rows = block("All sampled sentences", e5)
    if "excluding_absence_statements" in e5:
        rows += ["\\midrule"] + block("Without absence statements", e5["excluding_absence_statements"])
    write("e5_table", "\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{@{}lccc@{}}\n\\toprule\n"
          "Checker & Accuracy & $\\kappa$ & Catches \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\n"
          "\\smallskip{\\scriptsize Binary view: supported vs.\\ not supported. Accuracy and Catches (share of the "
          "sentences the author labelled not supported that the checker also flags) in \\% with 95\\% CIs that "
          "resample questions.}")


def risk_coverage_figure() -> None:
    rc = js(RES / "metrics/risk_coverage.json")
    if not rc:
        return print("  skip risk_coverage: no results/metrics/risk_coverage.json")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for c, st in (("B", "-"), ("C", "--")):
        if c in rc["curves"]:
            cur = rc["curves"][c]["unsupported"]
            ax.step([100 * x for x in cur["coverage"]], [100 * y for y in cur["risk"]], st, where="post",
                    label=f"{NAMES[c]} sweep (AURC {cur['aurc']:.3f})")
    for c, p in rc["operating_points"].items():
        ax.plot(100 * p["coverage"], 100 * p["risk_unsupported"], "o", ms=4)
        ax.annotate(NAMES[c], (100 * p["coverage"], 100 * p["risk_unsupported"]), fontsize=7,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Coverage (%)"); ax.set_ylabel("Unsupported risk (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "risk_coverage.pdf", bbox_inches="tight"); plt.close(fig)
    print("  wrote figures/risk_coverage.pdf")


if __name__ == "__main__":
    corpus_stats()
    testset_table()
    author_check()
    e1_table()
    main_table()
    e5_table()
    risk_coverage_figure()
