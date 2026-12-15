"""Build the presentation (presentation/evidence_rag.pptx) from the project's own files.

    python presentation/build_deck.py

Static slides (problem, method, setup) are written here. The numbers on the setup and result slides
are read from data/index/, data/testset/, results/e1_retrieval.json and results/metrics/*.json at
build time, never typed in. Until a results file exists, its slide shows a red "[pending]" panel,
so a half-finished deck cannot be mistaken for a finished one. Re-run after `python -m eval.metrics`.
"""
from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "presentation" / "evidence_rag.pptx"
RES = ROOT / "results"

# ---------------------------------------------------------------- design system
FONT = "Arial"
INK = "17202A"        # dominant dark (title, divider and closing slides, text)
MUTED = "5D6D7E"      # captions, secondary text
TINT = "EEF1F4"       # card background on white slides
LINE = "D5DBE1"
WHITE = "FFFFFF"
PENDING = "C0392B"
# Evidence labels and policy decisions share one traffic-light scale; it is the deck's motif.
SUP, PART, UNSUP, CONTRA = "1E8449", "B7950B", "CA6F1E", "A93226"
ANSWER, QUALIFY, ABSTAIN, WARN = SUP, PART, "566573", CONTRA
CFG_COLORS = {"A": "85929E", "A_prime": "B7950B", "B": "1F618D", "D": "A9CCE3", "C": "1E8449"}
CFG_NAMES = {"A": "A", "A_prime": "A′", "B": "B", "D": "D", "C": "C"}
ORDER = ["A", "A_prime", "B", "D", "C"]

W, H = 13.333, 7.5
MX = 0.6  # side margin


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


def js(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def jl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


# ---------------------------------------------------------------- drawing helpers
class Deck:
    def __init__(self) -> None:
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.n = 0

    def slide(self, title: str, dark: bool = False, footer: bool = True):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[5])  # "Title Only": keeps a real title
        self.n += 1
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = rgb(INK if dark else WHITE)
        t = s.shapes.title
        t.left, t.top, t.width, t.height = Inches(MX), Inches(0.4), Inches(W - 2 * MX), Inches(0.9)
        tf = t.text_frame
        tf.margin_left = tf.margin_right = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.text = title
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        for r in p.runs:
            r.font.name, r.font.size, r.font.bold = FONT, Pt(30), True
            r.font.color.rgb = rgb(WHITE if dark else INK)
        if footer:
            col = "AEB6BF" if dark else MUTED
            text(s, MX, H - 0.45, 6, 0.3, "Evidence-aware RAG  ·  CSCE 5261", size=10, color=col)
            text(s, W - MX - 1, H - 0.45, 1, 0.3, str(self.n), size=10, color=col, align=PP_ALIGN.RIGHT)
        return s

    def save(self) -> None:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(OUT)


def _runs(p, content, size, color, bold, italic):
    """content: str, or list of str / (str, {size,color,bold,italic}) runs."""
    items = [content] if isinstance(content, str) else content
    for it in items:
        txt, o = (it, {}) if isinstance(it, str) else it
        r = p.add_run()
        r.text = txt
        f = r.font
        f.name = o.get("font", FONT)
        f.size = Pt(o.get("size", size))
        f.bold = o.get("bold", bold)
        f.italic = o.get("italic", italic)
        f.color.rgb = rgb(o.get("color", color))


def text(s, x, y, w, h, paras, size=16, color=INK, bold=False, italic=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space_after=6, name=None):
    """paras: one paragraph (str or runs) or a list of paragraphs given as a tuple/list of those."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    plist = paras if isinstance(paras, tuple) else (paras,)
    for i, para in enumerate(plist):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        _runs(p, para, size, color, bold, italic)
    return tb


def box(s, x, y, w, h, fill=TINT, line=None, radius=0.08, shape=MSO_SHAPE.ROUNDED_RECTANGLE, dash=False):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = radius
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill)
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = rgb(line)
        sh.line.width = Pt(1.25)
        if dash:
            from pptx.enum.dml import MSO_LINE
            sh.line.dash_style = MSO_LINE.DASH
    sh.shadow.inherit = False
    sh.text_frame.text = ""
    return sh


def boxed_text(s, x, y, w, h, paras, fill=TINT, size=15, color=INK, pad=0.2, bold=False,
               align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line=None):
    box(s, x, y, w, h, fill=fill, line=line)
    return text(s, x + pad, y + pad, w - 2 * pad, h - 2 * pad, paras, size=size, color=color, bold=bold,
                align=align, anchor=anchor)


def circle(s, x, y, d, label, fill=INK, color=WHITE, size=16):
    sh = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(fill)
    sh.line.fill.background()
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _runs(p, label, size, color, True, False)
    return sh


def chip(s, x, y, label, fill, w=None, h=0.38, size=13):
    w = w or (0.22 + 0.105 * len(label))
    sh = box(s, x, y, w, h, fill=fill, radius=0.5)
    tf = sh.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _runs(p, label, size, WHITE, True, False)
    return w


def arrow(s, x1, y1, x2, y2, color=MUTED, width=1.75):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    tail = ln.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd",
                          {"type": "triangle", "w": "med", "len": "med"})
    ln.append(tail)
    return c


def notes(s, txt: str) -> None:
    s.notes_slide.notes_text_frame.text = re.sub(r"\s+", " ", txt).strip()


def pending(s, x, y, w, h, source: str, what: str) -> None:
    box(s, x, y, w, h, fill="FBEEEE", line=PENDING, dash=True)
    text(s, x + 0.4, y + 0.35, w - 0.8, h - 0.7, (
        [("[pending]  ", {"bold": True, "color": PENDING}), ("No results yet. This slide fills itself from ", {}),
         (source, {"bold": True}), (" when you re-run ", {}), ("python presentation/build_deck.py", {"bold": True}),
         (".", {})],
        [("It will show: ", {"bold": True}), (what, {})]), size=15, color=INK, space_after=10)


def style_chart(chart, legend=True, size=12):
    chart.font.name = FONT
    chart.font.size = Pt(size)
    chart.font.color.rgb = rgb(INK)
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(size)


def gridlines(axis):
    axis.has_major_gridlines = True
    axis.major_gridlines.format.line.color.rgb = rgb(LINE)
    axis.major_gridlines.format.line.width = Pt(0.75)
    axis.format.line.color.rgb = rgb(LINE)


def pct(d) -> str:
    if d is None:
        return "–"
    v = d["mean"] if isinstance(d, dict) else d
    return "–" if v != v else f"{100 * v:.0f}%"


def pct_ci(d) -> str:
    if not d or d.get("n", 1) == 0 or d["mean"] != d["mean"]:
        return "–"
    lo, hi = d["ci95"]
    return f"{100 * d['mean']:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]"


def table(s, x, y, w, rows: list[list[str]], col_w: list[float], size=13, row_h=0.42, bold_first_col=True):
    shp = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    tbl = shp.table
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(INK if i == 0 else (TINT if i % 2 == 0 else WHITE))
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.text = ""
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            _runs(p, val, size, WHITE if i == 0 else INK, i == 0 or (j == 0 and bold_first_col), False)
    return tbl


# ---------------------------------------------------------------- bibliography
def read_bib(path: Path) -> dict[str, dict]:
    src = path.read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", src):
        i, depth = m.end(), 1
        j = i
        while depth and j < len(src):
            depth += {"{": 1, "}": -1}.get(src[j], 0)
            j += 1
        body = src[i:j - 1]
        fields, k = {}, 0
        for fm in re.finditer(r"(\w+)\s*=\s*", body):
            if fm.start() < k:
                continue
            v0 = fm.end()
            if v0 < len(body) and body[v0] == "{":
                d, e = 1, v0 + 1
                while d and e < len(body):
                    d += {"{": 1, "}": -1}.get(body[e], 0)
                    e += 1
                fields[fm.group(1).lower()] = body[v0 + 1:e - 1]
                k = e
            else:
                e = body.find(",", v0)
                fields[fm.group(1).lower()] = body[v0:e if e >= 0 else None].strip()
                k = e if e >= 0 else len(body)
        out[m.group(2)] = fields
    return out


def short_ref(f: dict) -> str:
    authors = [a.strip() for a in re.split(r"\s+and\s+", f.get("author", "")) if a.strip()]
    last = lambda a: a.split(",")[0].strip() if "," in a else a.split()[-1]  # noqa: E731
    who = last(authors[0]) + (" et al." if len(authors) > 2 else f" and {last(authors[1])}" if len(authors) == 2 else "")
    venue = f.get("journal") or f.get("booktitle") or f.get("howpublished", "")
    venue = re.sub(r"^Proceedings of (the )?", "", venue)
    venue = re.sub(r"\s*\(.*?\)\s*$", "", venue) if len(venue) > 60 else venue
    title = re.sub(r"[{}]", "", f.get("title", ""))
    return f"{who}, “{title},” {venue}, {f.get('year', '')}."


# ---------------------------------------------------------------- data
def corpus_numbers():
    chunks = jl(ROOT / "data/index/chunks.jsonl")
    real = [c for c in chunks if not c.get("injected")]
    docs = Counter(c["doc_id"] for c in real)
    return {"papers": len(docs), "passages": len(real),
            "median_words": int(statistics.median(c["n_words"] for c in real)) if real else 0,
            "injected": sum(bool(c.get("injected")) for c in chunks)}


def testset_numbers():
    final = jl(ROOT / "data/testset/questions.jsonl")
    if final:
        return Counter(q["type"] for q in final), True
    import yaml
    t = yaml.safe_load((ROOT / "config.yaml").read_text())["testset_targets"]
    return {k: t[k] for k in ("single", "multi", "unanswerable", "conflict")}, False


def author_check():
    """(kept, checked, total) from the author's own check (eval.confirm_questions), or None if incomplete."""
    final = jl(ROOT / "data/testset/questions.jsonl")
    checks = {r["qid"]: r for r in jl(ROOT / "data/testset/author_check.jsonl")}
    if not final or any(q["qid"] not in checks for q in final):
        return None
    return sum(checks[q["qid"]]["verdict"] == "keep" for q in final), len(final)


def model_names():
    import yaml
    return yaml.safe_load((ROOT / "config.yaml").read_text())["models"]


# ---------------------------------------------------------------- slides
REPO_URL = "https://github.com/Youssef-AbdelMottaleb/evidence-rag"


def link(tb, url: str = REPO_URL) -> None:
    """Open the URL when the text box is clicked; a shape link keeps the text colour (a run link would
    take the theme's dark hyperlink colour, unreadable on the dark slides)."""
    tb.click_action.hyperlink.address = url


def s_title(d: Deck):
    s = d.slide("Evidence-Aware Answering and Abstention\vfor Reliable Retrieval-Augmented Generation",
                dark=True, footer=False)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(MX + 0.3), Inches(2.25), Inches(11.8), Inches(2.0)
    for r in t.text_frame.paragraphs[0].runs:
        r.font.size = Pt(40)
    x = MX + 0.3
    for lbl, col in (("supported", SUP), ("partially supported", PART), ("unsupported", UNSUP),
                     ("contradicted", CONTRA)):
        x += chip(s, x, 1.55, lbl, col, size=13) + 0.2
    text(s, MX + 0.3, 4.45, 11, 0.6,
         "Check every answer sentence against its evidence, then answer, qualify, abstain or warn",
         size=20, color="D5DBE1", italic=True)
    text(s, MX + 0.3, 5.4, 11, 1.1, ("Youssef Abdel Mottaleb",
                                     "CSCE 5261  ·  The American University in Cairo  ·  15 December 2026"),
         size=16, color="AEB6BF", space_after=4)
    link(text(s, MX + 0.3, 6.35, 11, 0.4, "Code and data: " + REPO_URL.removeprefix("https://"),
              size=14, color="AEB6BF"))
    notes(s, """Good morning. My project asks a simple question: when a retrieval-augmented system answers,
    can we check each sentence of the answer against the passages it retrieved, and refuse or qualify the answer
    when the evidence is not there? The four colored labels are the validator's vocabulary, and they will come back
    on every slide.""")


def s_problem(d: Deck):
    s = d.slide("RAG still states claims its evidence does not support")
    cards = [
        ("1", "Unsupported claims", "Retrieved passages are relevant but insufficient, and the model fills the "
         "gap from its own memory: a faithfulness error.", "Huang et al. 2025; Zhang and Zhang 2025"),
        ("2", "Citations that do not support", "A cited passage need not contain the claim that cites it, "
         "so citations alone do not prove grounding.", "Gao et al. 2023 (ALCE)"),
        ("3", "Answering when there is no answer", "Models often answer instead of declining when the "
         "collection holds no answer, and can be misled by false passages.", "Chen et al. 2024 (RGB); Joren et al. 2025"),
    ]
    cw, gap, y = (W - 2 * MX - 2 * 0.35) / 3, 0.35, 1.65
    for i, (n, head, body, src) in enumerate(cards):
        x = MX + i * (cw + gap)
        box(s, x, y, cw, 3.65)
        circle(s, x + 0.3, y + 0.3, 0.6, n, fill=[UNSUP, PART, CONTRA][i], size=18)
        text(s, x + 0.3, y + 1.05, cw - 0.6, 0.75, head, size=19, bold=True, anchor=MSO_ANCHOR.TOP)
        text(s, x + 0.3, y + 1.85, cw - 0.6, 1.3, body, size=15)
        text(s, x + 0.3, y + 3.15, cw - 0.6, 0.35, src, size=11, color=MUTED, italic=True)
    text(s, MX, 5.65, W - 2 * MX, 0.9,
         [("In high-stakes settings such as clinical records, ", {}),
          ("a confident unsupported answer is worse than no answer.", {"bold": True})], size=18)
    notes(s, """Retrieval-augmented generation grounds the model in documents, but three failures remain.
    First, the passages may be on topic but not contain the answer, and the model fills the gap from memory.
    Second, citations are not proof: ALCE showed cited passages often do not support the sentence. Third, when the
    collection has no answer, models tend to answer anyway; RGB calls this negative rejection, and Joren et al.
    found the same for strong models. In medicine or law, a fluent wrong answer is worse than saying I don't know.""")


def s_questions(d: Deck):
    s = d.slide("We treat RAG as a selective question answerer")
    box(s, MX, 1.6, 4.6, 4.85)
    text(s, MX + 0.3, 1.85, 4.0, 0.4, "Two numbers, always together", size=18, bold=True)
    text(s, MX + 0.3, 2.45, 4.0, 3.9, (
        [("Coverage", {"bold": True, "color": SUP}), (": share of questions the system answers", {})],
        [("Risk", {"bold": True, "color": CONTRA}), (": share of shown answers with at least one "
                                                      "sentence the evidence does not support", {})],
        [("Abstaining on everything gives zero risk and zero use, so reliability is never judged by "
          "error rate alone.", {"italic": True, "color": MUTED})],
        [("Geifman and El-Yaniv 2017; Kamath et al. 2020", {"size": 11, "italic": True, "color": MUTED})]),
        size=16, space_after=14)
    rqs = [("RQ1", "Does hybrid retrieval (BM25 + dense) find the gold evidence more often than dense alone?"),
           ("RQ2", "Do evidence checking and abstention reduce unsupported answers, compared with baseline RAG "
                   "and with simply prompting the model to abstain?"),
           ("RQ3", "How well does the system separate answerable questions from unanswerable or conflicting ones?"),
           ("RQ4", "What does it cost in correctness, coverage and latency?")]
    x0, y = MX + 5.0, 1.6
    for i, (k, q) in enumerate(rqs):
        yy = y + i * 1.22
        circle(s, x0, yy + 0.05, 0.75, k, size=14)
        text(s, x0 + 0.95, yy, W - MX - x0 - 0.95, 1.1, q, size=16, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, """Because the system is allowed to decline, I frame it as selective prediction. Every result reports
    two numbers together: coverage, how often it answers, and risk, how often a shown answer contains an unsupported
    sentence. Risk is computed over answered questions on purpose; otherwise refusing everything would look perfect.
    The four research questions cover retrieval, the effect of the check against a prompt-only baseline, abstention
    and conflict detection, and the cost.""")


def s_related(d: Deck):
    s = d.slide("Prior work changes the model, scores without acting, or checks only the context")
    cols = [
        ("Change the model", "Self-RAG trains reflection tokens; CRAG adds a retrieval evaluator and web search.",
         "Needs fine-tuning or extra retrieval", MUTED),
        ("Measure, do not act", "RAGAS, ARES, FActScore and ALCE score faithfulness or citations after the fact.",
         "The score never changes the answer", MUTED),
        ("Gate on the context", "Joren et al. 2025 decide from whether the retrieved context is sufficient.",
         "Does not check what was generated", MUTED),
    ]
    cw, gap, y = 2.85, 0.3, 1.65
    for i, (head, body, lim, _) in enumerate(cols):
        x = MX + i * (cw + gap)
        box(s, x, y, cw, 4.6)
        text(s, x + 0.25, y + 0.3, cw - 0.5, 0.8, head, size=18, bold=True)
        text(s, x + 0.25, y + 1.15, cw - 0.5, 2.0, body, size=15)
        text(s, x + 0.25, y + 3.4, cw - 0.5, 1.0, [("Gap: ", {"bold": True}), (lim, {})], size=14, color=CONTRA)
    x = MX + 3 * (cw + gap)
    wlast = W - MX - x
    box(s, x, y, wlast, 4.6, fill=INK)
    text(s, x + 0.3, y + 0.3, wlast - 0.6, 0.8, "This work", size=18, bold=True, color=WHITE)
    text(s, x + 0.3, y + 1.0, wlast - 0.6, 3.5, (
        "Check each answer sentence against its passages",
        "Act on the check: answer, qualify, abstain or warn",
        "Compare with a prompt-only abstention control",
        "Measure the checker's error against human labels"), size=14, color=WHITE, space_after=6)
    notes(s, """Related work falls into three groups. Self-RAG and CRAG change the model or add retrieval steps.
    RAGAS, ARES, FActScore and ALCE measure faithfulness but do not act on it. Joren et al. gate answers on whether
    the context is sufficient, before generation. My check is post-hoc on the answer itself, works with any
    generator, and is compared against the cheapest alternative: just telling the model to abstain. The full
    comparison table is in the paper.""")


def s_pipeline(d: Deck):
    s = d.slide("The system retrieves, answers with citations, checks, then decides")
    y, h = 2.2, 1.3
    steps = [("Question", "", TINT, INK), ("Retrieve", "top-3 passages\ndense or hybrid", TINT, INK),
             ("Generate", "≤ 4 sentences,\neach cites [P#]", TINT, INK),
             ("Validate", "label every\nsentence", INK, WHITE), ("Policy", "support score s\nthresholds τ", INK, WHITE)]
    bw, gap = 1.7, 0.38
    xs = []
    for i, (head, sub, fill, col) in enumerate(steps):
        x = MX + i * (bw + gap)
        xs.append(x)
        box(s, x, y, bw, h, fill=fill)
        text(s, x + 0.15, y + 0.17, bw - 0.3, 0.45, head, size=18, bold=True, color=col, align=PP_ALIGN.CENTER)
        if sub:
            text(s, x + 0.1, y + 0.62, bw - 0.2, 0.65, tuple(sub.split("\n")), size=13, color=col,
                 align=PP_ALIGN.CENTER, space_after=0)
        if i:
            arrow(s, x - gap + 0.04, y + h / 2, x - 0.04, y + h / 2)
    xo = MX + 5 * (bw + gap) - 0.1
    arrow(s, xo - gap + 0.1, y + h / 2, xo + 0.02, y + h / 2)
    for i, (lbl, col) in enumerate((("answer", ANSWER), ("qualify", QUALIFY), ("abstain", ABSTAIN),
                                    ("warn", WARN))):
        chip(s, xo + 0.1, y - 0.55 + i * 0.6, lbl, col, w=1.35, size=14)
    text(s, xs[3], y + h + 0.15, 2 * bw + gap, 0.4, "active in configurations B and C only", size=13,
         color=MUTED, italic=True, align=PP_ALIGN.CENTER)
    facts = [("Ingestion", "PyMuPDF, column-aware reading order; headers, tables and reference lists removed; "
              "~220-word chunks with page numbers"),
             ("Generator", "uses only the passages and ends every sentence with the passage IDs it relies on"),
             ("Validator", "a separate call; also flags passages that contradict each other on the point asked")]
    for i, (k, v) in enumerate(facts):
        text(s, MX, 4.55 + i * 0.62, W - 2 * MX, 0.6, [(k + ": ", {"bold": True}), (v, {})], size=15)
    notes(s, """Here is the answering path. PDFs are parsed page by page, in column order, and cleaned. The
    retriever returns three passages, numbered P1 to P3. The generator writes at most four sentences and must cite
    a passage at the end of each. Then the two dark boxes: a separate validator call labels every sentence, and a
    policy turns those labels into one of four outcomes. The baseline configurations skip the dark boxes and show
    the answer directly.""")


def s_validator(d: Deck):
    s = d.slide("Each sentence gets a label; the support score decides the outcome")
    labels = [("supported", SUP, "every claim is stated in the cited passages"),
              ("partially supported", PART, "some of the claim is there, some is not"),
              ("unsupported", UNSUP, "the passages do not say this"),
              ("contradicted", CONTRA, "the passages say the opposite")]
    for i, (lbl, col, desc) in enumerate(labels):
        yy = 1.7 + i * 0.68
        chip(s, MX, yy, lbl, col, w=2.45, size=14)
        text(s, MX + 2.65, yy + 0.04, 3.5, 0.5, desc, size=15)
    boxed_text(s, MX, 4.6, 6.0, 1.55, (
        [("Support score  ", {"bold": True}), ("s = supported sentences / all sentences", {})],
        [("If the validator's output cannot be parsed, the answer is shown unchanged (fail-open), so "
          "checker failures cannot inflate abstention.", {"size": 13, "color": MUTED})]), size=17)
    # threshold scale
    x0, x1, yb = 7.3, W - MX, 2.55
    span = x1 - x0
    for (a, b, lbl, col) in ((0, 0.5, "abstain", ABSTAIN), (0.5, 0.93, "qualify", QUALIFY),
                             (0.93, 1.0, "", ANSWER)):
        box(s, x0 + a * span, yb, (b - a) * span, 0.6, fill=col, radius=0.0, shape=MSO_SHAPE.RECTANGLE)
        if lbl:
            text(s, x0 + a * span, yb + 0.12, (b - a) * span, 0.4, lbl, size=15, bold=True, color=WHITE,
                 align=PP_ALIGN.CENTER)
    text(s, x0 + 0.86 * span, yb - 0.45, 0.14 * span + 0.2, 0.4, "answer", size=15, bold=True, color=ANSWER,
         align=PP_ALIGN.RIGHT)
    for v, lab, al, dx in ((0, "s = 0", PP_ALIGN.LEFT, 0), (0.5, "τ = 0.5", PP_ALIGN.CENTER, -0.6),
                           (1.0, "τ_high = 1", PP_ALIGN.RIGHT, -1.2)):
        text(s, x0 + v * span + dx, yb + 0.7, 1.2, 0.35, lab, size=13, color=MUTED, align=al)
    text(s, x0, 1.7, span, 0.5, "Answer policy", size=18, bold=True)
    boxed_text(s, x0, 3.8, span, 1.2, [("Conflict flag ", {"bold": True, "color": WARN}),
                                       ("→ warn: show the answer with a warning that the sources disagree", {})],
               size=15)
    text(s, x0, 5.25, span, 0.9, "Qualify keeps only the supported sentences. Thresholds were fixed before "
         "the experiments; τ is swept for the risk–coverage curve.", size=14, color=MUTED)
    notes(s, """The validator gives each sentence one of four labels. The support score s is just the fraction of
    sentences that are fully supported. The policy: if the passages conflict, warn. If every sentence is supported,
    answer. If at least half are, show only the supported sentences. Below half, abstain. The thresholds were set
    before any experiment ran. And if the validator returns garbage, we show the answer unchanged, so a broken
    checker can never make the system look more cautious than it is.""")


def s_retrieval(d: Deck):
    s = d.slide("Hybrid retrieval fuses a lexical and a dense ranking")
    cards = [("Dense", "bge-small-en-v1.5 bi-encoder; exact FAISS inner-product index on normalised vectors "
              "(cosine similarity)", "finds paraphrases"),
             ("BM25", "Lexical scoring with k₁ = 1.5, b = 0.75", "finds exact terms, names and numbers"),
             ("Fusion (RRF)", "RRF(d) = Σ 1 / (60 + rank_r(d)) over the top 50 of each list; "
              "no score calibration needed", "Cormack et al. 2009")]
    cw, y, gap = 3.0, 1.75, 0.55
    for i, (head, body, foot) in enumerate(cards):
        x = MX + i * (cw + gap)
        box(s, x, y, cw, 3.1, fill=INK if i == 2 else TINT)
        col = WHITE if i == 2 else INK
        text(s, x + 0.3, y + 0.3, cw - 0.6, 0.5, head, size=19, bold=True, color=col)
        text(s, x + 0.3, y + 0.95, cw - 0.6, 1.5, body, size=15, color=col)
        text(s, x + 0.3, y + 2.5, cw - 0.6, 0.4, foot, size=13, italic=True, color="AEB6BF" if i == 2 else MUTED)
        if i == 1:
            text(s, x - gap, y + 1.25, gap, 0.6, "+", size=28, bold=True, color=MUTED, align=PP_ALIGN.CENTER)
        if i == 2:
            arrow(s, x - gap + 0.06, y + 1.55, x - 0.06, y + 1.55)
    xr = MX + 3 * (cw + gap)
    arrow(s, xr - gap + 0.06, y + 1.55, xr - 0.06, y + 1.55)
    box(s, xr, y + 0.75, W - MX - xr, 1.6, fill=TINT)
    text(s, xr + 0.15, y + 0.9, W - MX - xr - 0.3, 1.4, ([("Top 3", {"bold": True})], "P1, P2, P3",
                                                        "to the generator"),
         size=15, align=PP_ALIGN.CENTER, space_after=2)
    text(s, MX, 5.3, W - 2 * MX, 1.2,
         "Configurations A, A′ and B use dense retrieval only; D and C use the hybrid. Recall@k and MRR of the gold "
         "passages are measured separately (experiment E1).", size=15, color=MUTED)
    notes(s, """Dense retrieval catches paraphrases but can miss exact names and numbers; BM25 does the opposite.
    Reciprocal rank fusion merges the two rankings using only ranks, so no score calibration is needed. The top three
    passages go to the generator. Experiment E1 measures retrieval on its own, before any generation.""")


def s_design(d: Deck):
    s = d.slide("Five configurations separate the effect of retrieval from the effect of checking")
    gx, gy, cw, ch = MX + 2.2, 2.05, 3.0, 1.55
    text(s, gx, gy - 0.5, cw, 0.4, "Dense retrieval", size=16, bold=True, align=PP_ALIGN.CENTER)
    text(s, gx + cw + 0.25, gy - 0.5, cw, 0.4, "Hybrid retrieval", size=16, bold=True, align=PP_ALIGN.CENTER)
    text(s, MX, gy + 0.55, 2.0, 0.5, "No check", size=16, bold=True)
    text(s, MX, gy + ch + 0.25 + 0.55, 2.0, 0.5, "Validator + policy", size=16, bold=True)
    cells = [("A", "baseline RAG", 0, 0), ("D", "hybrid only", 1, 0), ("B", "check only", 0, 1), ("C", "hybrid + check", 1, 1)]
    for name, sub, cx, cy in cells:
        x, y = gx + cx * (cw + 0.25), gy + cy * (ch + 0.25)
        box(s, x, y, cw, ch, fill=CFG_COLORS[name] if name in "BC" else TINT)
        col = WHITE if name in "BC" else INK
        text(s, x, y + 0.2, cw, 0.7, name, size=34, bold=True, color=col, align=PP_ALIGN.CENTER)
        text(s, x, y + 0.95, cw, 0.4, sub, size=14, color=col, align=PP_ALIGN.CENTER)
    xa = gx + 2 * (cw + 0.25) + 0.35
    box(s, xa, gy, W - MX - xa, ch, fill=TINT, line=PART)
    text(s, xa, gy + 0.2, W - MX - xa, 0.7, "A′", size=34, bold=True, color=PART, align=PP_ALIGN.CENTER)
    text(s, xa + 0.2, gy + 0.95, W - MX - xa - 0.4, 0.5, "dense + prompt-only abstention", size=14,
         align=PP_ALIGN.CENTER)
    text(s, xa, gy + ch + 0.25, W - MX - xa, 1.6,
         "Control: is an instruction (“reply INSUFFICIENT_EVIDENCE”) enough, without a separate check?",
         size=14, color=MUTED)
    text(s, MX, 5.75, W - 2 * MX, 0.8,
         "Same code, prompts, models and questions in all five; paired comparisons use the exact McNemar test.",
         size=15, color=MUTED)
    notes(s, """The design is a two-by-two over retrieval and checking, plus one control. A is baseline RAG. B adds
    the check. D adds hybrid retrieval. C has both. So B versus A isolates the check, D versus A isolates retrieval.
    A-prime is the important control: the same dense retrieval, but the prompt simply tells the model to say
    insufficient evidence. If A-prime does as well as B, the separate check is not worth its cost.""")


def s_data(d: Deck):
    ac = author_check()
    s = d.slide("Corpus and a rule-screened, author-checked test set" if ac else "Corpus and a rule-screened test set")
    c = corpus_numbers()
    stats = [(str(c["papers"]), "open-access papers\non RAG and hallucination"),
             (str(c["passages"]), "clean passages\n(~220 words each)"),
             (str(c["median_words"]), "median words\nper passage")]
    for i, (num, lab) in enumerate(stats):
        x = MX + i * 2.05
        text(s, x, 1.6, 1.95, 0.9, num, size=44, bold=True, color=INK)
        text(s, x, 2.55, 1.95, 0.8, tuple(lab.split("\n")), size=13, color=MUTED, space_after=0)
    text(s, MX, 3.6, 6.0, 2.8, (
        [("Drafted, screened under written rules" + (", checked by the author. " if ac else ". "), {"bold": True}),
         ("A second model checks each candidate against its evidence passages and accepts, edits or rejects it"
          + (f"; I then checked every kept question against its evidence and kept {'all ' if ac[0] == ac[1] else ''}"
             f"{ac[0]}{'' if ac[0] == ac[1] else f' of {ac[1]}'}." if ac else ". Only accepted questions are used."),
          {})],
        [("Unanswerable ", {"bold": True}), ("candidates are dropped automatically if the drafting model finds an "
                                             "answer in the top 5 hybrid passages.", {})],
        [("Conflict ", {"bold": True}), ("questions pair a real passage with a short injected note that states an "
                                         "incompatible answer (RGB-style); the notes are synthetic and disclosed.", {})]),
        size=15, space_after=10)
    counts, final = testset_numbers()
    types = [("single", "Single-passage"), ("multi", "Multi-passage"), ("unanswerable", "Unanswerable"),
             ("conflict", "Conflicting evidence")]
    total = sum(counts.get(t, 0) for t, _ in types)
    xb, yb, wb = 7.4, 1.65, W - MX - 7.4
    text(s, xb, yb, wb, 0.4, "Accepted questions" if final else "Test set (targets)", size=18, bold=True)
    for i, ((t, lab), col) in enumerate(zip(types, (SUP, "1F618D", ABSTAIN, WARN))):
        yy = yb + 0.65 + i * 0.85
        n = counts.get(t, 0)
        text(s, xb, yy, 2.6, 0.4, lab, size=15)
        bar = (wb - 3.4) * n / max(1, max(counts.values()))
        box(s, xb + 2.6, yy + 0.02, max(bar, 0.05), 0.36, fill=col, radius=0.15)
        text(s, xb + 2.7 + bar, yy, 0.7, 0.4, str(n), size=15, bold=True)
    note = (f"{total} questions after screening" + (" and the author's check." if ac else ".") if final else
            f"Targets: {total} questions. [pending] final counts after the human review.")
    text(s, xb, yb + 4.15, wb, 0.6, note, size=14, color=MUTED if final else PENDING, bold=not final)
    notes(s, f"""The corpus is {c['papers']} open-access papers about RAG and hallucination: 14 from arXiv and one
    CC-BY journal article, each checked against its title before download. Extraction gives {c['passages']} clean
    passages. Questions were drafted from sampled passages and then screened against their evidence by a second,
    larger model under written rules: standalone wording, answer fully in the evidence, both passages needed
    for multi-passage, a real contradiction for conflict. All decisions are released.{" I then checked every kept "
    "question myself against its gold answer and evidence, and kept all of them." if ac and ac[0] == ac[1] else ""} There are four types: single-passage, multi-passage, unanswerable, and conflicting evidence,
    where I inject a short note that contradicts the paper, as in the RGB benchmark.""")


def s_models(d: Deck):
    s = d.slide("Everything runs locally on a laptop CPU, reproducibly")
    m = model_names()
    rows = [["Role", "Model", "Why"],
            ["Generator", "Qwen3-4B-Instruct-2507", "fits the CPU budget"],
            ["Validator", "Qwen3-4B-Instruct-2507", "separate call, same model"],
            ["Judge", "Gemma 3 4B", "different family from the system"],
            ["Question drafter", "Qwen3-8B", "drafts only; screened, author-checked"]]
    assert m["generator"].startswith("qwen3-4b") and m["judge"].startswith("gemma3-4b"), "config changed"
    table(s, MX, 1.7, 7.2, rows, [1.9, 2.9, 2.4], size=14, row_h=0.55)
    facts = [("Hardware", "Intel i7-10850H, 16 GB RAM, no GPU"),
             ("Serving", "Ollama; 4-bit weights pinned by SHA\u2011256"),
             ("Determinism", "temperature 0, fixed seed"),
             ("Logs", "every call cached, so every number can be regenerated")]
    x = MX + 7.7
    for i, (k, v) in enumerate(facts):
        yy = 1.7 + i * 1.08
        circle(s, x, yy + 0.05, 0.5, str(i + 1), size=14)
        text(s, x + 0.7, yy, W - MX - x - 0.7, 1.0, ([(k, {"bold": True})], v), size=15, space_after=2)
    main = js(RES / "metrics/main.json")
    lat = {c: main[c]["latency_s"]["median"] for c in ORDER}
    text(s, MX, 4.75, 7.2, 0.4, "Median time per answer on this laptop", size=15, bold=True)
    tw = (7.2 - 4 * 0.12) / 5
    for i, c in enumerate(ORDER):
        x = MX + i * (tw + 0.12)
        box(s, x, 5.2, tw, 0.85, fill=TINT)
        circle(s, x + 0.12, 5.415, 0.42, CFG_NAMES[c], fill=CFG_COLORS[c],
               color=INK if c == "D" else WHITE, size=13)
        tb = text(s, x + 0.62, 5.2, tw - 0.66, 0.85, f"{lat[c]:.0f}\u00a0s", size=18, bold=True,
                  anchor=MSO_ANCHOR.MIDDLE)
        tb.text_frame.word_wrap = False
    ratio = min(lat["B"] / lat["A"], lat["C"] / lat["D"])
    text(s, MX, 6.2, 7.2, 0.4, f"The validator's extra call makes an answer {ratio:.1f}–"
         f"{max(lat['B'] / lat['A'], lat['C'] / lat['D']):.1f}× slower (B vs. A, C vs. D).",
         size=13, color=MUTED)
    notes(s, """All models run on my laptop through Ollama, with no GPU. The generator and validator are
    Qwen3-4B; the judge is Gemma 3 4B, from a different model family, so the system is not grading its own
    output. Weights are pinned by hash, temperature is zero, and every call is cached, so all results can be
    regenerated from the logs. On this laptop an answer takes about a minute and a quarter without the check, and
    the validator's extra call more than doubles that, to almost three minutes.""")


def s_metrics(d: Deck):
    s = d.slide("Metrics judge reliability together with coverage")
    cards = [("Coverage", "|answered| / |all questions|", SUP),
             ("Accuracy", "correct answers / all answerable questions", "1F618D"),
             ("Unsupported-answer risk", "answers with any non-supported sentence / answered questions", CONTRA),
             ("Evidence support", "supported sentences / sentences shown", SUP),
             ("Abstention quality", "precision, recall, F1 on unanswerable; false-abstention rate on answerable", ABSTAIN),
             ("AURC", "area under the risk–coverage curve as τ varies (lower is better)", PART)]
    cw, ch = (W - 2 * MX - 0.6) / 3, 1.45
    for i, (head, body, col) in enumerate(cards):
        x, y = MX + (i % 3) * (cw + 0.3), 1.65 + (i // 3) * (ch + 0.3)
        box(s, x, y, cw, ch)
        circle(s, x + 0.25, y + 0.28, 0.3, "", fill=col)
        text(s, x + 0.7, y + 0.22, cw - 0.9, 0.45, head, size=16, bold=True)
        text(s, x + 0.25, y + 0.75, cw - 0.5, 0.65, body, size=13)
    text(s, MX, 5.2, W - 2 * MX, 1.3, (
        [("Statistics: ", {"bold": True}), ("95% bootstrap CIs over questions (10,000 resamples); exact McNemar for "
                                            "paired configurations; Cohen's κ for validator and judge vs. my labels.", {})],
        [("The judge ", {"bold": True}), ("labels every shown sentence and grades the answer against the verified "
                                          "reference; a conflict answer is correct only if it reports the conflict.", {})]),
        size=14, space_after=8)
    notes(s, """Six measures. Coverage and risk are the main pair. Risk is over answered questions only. Accuracy
    is over all answerable questions, so abstaining on a question you could answer costs accuracy. AURC summarises
    the whole trade-off curve. Every proportion has a bootstrap confidence interval, and configurations are compared
    on the same questions with McNemar's exact test. Finally, I label a random sample of sentences myself to measure
    how often the validator and the judge agree with a human.""")


def s_e1(d: Deck):
    s = d.slide("RQ1 · Does hybrid retrieval find the gold evidence?")
    e1 = js(RES / "e1_retrieval.json")
    if not e1:
        pending(s, MX, 1.7, W - 2 * MX, 4.5, "results/e1_retrieval.json",
                "Recall@k curves (k = 1, 3, 5, 10, 20) for dense, BM25 and hybrid retrieval, with Recall@3 and MRR "
                "called out, since 3 is the number of passages the generator sees.")
        notes(s, "[pending] Retrieval results are not available yet.")
        return
    o = e1["overall"]
    ks = [k for k in (1, 3, 5, 10, 20) if f"recall@{k}" in o["vector"]]
    cd = CategoryChartData()
    cd.categories = [f"k={k}" for k in ks]
    modes = (("vector", "Dense", "1F618D"), ("bm25", "BM25", "85929E"), ("hybrid", "Hybrid (RRF)", SUP))
    for mode, lab, _ in modes:
        cd.add_series(lab, [round(100 * o[mode][f"recall@{k}"]["mean"], 1) for k in ks])
    gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(MX), Inches(1.55), Inches(7.6), Inches(4.9), cd)
    ch = gf.chart
    style_chart(ch)
    ch.has_title = True
    ch.chart_title.text_frame.text = "Recall@k of gold passages (%)"
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
    gridlines(ch.value_axis)
    ch.value_axis.maximum_scale, ch.value_axis.minimum_scale = 100, 0
    for ser, (_, _, col) in zip(ch.plots[0].series, modes):
        ser.format.line.color.rgb = rgb(col)
        ser.format.line.width = Pt(2.5)
        ser.marker.style = XL_MARKER_STYLE.CIRCLE
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = rgb(col)
        ser.marker.format.line.color.rgb = rgb(col)
        ser.smooth = False
    x = MX + 8.0
    text(s, x, 1.7, W - MX - x, 0.4, f"At k = 3 (what the generator sees), n = {e1['n_questions']}", size=15,
         bold=True)
    for i, (mode, lab, col) in enumerate(modes):
        yy = 2.3 + i * 1.15
        text(s, x, yy, 2.0, 0.9, pct(o[mode]["recall@3"]), size=36, bold=True, color=col)
        text(s, x + 2.05, yy + 0.1, W - MX - x - 2.05, 0.9,
             (lab, f"95% CI {pct_ci(o[mode]['recall@3']).split(' ', 1)[-1]} · MRR {o[mode]['mrr']['mean']:.2f}"),
             size=13, color=MUTED, space_after=2)
    pr = e1.get("paired", {})

    def diff(key: str) -> str:
        d = pr.get(key)
        if not d:
            return "n/a"
        lo, hi = (100 * v for v in d["ci95"])
        pval = "p < 0.001" if d["p"] < 0.001 else f"p = {d['p']:.3f}" if d["p"] < 0.01 else f"p = {d['p']:.2f}"
        return f"{100 * d['diff']:+.1f} points (95% CI {lo:.1f} to {hi:.1f}, {pval})"

    notes(s, f"""Recall at 3, which is what the generator sees: dense {pct(o['vector']['recall@3'])}, BM25
    {pct(o['bm25']['recall@3'])}, hybrid {pct(o['hybrid']['recall@3'])}, on {e1['n_questions']} questions with
    gold passages. Hybrid versus dense: {diff('hybrid-minus-vector.recall@3')}, so the answer to RQ1 is yes. But
    BM25 alone beats hybrid (hybrid minus BM25: {diff('hybrid-minus-bm25.recall@3')}). The gap is in single-passage questions. Our
    questions were written from the passages and name their source paper, which favours exact term matching, and
    equal-weight fusion lets the weaker dense list push good BM25 hits out of the top three. C and D use the
    hybrid retriever fixed before this measurement, so the end-to-end results measure that retriever.""")


def s_failures(d: Deck):
    s = d.slide("RQ1 · Every failed answer of D and C is a retrieval miss")
    fa = js(RES / "metrics/failure_analysis.json")
    if not fa or "D" not in fa:
        pending(s, MX, 1.7, W - 2 * MX, 4.5, "results/metrics/failure_analysis.json",
                "why answerable questions fail, and the accuracy ceiling with more passages.")
        notes(s, "[pending] Failure analysis is not available yet.")
        return
    D, C = fa["D"], fa["C"]
    ks = sorted(D["ceiling_at_k"], key=int)
    acc = D["n_acceptable"] / D["n_answerable"]
    k10 = (js(RES / "metrics/extra_runs.json") or {}).get("D_k10")
    k10v = k10.get("audit", k10) if k10 else None   # audited values where the judge was corrected
    bars = [(f"k = {D['top_k']}\nmeasured", 100 * acc, True)]
    for k in ks:
        if k10v and int(k) == k10["top_k"]:
            bars.append((f"k = {k}\nmeasured", 100 * k10v["summary"]["accuracy_answerable"]["mean"], True))
        bars.append((f"k = {k}\nceiling", 100 * D["ceiling_at_k"][k], False))
    cd = CategoryChartData()
    cd.categories = [b[0] for b in bars]
    cd.add_series("D", [round(b[1], 1) for b in bars])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(MX), Inches(1.55), Inches(7.2), Inches(4.6), cd)
    ch = gf.chart
    style_chart(ch, legend=False)
    ch.has_title = True
    ch.chart_title.text_frame.text = "Accuracy of D on answerable questions (%)"
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
    gridlines(ch.value_axis)
    ch.value_axis.maximum_scale, ch.value_axis.minimum_scale = 100, 0
    plot = ch.plots[0]
    plot.gap_width = 60
    plot.has_data_labels = True
    plot.data_labels.number_format, plot.data_labels.number_format_is_linked = '0.0"%"', False
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.font.size = Pt(13)
    plot.data_labels.font.bold = True
    for pt, (_, _, measured) in zip(plot.series[0].points, bars):
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = rgb(SUP if measured else "A9DFBF")
        if not measured:
            pt.format.line.color.rgb = rgb(SUP)
            pt.format.line.dash_style = MSO_LINE.DASH
    text(s, MX, 6.25, 7.2, 0.6,
         "Ceiling = measured accuracy + failed questions whose gold passage is within the top k (an upper bound). "
         + (f"k = {k10['top_k']} measured in an extra run after the freeze; the judge said "
            f"{100 * k10['summary']['accuracy_answerable']['mean']:.1f}%, {len(k10v.get('corrections', []))} judge "
            "errors corrected." if k10 else "Longer contexts cost CPU time and can bury evidence (Liu et al. 2024)."),
         size=11, color=MUTED, italic=True)
    x = MX + 7.7
    wr = W - MX - x
    seen = D["accuracy_gold_seen"]
    f = D["failed"]
    stats = [(f"{seen['acceptable']} / {seen['n']}", SUP,
              "answered correctly when a gold passage reached the generator (C and D alike)"),
             (f"0 of {f['n']}" if f["gold_seen"] == 0 else f"{f['gold_seen']} of {f['n']}", CONTRA,
              f"failures of D had a gold passage in its {D['top_k']} passages ({f['declined']} declined, "
              f"{f['answered_wrong']} wrong)"),
             (f"{f['gold_within_10']} of {f['n']}", "1F618D",
              "of those failures have a gold passage in the hybrid top 10"
              + (f"; with k = {k10['top_k']}, D answered all {k10v['answerable']['base_failed_now_correct']}"
                 if k10 and k10v["answerable"]["base_failed_now_correct"] == f["gold_within_10"] else ""))]
    for i, (big, col, cap) in enumerate(stats):
        y = 1.7 + i * 1.45
        text(s, x, y, wr, 0.7, big, size=36, bold=True, color=col)
        text(s, x, y + 0.72, wr, 0.6, cap, size=14, color=MUTED)
    if k10:
        lat = k10["summary"]["latency_s"]["median"] / js(RES / "metrics/main.json")["D"]["latency_s"]["median"]
        text(s, x, 6.05, wr, 0.5,
             [("Cost: ", {"bold": True}),
              (f"{lat:.1f}× the latency; lost {k10v['answerable']['base_correct_now_wrong']} correct answer", {})],
             size=14)
    else:
        text(s, x, 6.05, wr, 0.5,
             [("C: ", {"bold": True}),
              (f"{100 * C['n_acceptable'] / C['n_answerable']:.1f}% measured, ceiling "
               f"{100 * C['ceiling_at_k']['10']:.1f}% at k = 10", {})], size=14)
    notes(s, f"""This is a post-hoc look at why answerable questions fail. Whenever a gold passage was among the
    {D['top_k']} passages the generator saw, C and D answered all {seen['n']} such questions correctly. So the
    generator is not the bottleneck. D failed {f['n']} answerable questions, {f['declined']} by declining and
    {f['answered_wrong']} with a wrong answer, and none of them had a gold passage in its context. Using the same
    hybrid ranking from E1, {f['gold_within_5']} of the {f['n']} have a gold passage in the top 5,
    {f['gold_within_10']} in the top 10 and {f['gold_within_20']} in the top 20. If each of those were then answered
    correctly, D's accuracy would rise from {100 * acc:.1f}% to {100 * D['ceiling_at_k']['10']:.1f}% at k = 10. That
    is an upper bound: a longer prompt costs CPU time and models can miss evidence in the middle of a long context.""")
    if k10:
        ka, kj = k10v["answerable"], k10["summary"]["accuracy_answerable"]["mean"]
        s.notes_slide.notes_text_frame.text += (
            f" We then measured it, in an extra run after the freeze: D with {k10['top_k']} passages. The judge rated "
            f"{100 * kj:.1f}% correct, but checking every question whose outcome changed found "
            f"{len(k10v.get('corrections', []))} judge errors, a wrong method name and a conflict answer that did "
            f"not mention the conflict. Corrected, accuracy is "
            f"{100 * k10v['summary']['accuracy_answerable']['mean']:.1f}%: D recovered {ka['base_failed_now_correct']} "
            f"questions and lost {ka['base_correct_now_wrong']}, which it declined although its gold passage was there "
            f"(McNemar p = {k10v['paired_vs_base']['acceptable']['p_value']:.2f}, so not significant on 62 questions). "
            f"The price is {lat:.1f} times the latency.")


def s_main(d: Deck):
    s = d.slide("RQ2 · The check halves measured risk but costs correct answers")
    m = js(RES / "metrics/main.json")
    pt = js(RES / "metrics/paired_tests.json") or {}
    if not m:
        pending(s, MX, 1.7, W - 2 * MX, 4.5, "results/metrics/main.json",
                "coverage, accuracy on answerable questions and unsupported-answer risk for A, A′, B, D and C side "
                "by side, with 95% confidence intervals and latency per question.")
        notes(s, "[pending] End-to-end results are not available yet.")
        return
    cfgs = [c for c in ORDER if c in m]
    cd = CategoryChartData()
    cd.categories = [CFG_NAMES[c] for c in cfgs]
    series = (("coverage", "Coverage", "1F618D"), ("accuracy_answerable", "Accuracy (answerable)", SUP),
              ("risk_unsupported", "Unsupported-answer risk", CONTRA),
              ("risk_unsupported_excl_absence", "Risk without absence statements", "AAB7B8"))
    for key, lab, _ in series:
        cd.add_series(lab, [round(100 * m[c][key]["mean"], 1) for c in cfgs])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(MX), Inches(1.5), Inches(8.2), Inches(5.0), cd)
    ch = gf.chart
    style_chart(ch)
    gridlines(ch.value_axis)
    ch.value_axis.maximum_scale, ch.value_axis.minimum_scale = 100, 0
    plot = ch.plots[0]
    plot.gap_width, plot.overlap = 60, -10
    plot.has_data_labels = True
    plot.data_labels.number_format, plot.data_labels.number_format_is_linked = '0"%"', False
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.font.size = Pt(10)
    for ser, (_, _, col) in zip(plot.series, series):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = rgb(col)
    rows = [["Config", "Abst. F1", "Latency"]]
    for c in cfgs:
        f1 = m[c]["abstention"]["f1"]
        rows.append([CFG_NAMES[c], "–" if f1 != f1 else f"{f1:.2f}", f"{m[c]['latency_s']['median']:.0f} s"])
    table(s, MX + 8.6, 1.6, W - 2 * MX - 8.6, rows, [1.2, 1.3, 1.43], size=13, row_h=0.42)
    ab = pt.get("A_vs_B", {})
    if ab:
        def pv(x: float) -> str:
            return "p < 0.001" if x < 0.001 else f"p = {x:.3f}"
        boxed_text(s, MX + 8.6, 4.3, W - 2 * MX - 8.6, 2.1, (
            [("A → B (paired): ", {"bold": True})],
            f"{ab['unsupported']['only_first']} fewer unsupported answers ({pv(ab['unsupported']['p_value'])})",
            f"{ab['acceptable']['only_first']} fewer correct answers ({pv(ab['acceptable']['p_value'])})",
            "Without absence statements: no difference"), size=13, pad=0.15)
    notes(s, """Here are the end-to-end results. Baseline RAG, A, gives an answer with at least one sentence the judge
    does not call supported 16 percent of the time. The check in B halves that to 8 percent, and the paired test is
    significant: six questions improve and none get worse. But it also costs seven correct answers, so accuracy on
    answerable questions drops from 79 to 69 percent. The prompt-only control A-prime gets the same risk by simply
    declining more, and it loses even more correct answers. Hybrid retrieval is the clear win: D is the most
    accurate, and C, hybrid plus the check, has the lowest risk at 84 percent accuracy. The grey bars are the
    important caveat, which I explain on the next slide: if you ignore sentences that say 'the passages do not
    mention X', the risk is 1 to 4 percent everywhere and no configuration differs. The check also more than doubles
    latency, from about 72 to 157 seconds per question on this laptop.""")


def s_rc(d: Deck):
    s = d.slide("RQ4 · The risk–coverage trade-off")
    rc = js(RES / "metrics/risk_coverage.json")
    if not rc:
        pending(s, MX, 1.7, W - 2 * MX, 4.5, "results/metrics/risk_coverage.json",
                "risk–coverage curves of B and C as the threshold τ sweeps from 0 to 1, with every configuration's "
                "operating point and the area under each curve (AURC).")
        notes(s, "[pending] Risk–coverage results are not available yet.")
        return
    cd = XyChartData()
    cols = []
    for c in ("B", "C"):
        if c in rc["curves"]:
            cur = rc["curves"][c]["unsupported"]
            ser = cd.add_series(f"{CFG_NAMES[c]} sweep (AURC {cur['aurc']:.3f})")
            for x, y in zip(cur["coverage"], cur["risk"]):
                ser.add_data_point(round(100 * x, 2), round(100 * y, 2))
            cols.append(CFG_COLORS[c])
    for c, p in rc["operating_points"].items():
        ser = cd.add_series(f"{CFG_NAMES[c]} (operating point)")
        ser.add_data_point(round(100 * p["coverage"], 2), round(100 * p["risk_unsupported"], 2))
        cols.append(CFG_COLORS[c])
    gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, Inches(MX), Inches(1.5), Inches(8.6),
                            Inches(5.0), cd)
    ch = gf.chart
    style_chart(ch, size=11)
    gridlines(ch.value_axis)
    ch.value_axis.minimum_scale, ch.category_axis.minimum_scale = 0, 0
    ch.category_axis.maximum_scale = 100
    ch.category_axis.minimum_scale = 40
    ch.value_axis.has_title = ch.category_axis.has_title = True
    ch.value_axis.axis_title.text_frame.text = "Unsupported-answer risk (%)"
    ch.category_axis.axis_title.text_frame.text = "Coverage (%)"
    n_curves = sum(c in rc["curves"] for c in ("B", "C"))
    for i, (ser, col) in enumerate(zip(ch.plots[0].series, cols)):
        ser.format.line.color.rgb = rgb(col)
        ser.format.line.width = Pt(2.25)
        ser.smooth = False
        if i >= n_curves:
            ser.format.line.fill.background()
            ser.marker.style = XL_MARKER_STYLE.CIRCLE
            ser.marker.size = 10
            ser.marker.format.fill.solid()
            ser.marker.format.fill.fore_color.rgb = rgb(col)
    text(s, MX + 9.0, 1.7, W - 2 * MX - 9.0, 4.5, (
        [("How to read it: ", {"bold": True}), ("each step is a threshold τ. Moving left, the system answers less "
                                                "and, if the score ranked answers well, risk would fall.", {})],
        [("What happens: ", {"bold": True}), ("withholding answers with no supported sentence helps; a stricter τ "
                                              "only lowers coverage.", {})],
        [("Lower and further right is better.", {"bold": True})]), size=15, space_after=12)
    notes(s, """This is the risk-coverage view. Each step is a value of the threshold tau, applied by withholding answers
    whose support score is below it. If the support score were a good signal, the curves would fall as we move left.
    They don't: for B, withholding answers with no supported sentence takes the risk from 16 to 11 percent, but
    going all the way to tau equal to one only cuts coverage to 42 percent, and the risk is still about 13 percent.
    C's curve lies below B's, with an area under the curve of 0.090 against 0.123, because hybrid retrieval
    gives better answers to start with. The operating points of B and C are below their curves because the policy
    also qualifies answers by deleting flagged sentences, and that, not abstention, gives the last few points.""")


def s_e5(d: Deck):
    s = d.slide("RQ3 and E5 · Abstention works, conflicts fail, and the checkers miss errors")
    m = js(RES / "metrics/main.json")
    e5 = js(RES / "metrics/e5_agreement.json")
    half = (W - 2 * MX - 0.5) / 2
    if m:
        rows = [["Config", "Abst. P", "Abst. R", "Conflict recall"]]
        for c in [c for c in ORDER if c in m]:
            a = m[c]["abstention"]
            f = lambda v: "–" if v != v else f"{100 * v:.0f}%"  # noqa: E731
            rows.append([CFG_NAMES[c], f(a["precision"]), f(a["recall"]), pct(m[c]["conflict"]["recall"])])
        text(s, MX, 1.6, half, 0.4, "Unanswerable and conflicting questions", size=16, bold=True)
        table(s, MX, 2.1, half, rows, [1.3, 1.5, 1.5, half - 4.3], size=13, row_h=0.5)
    else:
        pending(s, MX, 1.6, half, 4.6, "results/metrics/main.json",
                "abstention precision and recall on unanswerable questions, and the share of conflict questions "
                "flagged, per configuration.")
    x = MX + half + 0.5
    ref = (e5 or {}).get("human")
    if ref and ref.get("n_sentences"):
        rows = [["vs. human", "Accuracy", "Cohen's κ [95% CI]", "Catches"]]
        for name in ("validator", "judge"):
            r = ref[name]
            k = r["kappa_binary"]
            rows.append([name.capitalize(), f"{100 * r['accuracy_binary']['mean']:.0f}%",
                         f"{k['mean']:.2f} [{k['ci95'][0]:.2f}, {k['ci95'][1]:.2f}]",
                         f"{100 * r['detect_recall']['mean']:.0f}%"])
        text(s, x, 1.6, half, 0.4, f"Checkers vs. human labels (n = {ref['n_sentences']} sentences)",
             size=16, bold=True)
        table(s, x, 2.1, half, rows, [1.45, 1.2, 2.05, half - 4.7], size=13, row_h=0.5)
        text(s, x, 3.65, half, 0.8, "Binary: supported vs. not. \"Catches\": share of not-supported sentences the "
             "checker flags. Labels by the author, blind to both checkers; seven revised after a consistency check.", size=12, color=MUTED)
        ab = ref.get("absence_statements")
        ex = ref.get("excluding_absence_statements")
        if ab and ex:
            jc = ab["judge_label_counts"]
            boxed_text(s, x, 4.55, half, 1.45, (
                [("The judge's blind spot. ", {"bold": True}),
                 (f"Of {ab['n']} true \"the passages do not mention X\" sentences, it called "
                  f"{jc.get('contradicted', 0)} contradicted. Of the other {ex['n_sentences']} sentences it called "
                  f"{ex['judge']['predicted_label_counts'].get('supported', 0)} supported, catching none of the "
                  f"errors I found.", {})],), size=14, pad=0.2)
    else:
        pending(s, x, 1.6, half, 4.6, "results/metrics/e5_agreement.json",
                "accuracy and Cohen's κ of the validator and of the judge against human labels of "
                "150 answer sentences.")
    notes(s, """On the left: every configuration declines all twelve unanswerable questions, even the baseline, so
    abstention recall is 100 percent everywhere and precision only reflects false abstentions on answerable
    questions. Conflicts are the failure: out of 18 conflict questions, the best configuration reports the conflict
    in three. On the right is E5. I labelled 150 answer sentences myself, without seeing either checker's labels, and revised seven after a consistency check.
    The validator agrees with me barely above chance, kappa 0.06, and catches 7 of the 29 sentences I judged not
    fully supported. The judge is worse than chance. The reason is in the box: it calls true statements like 'the
    passages do not mention X' contradicted, and calls almost everything else supported. So the judge's risk numbers
    mostly count those statements, which is why the risk reduction on the previous slide disappears once they are
    removed.""")


def s_conclusion(d: Deck):
    s = d.slide("Conclusion and future work")
    half = (W - 2 * MX - 0.5) / 2
    m = js(RES / "metrics/main.json")
    fa = js(RES / "metrics/failure_analysis.json")
    k10 = (js(RES / "metrics/extra_runs.json") or {}).get("D_k10")
    k10v = k10.get("audit", k10) if k10 else None
    box(s, MX, 1.6, half, 4.8)
    text(s, MX + 0.3, 1.85, half - 0.6, 0.4, "What we found", size=18, bold=True)
    if m:
        text(s, MX + 0.3, 2.45, half - 0.6, 3.8, (
            [("Retrieval matters most: ", {"bold": True}),
             (f"hybrid retrieval gave the most accurate systems ({100 * m['D']['accuracy_answerable']['mean']:.0f}% "
              f"for D vs. {100 * m['A']['accuracy_answerable']['mean']:.0f}% for A).", {})],
            [("The check halves measured risk ", {"bold": True}),
             (f"({100 * m['A']['risk_unsupported']['mean']:.0f}% → {100 * m['B']['risk_unsupported']['mean']:.0f}%), "
              "as a prompt alone does, but loses correct answers and doubles latency.", {})],
            [("4B checkers miss most errors: ", {"bold": True}),
             ("the gains come from deleting true statements about missing information.", {})],
            [("Conflicts are rarely reported: ", {"bold": True}),
             (f"at most {max(round(18 * m[c]['conflict']['recall']['mean']) for c in m)} of 18 questions.", {})],
            *([[("Every failure of D and C is a retrieval miss: ", {"bold": True}),
                (f"10 passages raised accuracy from {100 * m['D']['accuracy_answerable']['mean']:.0f}% to "
                 f"{100 * k10v['summary']['accuracy_answerable']['mean']:.0f}%, 5× slower." if k10 else
                 f"up to {100 * fa['D']['ceiling_at_k']['10']:.0f}% with 10 passages (upper bound).", {})]]
              if fa else [])),
            size=15, space_after=10)
    else:
        text(s, MX + 0.3, 2.45, half - 0.6, 3.8, "[pending] Written from the final results.", size=15,
             color=PENDING, bold=True)
    x = MX + half + 0.5
    text(s, x, 1.85, half, 0.4, "Next steps", size=18, bold=True)
    fw = ["Larger or NLI-based validators that catch content errors",
          "Validate every LLM judge against human labels before trusting it",
          "Compare passages explicitly to surface conflicts",
          "Cheaper long contexts and tuned fusion weights",
          "Real-world conflicts instead of injected notes"]
    for i, f in enumerate(fw):
        y = 2.45 + i * 0.78
        circle(s, x, y + 0.04, 0.42, str(i + 1), size=13)
        text(s, x + 0.6, y, half - 0.6, 0.7, f, size=15, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, """To sum up. RQ1: hybrid retrieval finds the gold evidence more often than dense retrieval and gives the
    most accurate systems. RQ2: the post-hoc check halves the measured unsupported-answer risk, but a simple prompt
    does the same, and both lose correct answers. RQ3: unanswerable questions are declined, conflicts are rarely
    detected. RQ4: the check doubles latency, and a stricter threshold does not buy lower risk. The main lesson comes
    from the human labels: with 4B models, neither the validator nor the judge catches unsupported content reliably, so the
    measured gains are mostly an artefact of how the judge treats 'the passages do not say' sentences. And every
    failure of the hybrid systems was a retrieval miss: with ten passages instead of three, the hybrid system answered 95% of the
    answerable questions correctly instead of 89%, at five times the latency. Next steps are making long contexts
    cheaper and tuning fusion, stronger validators, checking every judge against human labels, and an explicit step
    for conflicts.""")


def s_refs(d: Deck):
    s = d.slide("Key references")
    bib = read_bib(ROOT / "paper/refs.bib")
    keys = ["lewis2020rag", "karpukhin2020dpr", "cormack2009rrf", "chen2024rgb", "asai2024selfrag", "yan2024crag",
            "gao2023alce", "min2023factscore", "es2024ragas", "saadfalcon2024ares", "joren2025sufficient",
            "geifman2017selective", "huang2025survey", "zhang2025mitigation"]
    refs = [f"[{i + 1}] {short_ref(bib[k])}" for i, k in enumerate(keys) if k in bib]
    half = (W - 2 * MX - 0.4) / 2
    mid = (len(refs) + 1) // 2
    text(s, MX, 1.5, half, 5.3, tuple(refs[:mid]), size=11, space_after=6)
    text(s, MX + half + 0.4, 1.5, half, 5.3, tuple(refs[mid:]), size=11, space_after=6)
    notes(s, "Full bibliography (35 entries) in the paper.")


def s_qa(d: Deck):
    s = d.slide("Questions?", dark=True, footer=False)
    ttl = s.shapes.title
    ttl.left, ttl.top, ttl.width = Inches(MX), Inches(1.9), Inches(5.4)
    for r in ttl.text_frame.paragraphs[0].runs:
        r.font.size = Pt(44)
    text(s, MX, 3.2, 5.4, 0.4, "Code, prompts, test set and logs:", size=16, color="AEB6BF")
    link(text(s, MX, 3.6, 5.6, 0.5, REPO_URL.removeprefix("https://"), size=16, bold=True, color=WHITE))
    x = MX
    for lbl, col in (("answer", ANSWER), ("qualify", QUALIFY), ("abstain", ABSTAIN), ("warn", WARN)):
        x += chip(s, x, 4.45, lbl, col, w=1.15, size=13) + 0.15
    text(s, MX, 5.2, 5.4, 1.2, "Ask your own question, or upload a PDF, and see each sentence's label and the "
         "decision the system takes.", size=14, color="AEB6BF")

    cx, cy, cw, ch = 6.5, 0.9, W - MX - 6.5, 5.7
    box(s, cx, cy, cw, ch, fill="243240", radius=0.05)
    text(s, cx + 0.35, cy + 0.3, cw - 0.7, 0.5, "Try it yourself", size=22, bold=True, color=WHITE)
    text(s, cx + 0.35, cy + 0.8, cw - 0.7, 0.4, "Clone the repository; it runs locally, no API key needed.", size=13, color="AEB6BF")
    code = {"font": "Courier New", "size": 12, "color": "A9DFBF"}
    steps = [("Install", ["pip install -r requirements.txt"]),
             ("Get the pinned models", ["bash scripts/setup_models.sh"]),
             ("Build the index", ["python scripts/download_corpus.py",
                                  "python -m src.ingest && python -m src.retrieve"]),
             ("Launch the demo", ["streamlit run app/streamlit_app.py"])]
    yy = cy + 1.45
    for i, (lbl, cmds) in enumerate(steps):
        circle(s, cx + 0.35, yy + 0.03, 0.45, str(i + 1), fill=WHITE, color=INK, size=14)
        tx = cx + 1.05
        text(s, tx, yy, cx + cw - 0.3 - tx, 0.3 + 0.3 * len(cmds),
             ([(lbl, {"bold": True})],) + tuple([[(c, code)] for c in cmds]),
             size=15, color=WHITE, space_after=3)
        yy += 0.95 + 0.25 * (len(cmds) - 1)
    notes(s, "Thank you. Everything, the code, prompts, test set and logs, is on GitHub at "
             "github.com/Youssef-AbdelMottaleb/evidence-rag. If you want to try the system yourself, the repository "
             "has a demo: install the requirements, register the two pinned models in Ollama, build the index, "
             "and run the Streamlit app. You can ask a question about the corpus or upload your own PDF, and it "
             "shows each sentence's label and whether the system answers, qualifies, abstains or warns. It runs "
             "on a laptop CPU, with no API key. Happy to take questions.")


def main() -> None:
    d = Deck()
    for f in (s_title, s_problem, s_questions, s_related, s_pipeline, s_validator, s_retrieval, s_design,
              s_data, s_models, s_metrics, s_e1, s_failures, s_main, s_e5, s_rc, s_conclusion, s_refs, s_qa):
        f(d)
    d.save()
    print(f"{d.n} slides -> {OUT}")


if __name__ == "__main__":
    main()
