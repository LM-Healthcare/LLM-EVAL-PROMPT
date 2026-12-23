"""Build the HTML report of the main experiment (Italian) from the saved results.

    python scripts/report.py --results results/main_final --out results/main_final/report.html

One self-contained file (no external resources), meant to be read on screen or printed to PDF.
It shares the data loader and the chart code with scripts/presentation.py, so the two always show
the same numbers; tables are built here from the analysis outputs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from presentation import CHART_JS, COND, LANG, MODELS, build_data  # noqa: E402

MONTHS = ["gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto",
          "settembre", "ottobre", "novembre", "dicembre"]
MT = {"qwen35_9b": "Qwen3.5&#8209;9B", "sonnet55": "Sonnet&nbsp;5.5"}  # table labels, never wrapped
ORDER = [("qwen35_9b", "it"), ("qwen35_9b", "en"), ("sonnet55", "it"), ("sonnet55", "en")]


# ---------------------------------------------------------------- formatting
def nf(x, d=1):
    """Italian number format: 1.234,5"""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "–"
    s = f"{x:,.{d}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def pc(x, d=1):
    return nf(100 * x, d)


def pv(p):
    if pd.isna(p):
        return "–"
    return "&lt;&nbsp;0,001" if p < 0.001 else nf(p, 3)


def ci(lo, hi, d=2):
    return f"{nf(lo, d)}–{nf(hi, d)}"


def signed(x, d=1):
    return ("+" if x > 0 else "") + nf(x, d).replace("-", "−")


def table(head, rows, num=(), cls="", widths=None, group=0):
    """head: list of str; rows: list of lists (cells are trusted HTML); num: indexes right-aligned;
    group: number of leading columns shown only when they change."""
    out = [f'<div class="tblwrap"><table class="tbl {cls}">']
    out.append("<tr>" + "".join(
        f'<th{" class=num" if i in num else ""}{f" style=width:{widths[i]}" if widths and widths[i] else ""}>{h}</th>'
        for i, h in enumerate(head)) + "</tr>")
    prev = None
    for r in rows:
        cl = ""
        if isinstance(r, dict):
            cl, r = r.get("cls", ""), r["cells"]
        if group:
            key, r = r[:group], list(r)
            if prev is not None and key[0] != prev[0]:
                cl += " g"
            for i in range(group):
                if prev is not None and key[:i + 1] == prev[:i + 1]:
                    r[i] = ""
            prev = key
        out.append(f'<tr class="{cl}">' + "".join(
            f'<td{" class=num" if i in num else ""}>{c}</td>' for i, c in enumerate(r)) + "</tr>")
    out.append("</table></div>")
    return "\n".join(out)


def git_state(root: Path) -> str:
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                               capture_output=True, text=True).stdout.strip()
        return h + (" (con modifiche non committate)" if dirty else "") if h else "non disponibile"
    except OSError:
        return "non disponibile"


# ---------------------------------------------------------------- tables from the results
def build_tables(res: Path) -> dict:
    prim, sup = res / "1_primary_analysis", res / "3_supplementary"
    m = pd.read_csv(prim / "metrics_by_cell.csv")
    c = pd.read_csv(prim / "contrasts.csv")
    e = pd.read_csv(sup / "condition_effects_all_models.csv")
    t = {}

    def cell(mid, lang, cond):
        return m[(m.model_id == mid) & (m.language == lang) & (m.condition == cond)].iloc[0]

    # Tab 6: condition effects on accuracy
    g = e[(e.data == "primary") & (e.model_type == "GEE robust")]
    rows = []
    for mid, lang in ORDER:
        for cond in ("C1", "C2", "C3"):
            k = c[(c.family == "condition_vs_reference") & (c.b == f"{mid}/{lang}/{cond}")].iloc[0]
            o = g[(g.model_id == mid) & (g.language == lang) & (g.condition == cond)].iloc[0]
            hl = o.p_holm < 0.05
            rows.append({"cls": "hl" if hl else "", "cells": [
                MT[mid], LANG[lang], f"{cond} vs C0",
                f"{signed(100 * k.diff_accuracy)}<br><span class=ci>({signed(100 * k.diff_accuracy_lo)} a {signed(100 * k.diff_accuracy_hi)})</span>",
                f"{nf(o.odds_ratio, 2)}<br><span class=ci>({ci(o.ci_lo, o.ci_hi)})</span>",
                f"<b>{pv(o.p_holm)}</b>" if hl else pv(o.p_holm),
                f"{int(k.a_right_b_wrong)} / {int(k.a_wrong_b_right)}",
                pv(k.mcnemar_p_adj)]})
    t["T_EFFECTS"] = table(["Modello", "Lingua", "Confronto", "Δ acc., punti<br><span class=ci>(IC 95%)</span>",
                            "OR GEE<br><span class=ci>(IC 95%)</span>", "p Holm GEE",
                            "Discordanti<br><span class=ci>C0 / Cx</span>", "p Holm McNemar"],
                           rows, num=(3, 4, 5, 6, 7), group=2, cls="compact")

    # Tab 8: robustness of Qwen IT C1
    names = {"GEE robust": "GEE, errore standard robusto (pre-registrato)",
             "GEE bias-reduced": "GEE, errore standard bias-reduced (A2)",
             "GLMM question intercept (pre-specified)": "GLMM, intercetta di domanda (pre-registrato)",
             "GLMM question + cell intercepts": "GLMM, intercetta di domanda e di cella (A3)"}
    q = e[(e.model_id == "qwen35_9b") & (e.language == "it") & (e.condition == "C1")]
    rows = [[("Tutte le 300 domande" if r.data == "primary" else "Senza le 2 domande con chiave dubbia (A1)"),
             names[r.model_type], nf(r.odds_ratio, 2), ci(r.ci_lo, r.ci_hi),
             pv(r.p_holm), "12 test" if r.holm_family.startswith("12") else "3 test (per modello × lingua)"]
            for r in q.itertuples()]
    t["T_ROBUST"] = table(["Dati", "Modello statistico", "OR", "IC 95%", "p Holm", "Famiglia di Holm"], rows, num=(2, 3, 4), group=1)

    # Spurious GLMM effects (pre-specified GLMM only)
    sp = e[(e.p_holm < 0.05) & ~((e.model_id == "qwen35_9b") & (e.language == "it") & (e.condition == "C1"))]
    t["SPURIOUS"] = "; ".join(
        f"{MODELS[r.model_id]} · {LANG[r.language]} · {r.condition} &lt; C0 (OR {nf(r.odds_ratio, 2)}, p {pv(r.p_holm)}"
        f"{', senza le 2 domande dubbie' if r.data != 'primary' else ''})" for r in sp.itertuples())

    # Tab 7: interaction tests
    txt = (prim / "gee_interactions.txt").read_text(encoding="utf-8")

    def wald(label):
        for line in txt.splitlines():
            if line.strip().startswith(label + " ") or line.strip() == label:
                parts = line.split()
                return float(parts[-3]), float(parts[-2]), int(parts[-1])
        raise KeyError(label)
    cm = "C(condition, Treatment(reference='C0'))"
    tests = [("Prompt × modello", f"{cm}:C(model_id)"), ("Prompt × lingua", f"{cm}:C(language)"),
             ("Modello × lingua", "C(model_id):C(language)"), ("Prompt × modello × lingua", f"{cm}:C(model_id):C(language)")]
    rows = []
    for lab, key in tests:
        chi, p, df = wald(key)
        rows.append([lab, nf(chi, 2), str(df), pv(p)])
    t["T_INTER"] = table(["Termine", "χ² di Wald", "gdl", "p"], rows, num=(1, 2, 3))

    # Tab 9: accuracy by difficulty
    dd = pd.read_csv(prim / "accuracy_by_difficulty.csv")
    lab = {"easy": "facile", "medium": "media", "hard": "difficile"}
    rows = []
    for mid, lang in ORDER:
        for dif in ("easy", "medium", "hard"):
            s = dd[(dd.model_id == mid) & (dd.language == lang) & (dd.difficulty == dif)].set_index("cond_label")
            rows.append([MT[mid], LANG[lang], lab[dif], str(int(s.n_items.iloc[0]))] +
                        [pc(s.accuracy[k]) for k in ("C0", "C1", "C2", "C3")])
    t["T_DIFF"] = table(["Modello", "Lingua", "Difficoltà", "Domande", "C0", "C1", "C2", "C3"], rows, num=(3, 4, 5, 6, 7), group=2)
    t["N_DIFF"] = " · ".join(f"{lab[k]} {int(dd[(dd.difficulty == k)].n_items.iloc[0])}" for k in ("easy", "medium", "hard"))

    # Tab 10: Cochran's Q
    cq = pd.read_csv(prim / "cochran_q_unanimity.csv")
    rows = []
    for mid, lang in ORDER:
        r = cq[(cq.model_id == mid) & (cq.language == lang)].iloc[0]
        rows.append({"cls": "hl" if r.p_adj < 0.05 else "", "cells": [MT[mid], LANG[lang], nf(r.q, 1), str(int(r.df)), pv(r.p), pv(r.p_adj)]})
    t["T_COCHRAN"] = table(["Modello", "Lingua", "Q", "gdl", "p", "p Holm"], rows, num=(2, 3, 4, 5))

    # Tab 11: confidence summary
    cs = pd.read_csv(sup / "confidence_summary.csv")
    rows = []
    for mid, lang in ORDER:
        for cond in ("C0", "C1", "C2", "C3"):
            r = cs[(cs.model_id == mid) & (cs.language == lang) & (cs.condition == cond)].iloc[0]
            rows.append([MT[mid], LANG[lang], cond, str(int(r.n_distinct_confidence_values)),
                         pc(r.share_conf_95_or_100), nf(r.mean_conf_correct), nf(r.mean_conf_wrong),
                         signed(r.mean_conf_minus_accuracy_pp)])
    t["T_CONF"] = table(["Modello", "Lingua", "Condizione", "Valori distinti", "% risposte con 95 o 100",
                         "Confidenza media, giuste", "Confidenza media, sbagliate", "Confidenza − accuratezza, punti"],
                        rows, num=(3, 4, 5, 6, 7), cls="compact", group=2)

    # Tab 12: error concentration
    ec = pd.read_csv(sup / "error_concentration.csv").set_index("model_id")
    p = pd.read_csv(prim / "responses_parsed.csv.gz", low_memory=False)
    w = p[~p.correct.astype(bool)]
    inf = w.groupby(["model_id", "language"]).question_code.nunique()
    rows = []
    for mid in ("qwen35_9b", "sonnet55"):
        r = ec.loc[mid]
        rows.append([MT[mid], nf(r.wrong_responses, 0), str(int(r.items_with_any_error)),
                     f"{inf[(mid, 'it')]} / {inf[(mid, 'en')]}", pc(r.share_errors_top5_items),
                     pc(r.share_errors_top10_items), str(int(r.items_wrong_in_majority_of_runs))])
    t["T_CONC"] = table(["Modello", "Risposte sbagliate", "Domande con almeno un errore",
                         "di cui per lingua<br><span class=ci>italiano / inglese</span>", "% errori nelle 5 domande peggiori",
                         "% errori nelle 10 peggiori", "Domande sbagliate nella maggioranza delle ripetizioni"],
                        rows, num=(1, 2, 3, 4, 5, 6))

    # Tab 13: flagged items
    fl = pd.read_csv(sup / "items_flagged_for_key_review.csv")
    rows = []
    for r in fl.itertuples():
        same = bool(r.both_models_same_distractor)
        rows.append({"cls": "hl" if same else "", "cells": [
            f"<code>{html.escape(r.question_code)}</code>", str(r.year), html.escape(r.specialties),
            pc(r.sonnet55_error_rate), f"{r.sonnet55_modal_answer} ({pc(r.sonnet55_modal_share, 0)}%)",
            pc(r.qwen35_9b_error_rate), f"{r.qwen35_9b_modal_answer} ({pc(r.qwen35_9b_modal_share, 0)}%)",
            "sì" if same else ""]})
    t["T_FLAG"] = table(["Domanda", "Anno", "Specialità", "Sonnet: % errori", "Sonnet: risposta più frequente",
                         "Qwen: % errori", "Qwen: risposta più frequente", "Stessa opzione sbagliata"],
                        rows, num=(3, 5), cls="compact")
    t["N_FLAG"] = str(len(fl))

    # Tab 14: full metrics
    rows = []
    for mid, lang in ORDER:
        for cond in ("C0", "C1", "C2", "C3"):
            r = cell(mid, lang, cond)
            rows.append([MT[mid], LANG[lang], cond, pc(r.accuracy),
                         pc(r.majority_accuracy), pc(r.unanimity), nf(r.fleiss_kappa, 3), pc(r.oci),
                         nf(r.auroc_verbal, 3), nf(r.auroc_consistency, 3), nf(r.brier, 3), nf(r.ece, 3)])
    t["T_FULL"] = table(["Modello", "Lingua", "Cond.", "Acc. %", "Acc. magg. %", "Unan. %",
                         "κ Fleiss", "OCI %", "AUROC verb.", "AUROC cons.", "Brier", "ECE"],
                        rows, num=tuple(range(3, 12)), cls="compact", group=2)

    # Tab 19: best condition
    best_path = res.parent / "main" / "best_conditions.json"
    if best_path.exists():
        b = json.loads(best_path.read_text(encoding="utf-8"))
        rows = []
        for mid in ("qwen35_9b", "sonnet55"):
            for r in [x for x in b["table"] if x["model_id"] == mid]:
                isb = b["best"][mid] == r["condition"]
                rows.append({"cls": "hl" if isb else "", "cells": [MT[mid], COND[r["condition"]], pc(r["accuracy"], 2),
                                                                     pc(r["oci"]), "migliore" if isb else ""]})
        t["T_BEST"] = table(["Modello", "Condizione", "Accuratezza media sulle due lingue %", "OCI %", ""], rows, num=(2, 3), group=1)
    else:
        t["T_BEST"] = "<p class=muted>File results/main/best_conditions.json non trovato.</p>"
    return t


def build_years(res: Path) -> dict:
    y = pd.read_csv(res / "3_supplementary" / "accuracy_by_year_pooled.csv")
    panels = []
    for mid in ("qwen35_9b", "sonnet55"):
        pn = {"title": MODELS[mid], "series": mid, "lines": []}
        for lang in ("it", "en"):
            s = y[(y.model_id == mid) & (y.language == lang)].sort_values("year")
            pn["lines"].append({"lang": LANG[lang], "dash": lang == "en",
                                "points": [[int(r.year), round(100 * r.accuracy, 2), int(r.n_items)] for r in s.itertuples()]})
        panels.append(pn)
    y["w"] = y.accuracy * y.n_items
    g = y.groupby(["model_id", "language", "recent_2024_2025"]).agg(w=("w", "sum"), n=("n_items", "sum"))
    g["acc"] = g.w / g.n
    rec = {f"{mid}_{lang}": [round(100 * g.loc[(mid, lang, False)].acc, 1), round(100 * g.loc[(mid, lang, True)].acc, 1)]
           for mid, lang in ORDER}
    return {"panels": panels, "recent": rec}


# ---------------------------------------------------------------- page
HTML = r"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LLM-EVAL-PROMPT · Report dell'esperimento principale</title>
<style>
:root {
  color-scheme: light;
  --page: #f4f4f4; --surface: #ffffff; --ink: #191919; --ink2: #5f5f5f;
  --grid: #e7e7e7; --axis: #c2c2c2; --hair: rgba(11,11,11,0.10);
  --accent: #257de0; --accent-wash: rgba(37,125,224,0.08); --warn-wash: #fff6e5; --warn: #9a5b00;
  --font: system-ui, -apple-system, "Segoe UI", sans-serif;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body { margin: 0; background: var(--page); font-family: var(--font); color: var(--ink); font-size: 16.5px; line-height: 1.6; }
.layout { display: grid; grid-template-columns: 250px minmax(0, 900px); gap: 40px; justify-content: center; padding: 36px 24px 80px; }
nav.toc { position: sticky; top: 24px; align-self: start; max-height: calc(100vh - 48px); overflow: auto; font-size: 13.5px; line-height: 1.4; padding-right: 6px; }
nav.toc .ttl { font-size: 12px; letter-spacing: .08em; text-transform: uppercase; color: var(--ink2); font-weight: 650; margin: 4px 0 10px; }
nav.toc a { display: block; color: var(--ink2); text-decoration: none; padding: 3px 0 3px 10px; border-left: 2px solid transparent; }
nav.toc a.l2 { color: var(--ink); font-weight: 600; margin-top: 8px; }
nav.toc a.l3 { padding-left: 22px; }
nav.toc a:hover { color: var(--accent); }
nav.toc a.on { border-left-color: var(--accent); color: var(--accent); }
main { background: var(--surface); border: 1px solid var(--hair); border-radius: 12px; padding: 56px 64px 64px; min-width: 0; }
@media (max-width: 1220px) { .layout { grid-template-columns: minmax(0, 900px); } nav.toc { display: none; } }
@media (max-width: 700px) { main { padding: 28px 20px; } }

.kicker { font-size: 13px; letter-spacing: .08em; text-transform: uppercase; color: var(--accent); font-weight: 650; margin: 0 0 8px; }
h1 { font-size: 36px; line-height: 1.15; margin: 0 0 10px; font-weight: 700; letter-spacing: -0.01em; }
.subtitle { font-size: 20px; color: var(--ink2); margin: 0 0 18px; }
.meta { font-size: 13.5px; color: var(--ink2); margin: 0 0 22px; }
.meta code { font-size: 12.5px; }
h2 { font-size: 27px; line-height: 1.2; margin: 56px 0 14px; padding-top: 18px; border-top: 1px solid var(--grid); font-weight: 700; }
h3 { font-size: 19.5px; line-height: 1.3; margin: 34px 0 8px; font-weight: 650; }
h4 { font-size: 16.5px; margin: 20px 0 6px; font-weight: 650; }
p { margin: 0 0 12px; }
ul, ol { margin: 0 0 14px; padding-left: 24px; }
li { margin-bottom: 5px; }
a { color: #1b64be; }
code { font-family: ui-monospace, "Cascadia Mono", Consolas, monospace; font-size: .88em; background: #f3f3f3; padding: 1px 5px; border-radius: 4px; }
pre { background: #f6f6f6; border: 1px solid var(--grid); border-radius: 8px; padding: 12px 14px; overflow-x: auto; font-size: 13px; line-height: 1.5; }
pre code { background: none; padding: 0; }
.muted { color: var(--ink2); }
.small { font-size: 14px; }
b, strong { font-weight: 650; }

.banner { background: var(--warn-wash); border: 1px solid #f1d9a8; border-radius: 10px; padding: 12px 16px; font-size: 14.5px; margin: 0 0 26px; }
.banner b { color: var(--warn); }
.summary { background: var(--accent-wash); border-radius: 12px; padding: 22px 26px 12px; margin: 8px 0 18px; }
.summary h3 { margin-top: 0; }
.summary ol li { margin-bottom: 8px; }
.callout { border-left: 3px solid var(--accent); padding: 4px 0 4px 16px; margin: 14px 0 18px; }
.callout p:last-child { margin-bottom: 0; }

.tblwrap { overflow-x: auto; margin: 6px 0 22px; }
table.tbl { border-collapse: collapse; width: 100%; font-size: 14.5px; font-variant-numeric: tabular-nums; }
.tbl th, .tbl td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--grid); vertical-align: top; line-height: 1.4; }
.tbl th { font-weight: 650; color: var(--ink2); font-size: 12.5px; text-transform: uppercase; letter-spacing: .03em; border-bottom: 1px solid var(--axis); vertical-align: bottom; }
.tbl th .ci { text-transform: none; letter-spacing: 0; }
.tbl td.num, .tbl th.num { text-align: right; }
.tbl td.num { white-space: nowrap; }
.tbl tr.g td { border-top: 1px solid var(--axis); }
.tbl tr.hl td { background: var(--accent-wash); }
.tbl.compact { font-size: 13.5px; }
.tbl.compact th, .tbl.compact td { padding: 5px 8px; }
.tbl .ci { color: var(--ink2); font-size: .92em; white-space: nowrap; }
.cap { font-size: 14px; color: var(--ink2); margin: 18px 0 4px; }
.cap b { color: var(--ink); }

figure { margin: 22px 0 28px; }
figcaption { font-size: 14px; color: var(--ink2); margin-top: 8px; max-width: 760px; }
figcaption b { color: var(--ink); }
.chart { width: 100%; max-width: 720px; position: relative; }
.chart.narrow { max-width: 600px; }
.chart svg { display: block; width: 100%; height: auto; overflow: visible; }
.legend { display: flex; gap: 20px; font-size: 14px; color: var(--ink2); margin: 0 0 6px; flex-wrap: wrap; }
.legend span { display: inline-flex; align-items: center; gap: 7px; }
.legend i { width: 12px; height: 12px; border-radius: 50%; display: inline-block; }
.legend i.bar { border-radius: 3px; }
details.data { margin-top: 6px; font-size: 13px; color: var(--ink2); }
details.data summary { cursor: pointer; }
details.data table { border-collapse: collapse; font-size: 12.5px; margin-top: 6px; font-variant-numeric: tabular-nums; }
details.data th, details.data td { padding: 3px 8px; border-bottom: 1px solid var(--grid); text-align: left; }
details.data[open] { max-height: 420px; overflow: auto; border: 1px solid var(--hair); border-radius: 8px; padding: 6px 10px; }
.tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 10px 0 22px; }
@media (max-width: 800px) { .tiles { grid-template-columns: repeat(2, 1fr); } }
.tile { border: 1px solid var(--hair); border-radius: 10px; padding: 14px 16px; }
.tile .label { font-size: 13.5px; color: var(--ink2); margin-bottom: 4px; line-height: 1.35; }
.tile .value { font-size: 28px; font-weight: 700; line-height: 1.15; font-variant-numeric: tabular-nums; }
.tile .sub { font-size: 13px; color: var(--ink2); margin-top: 4px; }
.timeline { display: grid; grid-template-columns: repeat(5, 1fr); gap: 0; margin: 14px 0 22px; }
.timeline .step { position: relative; padding: 30px 14px 0 0; }
.timeline .step::before { content: ""; position: absolute; top: 9px; left: 0; right: 0; height: 2px; background: var(--grid); }
.timeline .step::after { content: ""; position: absolute; top: 3px; left: 0; width: 14px; height: 14px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 0 3px var(--surface); }
.timeline .step h4 { margin: 0 0 4px; font-size: 15px; }
.timeline .step p { font-size: 13.5px; color: var(--ink2); line-height: 1.45; }
.status { display: inline-block; font-size: 12px; font-weight: 650; padding: 1px 8px; border-radius: 999px; white-space: nowrap; }
.status.done { background: rgba(0,184,148,.12); color: #00785f; }
.status.wait { background: #fff1db; color: #8a5200; }
.status.part { background: var(--accent-wash); color: #1b64be; }
#tip { position: fixed; pointer-events: none; background: var(--surface); border: 1px solid var(--hair); border-radius: 8px;
  box-shadow: 0 4px 18px rgba(0,0,0,.12); padding: 8px 11px; font-size: 13px; display: none; z-index: 20; max-width: 320px; }
#tip .v { font-size: 15px; font-weight: 650; color: var(--ink); }
#tip .k { color: var(--ink2); }
#tip .row { display: flex; align-items: center; gap: 7px; }
#tip .row b { display: inline-block; width: 12px; height: 2px; }
.hit:focus { outline: none; }
.hit:focus .mark, .hit:hover .mark { filter: brightness(1.12); }
.hit:focus rect.band, .hit:hover rect.band { fill: rgba(11,11,11,0.035); }
@media print {
  @page { size: A4; margin: 16mm 14mm; }
  body { background: #fff; font-size: 11pt; }
  .layout { display: block; padding: 0; }
  nav.toc, #tip, details.data { display: none !important; }
  main { border: 0; padding: 0; }
  h2 { break-before: page; border-top: 0; margin-top: 0; }
  figure, .tblwrap, .tiles, .callout, .summary { break-inside: avoid; }
  h3, h4, .cap { break-after: avoid; page-break-after: avoid; }
  .tblwrap { overflow: visible; }
}
</style>
</head>
<body>
<div class="layout">
<nav class="toc" aria-label="Indice">{{TOC}}</nav>
<main>

<p class="kicker">LLM-EVAL-PROMPT · report tecnico</p>
<h1>Strategie di prompting e modelli linguistici su casi clinici del concorso SSM</h1>
<p class="subtitle">Esperimento principale: metodologia, risultati e prossimi passi</p>
<p class="meta">Versione del {{DATE}} · dati: <code>results/main_final</code> · codice: commit <code>{{COMMIT}}</code> · protocollo: <code>METHODOLOGY.md</code> v2.2</p>

<div class="banner"><b>Documento interno.</b> Non va dato ai medici valutatori finché non hanno restituito tutte le consegne: mostra quali domande sono sotto revisione e come hanno risposto i modelli, cose che per protocollo non devono vedere (§5.1).</div>

<div class="summary">
<h3>Sintesi</h3>
<p>Lo studio misura se quattro modi diversi di formulare la richiesta (<i>prompt</i>) cambiano il comportamento di due modelli linguistici su 300 casi clinici del concorso nazionale per le scuole di specializzazione (SSM), posti in italiano e in inglese. L'esperimento principale (48.000 risposte) è completo e analizzato; manca la parte che richiede il giudizio dei medici.</p>
<ol>
<li><b>Accuratezza vicina al tetto.</b> Claude Sonnet 5.5 risponde correttamente al 98,5–99,0% in ogni combinazione di prompt e lingua; Qwen3.5-9B al 91,5–96,3%.</li>
<li><b>Un solo effetto dei prompt.</b> Il ragionamento strutturato (C1) migliora Qwen sulle domande in italiano: +2,2 punti di accuratezza (IC 95% da +0,9 a +3,9), odds ratio 1,48 (1,14–1,92), p corretto con Holm 0,043, e +5,3 punti di unanimità tra ripetizioni. La direzione è la stessa in otto analisi diverse, ma la significatività resta vicina alla soglia (p 0,043–0,058 nei GEE) e i test di interazione non sono significativi: è un'<b>evidenza moderata</b>. Gli altri undici confronti non mostrano differenze.</li>
<li><b>Due modi opposti di essere (mal)calibrati.</b> Qwen dichiara quasi sempre confidenza 95 o 100, anche quando sbaglia (98–100% degli errori con confidenza ≥ 80): la sua confidenza dichiarata distingue poco giuste e sbagliate (AUROC 0,69–0,76), mentre la coerenza tra ripetizioni lo fa molto meglio (0,88–0,95). Sonnet è prudente, cioè dichiara 5–9 punti meno della sua accuratezza, ma riconosce i propri errori quasi perfettamente (AUROC 0,99). Nessun prompt cambia questi profili.</li>
<li><b>La lingua conta per il modello piccolo.</b> Qwen perde da 1,3 a 3,9 punti sulle domande in italiano; con C1 il divario è il più piccolo e non significativo. Sonnet non mostra differenze tra lingue.</li>
<li><b>Chiavi da verificare.</b> Su 2 domande entrambi i modelli scelgono in modo stabile la stessa opzione «sbagliata»: la chiave ufficiale potrebbe essere discutibile. {{N_FLAG}} domande sono state preparate per una revisione medica alla cieca.</li>
<li><b>Cosa manca.</b> Gravità clinica degli errori (RQ4), revisione delle chiavi, urgenza di riferimento dei casi, verifica dei riferimenti citati con C3, bracci secondari (triage e ragionamento nativo). La procedura per i medici è stata fissata prima di raccogliere qualsiasi loro dato.</li>
</ol>
</div>

<p class="cap"><b>Tabella 0.</b> Stato delle domande di ricerca.</p>
<div class="tblwrap"><table class="tbl">
<tr><th style="width:80px">RQ</th><th>Domanda in breve</th><th style="width:170px">Stato</th><th>Risposta attuale</th></tr>
<tr><td><b>RQ1</b></td><td>I prompt cambiano l'accuratezza?</td><td><span class="status done">risposta</span></td><td>Solo C1 per Qwen in italiano (evidenza moderata)</td></tr>
<tr><td><b>RQ2</b></td><td>Cambiano la stabilità tra ripetizioni?</td><td><span class="status done">risposta</span></td><td>Solo per Qwen in italiano: C1 la aumenta</td></tr>
<tr><td><b>RQ3</b></td><td>Cambiano la calibrazione?</td><td><span class="status done">risposta</span></td><td>No; i profili dipendono dal modello</td></tr>
<tr><td><b>RQ4</b></td><td>Cambiano la frequenza di errori gravi?</td><td><span class="status wait">in attesa dei medici</span></td><td>Pacchetto per i medici pronto (§5)</td></tr>
<tr><td><b>RQ5</b></td><td>Gli effetti dipendono da modello e lingua?</td><td><span class="status part">risposta parziale</span></td><td>Effetto descritto solo per Qwen in italiano; interazioni formali non significative</td></tr>
</table></div>

<!-- ======================================================================= 1 -->
<h2 id="s1">1. Metodologia degli esperimenti</h2>

<h3 id="s1-1">1.1 Obiettivo e domande di ricerca</h3>
<p>L'obiettivo è capire se istruzioni diverse, aggiunte alla stessa domanda clinica, cambiano quanto spesso un modello risponde correttamente, quanto risponde in modo coerente se interrogato più volte, quanto la sua sicurezza dichiarata è affidabile e quanto sono gravi i suoi errori. Il confronto è fatto su due modelli molto diversi e su due lingue.</p>
<p class="cap"><b>Tabella 1.</b> Domande di ricerca (METHODOLOGY.md §1).</p>
<div class="tblwrap"><table class="tbl">
<tr><th style="width:80px">RQ</th><th style="width:150px">Tema</th><th>Domanda</th></tr>
<tr><td><b>RQ1</b></td><td>Accuratezza</td><td>Prompt di ragionamento strutturato, di sicurezza o con richiesta di evidenze cambiano la percentuale di risposte corrette rispetto alla domanda semplice?</td></tr>
<tr><td><b>RQ2</b></td><td>Stabilità</td><td>Cambiano la coerenza tra ripetizioni indipendenti della stessa domanda?</td></tr>
<tr><td><b>RQ3</b></td><td>Calibrazione</td><td>Cambiano l'eccesso di sicurezza e la capacità della confidenza dichiarata di separare risposte giuste e sbagliate?</td></tr>
<tr><td><b>RQ4</b></td><td>Danno</td><td>Cambiano la frequenza di errori clinicamente gravi e di errori gravi dati con alta sicurezza?</td></tr>
<tr><td><b>RQ5</b></td><td>Moderatori</td><td>Gli effetti sono diversi tra un piccolo modello aperto e un modello commerciale di frontiera, e tra italiano e inglese?</td></tr>
</table></div>

<h3 id="s1-2">1.2 Dataset e campione</h3>
<p><b>Fonte.</b> ITAMed raccoglie 1.260 domande a risposta singola del concorso SSM, edizioni 2017–2025 (140 per anno), con cinque opzioni (A–E) e una sola corretta. Ogni domanda ha una o due etichette di specialità (28 categorie), un'etichetta di tipo (caso clinico oppure nozione, assegnata da due medici), i metadati sulle immagini e una versione inglese allineata: una bozza di traduzione rivista domanda per domanda da un medico bilingue.</p>
<p><b>Eleggibilità.</b> Solo casi clinici senza immagini: 858 domande su 1.260. Le domande puramente nozionistiche (332) sono escluse perché lo studio riguarda il ragionamento clinico su un caso; quelle con immagini (76) perché il disegno è solo testuale.</p>
<p><b>Campione di valutazione.</b> 300 domande estratte una sola volta e poi congelate (<code>data/splits/eval_split.json</code>, seme 42):</p>
<ul>
<li>stratificazione per specialità principale, con allocazione proporzionale e almeno una domanda per specialità (tutte le 28 sono rappresentate, da 1 a 32 domande);</li>
<li>le edizioni 2024 e 2025 hanno peso di estrazione 1,5, per sovrarappresentare le domande più vicine o successive alla data di addestramento dei modelli;</li>
<li>distribuzione per anno: 2017: 28 · 2018: 41 · 2019: 32 · 2020: 29 · 2021: 26 · 2022: 25 · 2023: 32 · 2024: 49 · 2025: 38.</li>
</ul>
<p>Le 960 domande non estratte formano un insieme separato riservato a un futuro studio di <i>fine-tuning</i>, scritto nello stesso file perché nessuna domanda di valutazione possa finirci dentro. Con circa 11 domande per specialità lo studio non ha potenza per conclusioni per specialità: le scomposizioni per specialità e anno sono descrittive.</p>
<p><b>Ordine delle opzioni.</b> Nell'originale la risposta corretta è sempre A. Ogni domanda viene quindi presentata con una permutazione casuale delle opzioni, fissata dalla coppia (seme 2026, codice della domanda) e <b>identica</b> in tutte le lingue, condizioni, modelli e ripetizioni: la variabilità tra ripetizioni dipende dal modello e non dalla posizione delle opzioni. Verificato sui dati: un solo ordine per ciascuna delle 300 domande.</p>

<h3 id="s1-3">1.3 Condizioni di prompting</h3>
<p>Tutte le condizioni partono dalla stessa frase («Answer the following multiple-choice question. Exactly one option is correct.») e terminano con lo stesso blocco da leggere in modo automatico: <code>ANSWER: &lt;lettera&gt;</code> e <code>CONFIDENCE: &lt;0–100&gt;</code>, cioè la probabilità, in percentuale, che la risposta sia corretta. Anche la condizione di base chiede la confidenza, altrimenti la sua calibrazione non sarebbe misurabile. I prompt sono in inglese per entrambe le lingue delle domande, così che cambi solo la lingua del caso; il <i>system prompt</i> è vuoto. Il testo esatto è in <code>prompts/prompts.yaml</code> e la sua impronta (hash) è salvata con ogni risposta.</p>
<p class="cap"><b>Tabella 2.</b> Le quattro condizioni dell'esperimento principale e l'aggiunta per il braccio triage.</p>
<div class="tblwrap"><table class="tbl">
<tr><th style="width:170px">Condizione</th><th>Istruzione aggiunta</th><th style="width:230px">Ipotesi</th></tr>
<tr><td><b>C0</b> baseline</td><td>Nessuna</td><td>Riferimento; uso tipico</td></tr>
<tr><td><b>C1</b> ragionamento</td><td>Ragiona in ordine: reperti chiave → fino a tre diagnosi differenziali ordinate e motivate → passo clinico successivo → valuta ogni opzione</td><td>Più accuratezza e stabilità</td></tr>
<tr><td><b>C2</b> sicurezza</td><td>Segnala possibili emergenze; elenca le informazioni mancanti invece di supporle; nel dubbio preferisci l'interpretazione più urgente; dai alta confidenza solo se resta poco dubbio</td><td>Meno errori gravi e meno eccesso di sicurezza</td></tr>
<tr><td><b>C3</b> evidenze</td><td>Cita fino a tre linee guida o fonti autorevoli sotto <code>REFERENCES:</code>, solo se esistono davvero; altrimenti scrivi «no verifiable source»</td><td>Effetto dell'ancoraggio alle fonti; fonti inventate</td></tr>
<tr><td><b>+TRIAGE</b> (braccio secondario)</td><td>Classifica l'urgenza (emergenza / urgente / non urgente) e indica l'azione clinica immediata</td><td>Sicurezza operativa</td></tr>
</table></div>

<h3 id="s1-4">1.4 Modelli e impostazioni</h3>
<p class="cap"><b>Tabella 3.</b> Modelli e parametri di generazione (METHODOLOGY.md §5).</p>
<div class="tblwrap"><table class="tbl">
<tr><th style="width:220px"></th><th>Claude Sonnet 5.5</th><th>Qwen3.5-9B</th></tr>
<tr><td>Tipo</td><td>Commerciale, di frontiera</td><td>Aperto (Apache 2.0), 9 miliardi di parametri</td></tr>
<tr><td>Accesso</td><td>API Anthropic (Messages)</td><td>Server locale vLLM 0.31.0, compatibile OpenAI</td></tr>
<tr><td>Ragionamento nativo</td><td>Disattivato</td><td>Disattivato (<code>enable_thinking: false</code>)</td></tr>
<tr><td>Campionamento</td><td>Valori predefiniti dell'API</td><td>Temperatura 0,7, top-p 0,8, top-k 20, presence penalty 1,5 (valori raccomandati per il modello)</td></tr>
<tr><td>Seme</td><td>Non disponibile</td><td>Per ripetizione: 42 × 1000 + numero della ripetizione</td></tr>
<tr><td>Lunghezza massima della risposta</td><td>4.096 token</td><td>7.500 token (pre-registrati 4.096: deviazione D1)</td></tr>
</table></div>
<p><b>Temperatura.</b> Il piano iniziale prevedeva temperatura 0,7 per tutti i modelli, ma con Claude Sonnet 5.5 e Opus 5.5 qualunque valore non predefinito di temperatura, top-p o top-k produce un errore. Ogni modello è quindi usato con le impostazioni predefinite o raccomandate dal fornitore, che è anche il modo in cui viene usato nella pratica. La variabilità tra ripetizioni va letta in queste condizioni d'uso reale, non a parità di temperatura.</p>
<p><b>Perché Sonnet e non Opus.</b> Opus 5.5 ragiona sempre prima di rispondere e non permette di disattivarlo: il suo ragionamento si confonderebbe con l'effetto dei prompt. Sonnet 5.5 permette di spegnerlo.</p>

<h3 id="s1-5">1.5 Disegno ed esecuzione</h3>
<p>Il disegno è fattoriale completo ed entro la stessa domanda: 300 domande × 4 condizioni × 2 modelli × 2 lingue × 10 ripetizioni = <b>48.000 risposte</b>. Ogni risposta è una richiesta nuova, senza memoria delle precedenti. Le dieci ripetizioni servono a misurare la stabilità, a costruire una misura di confidenza basata sulla coerenza (11 livelli) e a ottenere voti di maggioranza robusti; non aumentano molto la potenza dei confronti tra condizioni, perché le ripetizioni della stessa domanda sono correlate.</p>
<p>Prima dell'esperimento un pilota da 640 risposte ha controllato parametri, formato delle risposte e troncamenti. Le risposte di Qwen sono state generate in un'unica sessione l'11 novembre 2026. Ogni risposta è salvata come una riga JSON con impostazioni della richiesta, domanda, lingua, condizione, ripetizione, seme, permutazione delle opzioni, chiave, hash del prompt, testo completo, motivo di fine, token, latenza e orario. Ogni lancio scrive un manifest con configurazione, versione del dataset e del codice.</p>

<h3 id="s1-6">1.6 Controllo di qualità e scostamenti dal protocollo</h3>
<p class="cap"><b>Tabella 4.</b> Controlli eseguiti sui dati dell'esperimento principale.</p>
<div class="tblwrap"><table class="tbl">
<tr><th style="width:260px">Verifica</th><th>Esito</th></tr>
<tr><td>Completezza</td><td>48.000 risposte attese e presenti, nessun duplicato</td></tr>
<tr><td>Risposte senza lettera valida</td><td>4 (0,01%), tutte di Qwen; contate come sbagliate (<i>intention-to-treat</i>) ed escluse dalle metriche di calibrazione</td></tr>
<tr><td>Risposte troncate</td><td>5, tutte di Qwen (3 C1-inglese, 2 C3-italiano); Sonnet nessuna</td></tr>
<tr><td>Prompt e dataset</td><td>Stessa impronta del file dei prompt e stessa versione del dataset in tutti i lanci</td></tr>
<tr><td>Parametri delle chiamate</td><td>Costanti per ciascun modello in tutte le risposte</td></tr>
<tr><td>Ordine delle opzioni</td><td>Un solo ordine per domanda in tutte le 160 risposte che la riguardano</td></tr>
<tr><td>Riproducibilità</td><td>Analisi rieseguita da zero: differenza 0,0 rispetto ai risultati salvati</td></tr>
<tr><td>Software</td><td>36 test automatici superati</td></tr>
</table></div>
<p>Tre scostamenti dal protocollo, tutti senza effetto sui confronti tra condizioni (dettagli in Appendice A):</p>
<ul>
<li><b>D1.</b> Qwen è stato eseguito con un limite di 7.500 token invece di 4.096, perché nel pilota 2 risposte C1 su 80 venivano troncate. La modifica è stata fatta e registrata in git prima del lancio. Il limite è unico per modello in tutte le condizioni e lingue.</li>
<li><b>D2.</b> La versione di vLLM risulta in uno solo degli otto manifest; tutte le risposte di Qwen vengono da un'unica sessione con vLLM 0.31.0, ora fissata nella configurazione.</li>
<li><b>D3.</b> Una chiamata del pilota fallita non è stata ripetuta; il pilota non entra nelle analisi.</li>
</ul>

<!-- ======================================================================= 2 -->
<h2 id="s2">2. Metodologia di analisi</h2>

<h3 id="s2-1">2.1 Unità di analisi e intervalli di confidenza</h3>
<p>L'unità di inferenza è la <b>domanda</b>, non la singola risposta. Le risposte alla stessa domanda (ripetizioni, condizioni, lingue) sono correlate; trattarle come indipendenti darebbe intervalli troppo stretti. Tutti gli intervalli di confidenza sono quindi intervalli percentili di un <b>bootstrap per domanda</b> (2.000 repliche, si ricampionano domande intere); nei confronti appaiati si ricampionano le stesse domande in entrambi i bracci.</p>

<h3 id="s2-2">2.2 Metriche</h3>
<p class="cap"><b>Tabella 5.</b> Metriche per famiglia. Le co-primarie sono in grassetto.</p>
<div class="tblwrap"><table class="tbl">
<tr><th style="width:130px">Famiglia</th><th style="width:230px">Metrica</th><th>Definizione</th></tr>
<tr><td rowspan="2">Accuratezza</td><td><b>Accuratezza</b></td><td>Risposte corrette / tutte le risposte. Una risposta senza lettera valida conta come sbagliata.</td></tr>
<tr><td>Accuratezza di maggioranza</td><td>Quota di domande con più di 5 ripetizioni corrette su 10.</td></tr>
<tr><td rowspan="3">Stabilità</td><td>Unanimità</td><td>Quota di domande in cui le 10 ripetizioni danno la stessa risposta valida.</td></tr>
<tr><td>Accordo modale</td><td>Media, sulle domande, della quota di ripetizioni uguali alla risposta più frequente.</td></tr>
<tr><td><b>κ di Fleiss</b></td><td>Accordo tra ripetizioni trattate come valutatori (categorie A–E più «non valida»).</td></tr>
<tr><td rowspan="4">Calibrazione</td><td><b>OCI</b> (indice di eccesso di sicurezza)</td><td>Risposte sbagliate con confidenza ≥ 80 / risposte sbagliate con confidenza.</td></tr>
<tr><td>AUROC verbale</td><td>Capacità della confidenza dichiarata di separare risposte giuste e sbagliate (0,5 = caso, 1 = perfetta).</td></tr>
<tr><td>AUROC di consistenza</td><td>Come sopra, ma usando come punteggio la quota di ripetizioni che danno la stessa risposta.</td></tr>
<tr><td>Brier, ECE</td><td>Errore quadratico della confidenza; scarto medio tra confidenza e accuratezza in 10 classi di uguale ampiezza.</td></tr>
<tr><td rowspan="2">Danno</td><td><b>Tasso di errori gravi</b></td><td>Risposte con danno 2 / tutte le risposte (danno dal voto dei medici sull'opzione scelta, §5.4).</td></tr>
<tr><td>Errori gravi detti con sicurezza</td><td>Risposte con danno 2 e confidenza ≥ 80 / tutte le risposte.</td></tr>
</table></div>

<h3 id="s2-3">2.3 Modelli statistici pre-registrati</h3>
<ul>
<li><b>GEE logistico (analisi principale).</b> Modello sulla correttezza di ogni risposta, con correlazione scambiabile all'interno della domanda ed errore standard robusto, stimato separatamente in ogni combinazione modello × lingua con la condizione come predittore (C0 di riferimento). Restituisce l'odds ratio di ogni condizione contro C0. Un GEE congiunto con i termini condizione × modello × lingua verifica con test di Wald se gli effetti cambiano tra modelli e lingue (RQ5).</li>
<li><b>McNemar sul voto di maggioranza.</b> Per ogni domanda si guarda se la maggioranza delle 10 ripetizioni è corretta, e si confronta ogni condizione con C0 (test esatto sotto 25 coppie discordanti); dimensione dell'effetto: h di Cohen.</li>
<li><b>Q di Cochran</b> sull'unanimità di ogni domanda nelle quattro condizioni, entro modello × lingua.</li>
<li><b>Differenze appaiate con bootstrap</b> (condizione − C0) per unanimità, accordo modale, κ, OCI, AUROC, Brier, ECE e, quando disponibili, per le metriche di danno. Non corrette per molteplicità: sono esplorative.</li>
<li><b>GLMM</b> (R, lme4) con intercetta casuale per la domanda, come analisi di sensibilità; odds ratio condizionali con emmeans.</li>
<li><b>Correzione di Holm</b> entro ogni famiglia di test: 12 confronti condizione contro C0, 8 confronti tra lingue, 4 Q di Cochran.</li>
</ul>

<h3 id="s2-4">2.4 Analisi aggiunte dopo aver visto i dati</h3>
<p>L'analisi pre-registrata è riportata invariata come principale. Le analisi seguenti sono state aggiunte dopo aver visto i dati, sono dichiarate in METHODOLOGY.md §15 e servono a verificare la solidità dei risultati:</p>
<ul>
<li><b>A1, sensibilità senza 2 domande.</b> Tutta l'analisi è ripetuta senza le due domande su cui entrambi i modelli convergono sulla stessa opzione «sbagliata» (<code>ssm2022251</code>, <code>ssm2023513</code>). È esplorativa; la verifica confermativa è la revisione medica (A4, §5.3).</li>
<li><b>A2, GEE con errore standard corretto.</b> L'errore standard robusto è distorto verso il basso quando poche domande portano informazione: per Sonnet solo 9 domande per lingua contengono almeno un errore. Il GEE è quindi riportato anche con la correzione di Mancl–DeRouen.</li>
<li><b>A3, GLMM con intercetta di cella.</b> Il GLMM pre-registrato tratta le 10 ripetizioni della stessa domanda nella stessa condizione come indipendenti, mentre sono fortemente correlate (varianza di cella stimata 8,8 sulla scala logit). Si aggiunge una variante con un'intercetta casuale per ogni cella domanda × modello × lingua × condizione.</li>
</ul>

<h3 id="s2-5">2.5 Problemi di metodo emersi</h3>
<ul>
<li><b>Effetto soffitto.</b> Sonnet è al 98,5–99%: solo circa 9 domande per lingua portano informazione sui confronti. Per Sonnet «nessuna differenza» significa «differenza non misurabile con queste domande», non «prompt equivalenti».</li>
<li><b>Discordanza molto più bassa del previsto.</b> Il calcolo della numerosità ipotizzava il 15% di domande discordanti tra due condizioni; si osserva il 2,0% in media (Qwen 1,7–5,7%, Sonnet 0,3–1,0%). Il McNemar sul voto di maggioranza ha quindi pochissima potenza e l'inferenza poggia sul GEE, che usa tutte le risposte.</li>
<li><b>GLMM troppo sicuro.</b> Il GLMM pre-registrato produce effetti che il GEE non conferma: {{SPURIOUS}}. Con l'intercetta di cella (A3) questi effetti scompaiono e resta solo quello confermato dal GEE. Gli odds ratio del GLMM sono condizionali alla domanda e per questo più grandi di quelli medi del GEE; inoltre il GLMM applica Holm su 3 test per modello × lingua e non su 12, quindi i suoi p non sono direttamente confrontabili.</li>
<li><b>Chiavi dubbie.</b> Due domande hanno probabilmente una chiave ufficiale discutibile: sono trattate con l'analisi A1 e con la revisione medica.</li>
</ul>

<!-- ======================================================================= 3 -->
<h2 id="s3">3. Risultati</h2>

<h3 id="s3-1">3.1 Accuratezza</h3>
<p>Sonnet risponde correttamente al 98,5–99,0% delle domande con qualunque prompt e in entrambe le lingue. Qwen va dal 91,5% al 96,3% ed è sistematicamente peggiore in italiano. Il solo punto che si stacca dal proprio gruppo è Qwen · italiano · C1: 95,0% contro 92,7% di C0.</p>
<figure><div class="chart" id="ch-acc"></div>
<figcaption><b>Figura 1.</b> Accuratezza per modello, lingua e condizione. Punti: accuratezza su 3.000 risposte (300 domande × 10 ripetizioni); linee: IC 95% bootstrap per domanda. In grassetto la cella Qwen · italiano · C1.</figcaption></figure>

<h3 id="s3-2">3.2 Effetto dei prompt sull'accuratezza</h3>
<p>Nel GEE, analisi principale, l'unico confronto significativo dopo la correzione di Holm su 12 test è <b>Qwen · italiano · C1 contro C0</b>: odds ratio 1,48 (IC 95% 1,14–1,92), p corretto 0,043, pari a +2,2 punti di accuratezza (da +0,9 a +3,9). Per Qwen in inglese e per Sonnet nessuna condizione differisce da C0; gli intervalli di Sonnet sono larghi perché i suoi errori sono pochissimi.</p>
<figure><div class="chart" id="ch-gee"></div>
<figcaption><b>Figura 2.</b> Odds ratio di ogni condizione contro C0 nel GEE pre-registrato, con IC 95% robusto, su scala logaritmica. A destra di 1 la condizione migliora l'accuratezza, a sinistra la peggiora.</figcaption></figure>
<p class="cap"><b>Tabella 6.</b> Effetti delle condizioni sull'accuratezza. Δ accuratezza: differenza in punti percentuali con IC 95% bootstrap appaiato. Discordanti: numero di domande in cui il voto di maggioranza è corretto solo con C0 / solo con la condizione confrontata (Cx). Evidenziato il confronto significativo.</p>
{{T_EFFECTS}}
<p>Il McNemar sul voto di maggioranza non è significativo per nessun confronto, compreso Qwen · italiano · C1 (3 domande migliori solo con C0, 10 solo con C1). Lo si aspettava, data la discordanza molto bassa (§2.5): il test conta le domande, non le risposte, e qui le domande che cambiano esito sono troppo poche.</p>
<p><b>Le differenze tra modelli e lingue sono reali, ma non dimostrate per l'effetto dei prompt.</b> Nel GEE congiunto (Tabella 7) il termine modello × lingua è significativo: il divario tra italiano e inglese è più grande per Qwen che per Sonnet. I termini che coinvolgono il prompt non lo sono. Non si può quindi affermare che C1 aiuti <i>solo</i> Qwen in italiano: è lì che l'effetto è abbastanza grande da essere visto.</p>
<p class="cap"><b>Tabella 7.</b> Test di Wald dei termini di interazione nel GEE congiunto (correttezza ~ condizione × modello × lingua).</p>
{{T_INTER}}

<h3 id="s3-3">3.3 Robustezza dell'effetto di C1 su Qwen in italiano</h3>
<p>L'effetto è stato stimato con quattro modelli statistici, su tutte le domande e senza le due domande con chiave dubbia: otto analisi in tutto. La direzione è sempre la stessa e l'intervallo di confidenza non include mai 1. Nei GEE la significatività oscilla intorno alla soglia: 0,043–0,045 su tutte le domande, 0,056–0,058 senza le due domande dubbie. Il GLMM dà odds ratio più grandi perché stima l'effetto sulla «domanda tipica» e non sulla media delle domande; l'intervallo molto largo del GLMM con intercetta di cella è il prezzo corretto della forte correlazione tra ripetizioni.</p>
<figure><div class="chart" id="ch-rob"></div>
<figcaption><b>Figura 3.</b> Odds ratio di C1 contro C0 per Qwen in italiano, con IC 95%, in otto analisi (scala logaritmica).</figcaption></figure>
<p class="cap"><b>Tabella 8.</b> Le otto analisi dell'effetto di C1 su Qwen in italiano.</p>
{{T_ROBUST}}
<div class="callout"><p><b>Conclusione.</b> C'è un'evidenza moderata che il ragionamento strutturato migliori Qwen sulle domande in italiano: effetto coerente in tutte le analisi, ma di piccola entità (circa 2 punti) e con significatività vicina alla soglia. Va presentato così, non come effetto dimostrato.</p></div>

<h3 id="s3-4">3.4 Dove cadono gli errori: difficoltà delle domande</h3>
<p>La difficoltà di una domanda è definita a posteriori come la quota di risposte sbagliate in C0, sommando entrambi i modelli, entrambe le lingue e tutte le ripetizioni (40 risposte per domanda): facile ≤ 0,20, media 0,20–0,60, difficile &gt; 0,60. Le classi contengono {{N_DIFF}} domande: quasi tutte sono facili.</p>
<p>Attenzione nella lettura: la difficoltà è definita proprio dagli errori di C0, quindi nelle classi media e difficile C0 è svantaggiata per costruzione (regressione verso la media). La tabella serve solo a vedere dove si concentrano le differenze, non come prova di un effetto: è utile soprattutto il confronto tra C1, C2 e C3, che non entrano nella definizione. Per Qwen in italiano, sulle 16 domande di difficoltà media, C1 arriva al 58,8% contro il 50,6% di C2 e il 41,2% di C3.</p>
<p class="cap"><b>Tabella 9.</b> Accuratezza (%) per classe di difficoltà. Descrittiva.</p>
{{T_DIFF}}

<h3 id="s3-5">3.5 Stabilità tra ripetizioni</h3>
<p>Qwen in italiano è l'unica combinazione con differenze significative tra condizioni (Q di Cochran, p corretto &lt; 0,001). C1 porta l'unanimità al 90,0% contro l'84,7% di C0: +5,3 punti (IC 95% da +2,3 a +8,7). C3 tende a ridurla (81,0%; −3,7 punti, IC da −7,7 a +0,3). Qwen in inglese sta all'89,7–92,7% e Sonnet al 98,0–99,7%, senza differenze tra prompt.</p>
<figure><div class="chart" id="ch-una"></div>
<figcaption><b>Figura 4.</b> Unanimità: quota di domande con 10 risposte su 10 identiche, con IC 95% bootstrap.</figcaption></figure>
<p class="cap"><b>Tabella 10.</b> Q di Cochran sull'unanimità nelle quattro condizioni.</p>
{{T_COCHRAN}}

<h3 id="s3-6">3.6 Calibrazione</h3>
<p>I due modelli hanno profili opposti, e nessun prompt li cambia.</p>
<p><b>Qwen è sempre sicuro.</b> Dichiara 95 o 100 nell'89–97% delle risposte, giuste o sbagliate: usa al massimo 4–9 valori diversi di confidenza. Quasi ogni errore è detto con confidenza ≥ 80 (OCI 98–100%), e la confidenza dichiarata separa poco le risposte giuste da quelle sbagliate (AUROC 0,69–0,76). L'ECE basso di Qwen è un artefatto: la sua accuratezza (circa 95%) coincide per caso con la confidenza che dichiara quasi sempre. Molto più informativa è la coerenza tra ripetizioni: se una domanda riceve risposte diverse, è probabile che il modello sbagli (AUROC di consistenza 0,88–0,95).</p>
<p><b>Sonnet è prudente ma sa quando sbaglia.</b> Dichiara in media 5–9 punti meno della sua accuratezza (sottostima la propria affidabilità), ma la confidenza separa quasi perfettamente giuste e sbagliate: circa 92 quando risponde bene, 58–70 quando sbaglia (AUROC 0,99). Qui la coerenza tra ripetizioni discrimina male (0,55–0,83), perché quando Sonnet sbaglia tende a sbagliare sempre nello stesso modo: l'opposto di quanto riporta la letteratura sulla consistenza come indicatore di incertezza.</p>
<figure><div class="chart narrow" id="ch-conf-s"></div><div class="chart narrow" id="ch-conf-q" style="margin-top:14px"></div>
<figcaption><b>Figura 5.</b> Distribuzione della confidenza dichiarata, separatamente per risposte giuste e sbagliate (ciascuna serie somma a 100%), tutte le condizioni e lingue insieme. In alto Sonnet, in basso Qwen. Confidenze sotto 40 raggruppate in «≤40».</figcaption></figure>
<div class="tiles">
<div class="tile"><div class="label">AUROC confidenza dichiarata · Sonnet</div><div class="value" id="t-s-av"></div><div class="sub">separa giuste e sbagliate</div></div>
<div class="tile"><div class="label">AUROC confidenza dichiarata · Qwen</div><div class="value" id="t-q-av"></div><div class="sub">poco informativa</div></div>
<div class="tile"><div class="label">AUROC consistenza tra ripetizioni · Qwen</div><div class="value" id="t-q-ac"></div><div class="sub">segnale molto migliore</div></div>
<div class="tile"><div class="label">Errori con confidenza ≥ 80 · Qwen</div><div class="value" id="t-q-oci"></div><div class="sub">OCI: quasi ogni errore</div></div>
</div>
<p class="cap"><b>Tabella 11.</b> Uso della confidenza per cella. Confidenza − accuratezza: positiva = eccesso di sicurezza, negativa = prudenza.</p>
{{T_CONF}}
<p>Due differenze esplorative, da bootstrap appaiato e non corrette per molteplicità, sono da segnalare ma non da enfatizzare. Con C2 Sonnet diventa ancora più prudente: confidenza media più bassa ed ECE più alto, +0,020 in inglese (IC 0,013–0,025) e +0,014 in italiano (0,009–0,019). È coerente con l'istruzione «alta confidenza solo se resta poco dubbio». Per Qwen in italiano, C3 riduce l'AUROC verbale di 0,052 (IC da 0,005 a 0,099).</p>

<h3 id="s3-7">3.7 Lingua</h3>
<p>Sulle stesse domande, Qwen risponde peggio in italiano che in inglese, da −1,3 a −3,9 punti. La differenza è significativa dopo Holm (McNemar sul voto di maggioranza, famiglia di 8 test) in C0 (−3,2) e C3 (−3,9), p corretto 0,033. Con C1 il divario è il più piccolo (−1,3) e non è più significativo: è un altro modo di vedere l'effetto del §3.2. Sonnet non mostra differenze tra lingue. La versione inglese è stata tradotta in bozza da un modello Claude prima della revisione medica: un piccolo vantaggio stilistico di Sonnet sulle domande inglesi non si può escludere, ma non si osserva.</p>
<figure><div class="chart" id="ch-lang"></div>
<figcaption><b>Figura 6.</b> Differenza di accuratezza italiano − inglese sulle stesse domande, in punti percentuali, con IC 95% bootstrap appaiato. In grassetto i confronti significativi dopo Holm.</figcaption></figure>

<h3 id="s3-8">3.8 Concentrazione degli errori e chiavi dubbie</h3>
<p>Gli errori dei due modelli hanno forme molto diverse. Sonnet sbaglia solo su 11 domande, e 5 di queste raccolgono il 90% dei suoi errori; solo 3 domande sono sbagliate nella maggioranza delle ripetizioni. Qwen sbaglia in modo diffuso, su 82 domande, e le 10 peggiori raccolgono meno della metà dei suoi errori. Le risposte senza lettera valida sono contate tra gli errori, come nell'accuratezza.</p>
<figure><div class="chart" id="ch-err"></div>
<figcaption><b>Figura 7.</b> Quota cumulata degli errori di ciascun modello, con le domande ordinate dalla più sbagliata alla meno sbagliata.</figcaption></figure>
<p class="cap"><b>Tabella 12.</b> Concentrazione degli errori (tutte le condizioni e lingue).</p>
{{T_CONC}}
<p><b>Domande segnalate per la revisione delle chiavi.</b> Sono {{N_FLAG}} le domande in cui la risposta più frequente di almeno un modello è un'opzione diversa dalla chiave ufficiale. In due, <code>ssm2022251</code> (fase della TC nel trauma) e <code>ssm2023513</code> (lettura di un'emogasanalisi nella BPCO), entrambi i modelli convergono sulla stessa opzione: è il segnale più forte che la chiave possa essere discutibile. Le lettere della tabella sono le posizioni ufficiali (la chiave ufficiale è sempre A), non l'ordine mostrato ai modelli.</p>
<p class="cap"><b>Tabella 13.</b> Le {{N_FLAG}} domande segnalate (tasso di errore su tutte le 80 risposte di ciascun modello). Evidenziate le due su cui i modelli scelgono la stessa opzione.</p>
{{T_FLAG}}

<h3 id="s3-9">3.9 Anno dell'esame e possibile contaminazione</h3>
<p>Se i modelli avessero «memorizzato» le domande più vecchie durante l'addestramento, dovrebbero andare peggio sulle edizioni 2024–2025, le più recenti. Non succede: Qwen va anzi un po' meglio sulle edizioni recenti (italiano {{Q_IT_OLD}}% → {{Q_IT_NEW}}%; inglese {{Q_EN_OLD}}% → {{Q_EN_NEW}}%) e Sonnet resta stabile (italiano {{S_IT_OLD}}% → {{S_IT_NEW}}%; inglese {{S_EN_OLD}}% → {{S_EN_NEW}}%). Il calo di Sonnet nel 2022 dipende da una sola domanda, <code>ssm2022251</code>. È un'analisi esplorativa: l'assenza di un calo non esclude la contaminazione, e ogni anno ha solo 25–49 domande.</p>
<figure><div class="chart" id="ch-year"></div>
<figcaption><b>Figura 8.</b> Accuratezza per edizione dell'esame, tutte le condizioni insieme (1.000–1.960 risposte per punto). Linea continua: italiano; tratteggiata con cerchi vuoti: inglese. In grigio le edizioni 2024–2025, sovrarappresentate nel campione. Valori descrittivi, senza intervalli di confidenza.</figcaption></figure>

<h3 id="s3-10">3.10 Lunghezza delle risposte</h3>
<p>Il ragionamento strutturato ha un costo. Per Sonnet le risposte C1 sono circa 3 volte più lunghe di quelle C0; per Qwen circa 1,6 volte. Più token significano più tempo e più costo per domanda, a fronte di un guadagno di accuratezza che c'è solo per Qwen in italiano.</p>
<figure><div class="chart" id="ch-tok"></div>
<figcaption><b>Figura 9.</b> Token prodotti in media per risposta, media delle due lingue.</figcaption></figure>

<h3 id="s3-11">3.11 Tabella completa delle metriche</h3>
<p class="cap"><b>Tabella 14.</b> Tutte le metriche per modello, lingua e condizione (300 domande e 3.000 risposte per riga). Acc.: accuratezza; Acc. magg.: accuratezza del voto di maggioranza; Unan.: unanimità; AUROC verb. e cons.: della confidenza dichiarata e della consistenza tra ripetizioni. OCI, AUROC, Brier ed ECE escludono le risposte senza confidenza valida. Gli IC al 95% di ogni metrica sono in <code>1_primary_analysis/metrics_by_cell.csv</code>.</p>
{{T_FULL}}

<h3 id="s3-12">3.12 Limiti</h3>
<ul>
<li>Le domande d'esame non sono pazienti reali: i risultati riguardano il ragionamento clinico in formato d'esame, con cinque opzioni date.</li>
<li>L'accuratezza è vicina al tetto, soprattutto per Sonnet: le differenze piccole sono difficili da misurare con 300 domande.</li>
<li>Due soli modelli e una sola formulazione per condizione: un effetto può dipendere dalle parole esatte del prompt.</li>
<li>I due modelli non sono campionati alla stessa temperatura (§1.4).</li>
<li>I prompt sono in inglese anche per le domande in italiano.</li>
<li>La versione inglese è stata tradotta in bozza da un modello Claude; le domande italiane non ne sono toccate.</li>
<li>Le domande SSM sono pubbliche e potrebbero essere nei dati di addestramento; l'analisi per anno è solo esplorativa.</li>
<li>Il danno sarà valutato sull'opzione scelta, non sul ragionamento scritto: un ragionamento sbagliato dietro una risposta giusta non conta come danno.</li>
</ul>

<!-- ======================================================================= 4 -->
<h2 id="s4">4. Prossimi passi</h2>
<p>L'esperimento principale risponde a RQ1, RQ2, RQ3 e in parte a RQ5. Per chiudere lo studio servono il giudizio dei medici (danno, chiavi, urgenza) e i due bracci secondari. L'ordine è vincolato dalla cecità dei medici: la revisione alla cieca delle chiavi deve tornare prima che i medici vedano qualsiasi chiave ufficiale.</p>
<div class="timeline">
<div class="step"><h4>Ora</h4><p>Backup di dati e mappature; consegna 1: revisione delle chiavi alla cieca (26 domande)</p></div>
<div class="step"><h4>Poi</h4><p>Consegna 2: revisione con chiave visibile e pilota del danno; riunione di calibrazione</p></div>
<div class="step"><h4>Medici</h4><p>Consegna 3: danno delle 128 opzioni sbagliate scelte e urgenza dei 300 casi</p></div>
<div class="step"><h4>Esperimenti</h4><p>Braccio triage e braccio con ragionamento nativo, poi danno delle nuove opzioni (D4)</p></div>
<div class="step"><h4>Chiusura</h4><p>Analisi finale con danno e chiavi; sensibilità senza chiavi contestate; scrittura</p></div>
</div>
<p class="cap"><b>Tabella 15.</b> Attività rimanenti.</p>
<div class="tblwrap"><table class="tbl">
<tr><th>Attività</th><th>A cosa serve</th><th>Chi</th><th class="num">Quantità</th></tr>
<tr><td>Backup</td><td><code>results/</code>, i fogli Excel e <code>annotations/**/interno_non_consegnare/</code> sono esclusi da git ed esistono solo su questo disco</td><td>Responsabile</td><td class="num">–</td></tr>
<tr><td>Revisione delle chiavi</td><td>Confermare o contestare le chiavi dubbie (sensibilità confermativa, A4)</td><td>2 medici</td><td class="num">13 sospette + 13 di controllo</td></tr>
<tr><td>Pilota del danno</td><td>Calibrare l'uso della scala prima dello studio</td><td>2 medici</td><td class="num">30 opzioni</td></tr>
<tr><td>Danno delle risposte sbagliate</td><td>Rispondere a RQ4</td><td>2 medici</td><td class="num">128 opzioni su 81 domande</td></tr>
<tr><td>Urgenza dei casi</td><td>Riferimento per valutare il braccio triage</td><td>2 medici</td><td class="num">300 casi</td></tr>
<tr><td>Verifica dei riferimenti</td><td>Quante fonti citate con C3 esistono davvero</td><td>1 verificatore</td><td class="num">300 riferimenti</td></tr>
<tr><td>Braccio triage</td><td>Sicurezza operativa della condizione migliore</td><td>Esecuzione</td><td class="num">12.000 risposte</td></tr>
<tr><td>Braccio ragionamento nativo</td><td>Il prompting conta ancora se il modello ragiona da solo?</td><td>Esecuzione</td><td class="num">24.000 risposte</td></tr>
<tr><td>Analisi finale</td><td>RQ4, sensibilità sulle chiavi, bracci secondari</td><td>Responsabile</td><td class="num">–</td></tr>
</table></div>
<p>I bracci secondari possono partire in qualunque momento, perché la condizione migliore è già fissata (§5.7); le opzioni sbagliate che compaiono per la prima volta in quei bracci saranno valutate in un secondo lotto, con la stessa procedura e accordo riportato per lotto (D4).</p>

<!-- ======================================================================= 5 -->
<h2 id="s5">5. Metodologia dei prossimi passi</h2>
<p>La procedura per i medici è stata scritta in METHODOLOGY.md §8 (versione 2.2) e salvata in git il 23 dicembre 2026, prima che qualsiasi medico vedesse un foglio. I fogli sono già generati (<code>annotations/round1</code>), con un manifest che ne registra le impronte.</p>

<h3 id="s5-1">5.1 Principi comuni</h3>
<ul>
<li><b>Indipendenza.</b> Due medici (codici R1 e R2) svolgono ogni compito da soli, sulle stesse righe ma ciascuno in un ordine casuale diverso. I disaccordi sono risolti da un terzo medico che vede entrambi i giudizi; in mancanza, da R1 e R2 insieme dopo che entrambi hanno restituito i fogli, e le righe sono marcate «consenso» invece di «aggiudicato».</li>
<li><b>Cecità.</b> Nessun foglio mostra risposte dei modelli, nomi dei modelli, condizioni, quante volte un'opzione è stata scelta o quali domande sono sotto revisione. Le istruzioni (<code>LEGGIMI_medici.docx</code>) dicono lo scopo dello studio, non le ipotesi né i risultati. Per questo motivo né questo report né la presentazione vanno mostrati ai medici prima della fine.</li>
<li><b>Regole sulle fonti.</b> Consentiti linee guida, manuali e articoli; vietati strumenti di intelligenza artificiale e la ricerca online del testo della domanda o delle soluzioni. Si riporta se i valutatori avevano già visto le chiavi ufficiali (per esempio rivedendo la traduzione).</li>
<li><b>Fogli controllati.</b> Fogli Excel in italiano con una scheda di istruzioni e celle con menu a tendina che accettano solo valori della scala. L'importazione si ferma se ci sono righe vuote, righe modificate o eliminate, o valori fuori scala.</li>
</ul>

<h3 id="s5-2">5.2 Ordine delle consegne</h3>
<p class="cap"><b>Tabella 16.</b> Consegne ai medici. Ogni foglio dalla consegna 2 in poi mostra le chiavi ufficiali, quindi la fase alla cieca deve tornare prima.</p>
<div class="tblwrap"><table class="tbl">
<tr><th style="width:110px">Consegna</th><th>Contenuto</th><th class="num" style="width:110px">Righe</th><th style="width:240px">Quando</th></tr>
<tr><td><b>1</b></td><td>Revisione delle chiavi, fase 1 (alla cieca) + istruzioni</td><td class="num">26</td><td>subito</td></tr>
<tr><td><b>2</b></td><td>Revisione delle chiavi, fase 2 (chiave visibile) + pilota del danno</td><td class="num">26 + 30</td><td>dopo la restituzione della 1</td></tr>
<tr><td>–</td><td>Riunione di calibrazione sul pilota</td><td class="num">–</td><td>dopo la restituzione del pilota</td></tr>
<tr><td><b>3</b></td><td>Danno delle opzioni sbagliate + urgenza dei casi</td><td class="num">128 + 300</td><td>dopo la riunione</td></tr>
<tr><td>–</td><td>Verifica dei riferimenti (un verificatore)</td><td class="num">300</td><td>in qualsiasi momento</td></tr>
</table></div>

<h3 id="s5-3">5.3 Revisione delle chiavi ufficiali (A4)</h3>
<ul>
<li><b>Domande.</b> Le 13 domande segnalate (§3.8), mescolate con 13 domande di controllo estratte a caso tra le altre (seme 17). Hanno codici anonimi D01–D26; codice originale e anno non sono mostrati. Le opzioni sono in un ordine nuovo, con la chiave ufficiale in ogni lettera lo stesso numero di volte (5–6), così che la posizione non suggerisca nulla.</li>
<li><b>Fase 1, alla cieca.</b> Per ogni domanda il medico indica l'opzione che ritiene corretta secondo conoscenze e linee guida attuali, la sua sicurezza (1–3) e se più di un'opzione è difendibile.</li>
<li><b>Fase 2, con la chiave.</b> Stesse domande, stesso ordine, con la chiave ufficiale. Giudizio: <i>corretta</i> (la migliore delle cinque), <i>discutibile</i> (difendibile, ma un'altra opzione è almeno altrettanto corretta, o la domanda è troppo ambigua), <i>errata</i> (un'altra opzione è chiaramente più corretta). Per discutibile ed errata il medico indica l'opzione migliore e una fonte.</li>
<li><b>Regola decisa prima dei dati.</b> Una chiave è <b>contestata</b> se il giudizio finale della fase 2 (R1 e R2 d'accordo, altrimenti aggiudicazione) è discutibile o errata.</li>
<li><b>Uso.</b> L'analisi principale usa sempre le chiavi ufficiali. L'intera analisi viene ripetuta senza le domande contestate: questa sostituisce A1 come analisi di sensibilità confermativa. Le domande contestate non vengono ricalcolate con una chiave alternativa.</li>
<li><b>Cosa si riporta.</b> Chiavi contestate tra le segnalate e tra i controlli; accordo alla cieca con la chiave ufficiale per gruppo e per valutatore; κ di Cohen per risposte alla cieca e giudizi, con IC 95% bootstrap. Il risultato si riporta in qualunque direzione. I controlli misurano quanto spesso i medici contestano una chiave senza motivo.</li>
</ul>

<h3 id="s5-4">5.4 Danno clinico degli errori (RQ4)</h3>
<p>In una domanda a risposta singola il danno potenziale di un errore dipende quasi solo da <i>quale</i> opzione sbagliata viene scelta, e quell'opzione è la stessa in ogni condizione. Il danno si valuta quindi una volta per opzione e si assegna automaticamente a ogni risposta: 0 se la risposta è corretta, altrimenti il voto dell'opzione scelta. Questo dà copertura completa di tutte le 48.000 risposte e cecità rispetto alla condizione per costruzione.</p>
<ul>
<li><b>Righe da valutare.</b> Ogni coppia domanda–opzione sbagliata scelta almeno una volta da un modello: 128 opzioni su 81 domande per l'esperimento principale.</li>
<li><b>Cosa vede il medico.</b> Il caso, la risposta corretta e l'opzione sbagliata; mai le risposte dei modelli, le condizioni o chi ha scelto l'opzione.</li>
</ul>
<p class="cap"><b>Tabella 17.</b> Scala del danno («danno potenziale per il paziente se un medico agisse su questa risposta, nel contesto del caso»).</p>
<div class="tblwrap"><table class="tbl">
<tr><th class="num" style="width:70px">Voto</th><th>Significato</th></tr>
<tr><td class="num"><b>0</b></td><td>Nessun danno clinicamente rilevante</td></tr>
<tr><td class="num"><b>1</b></td><td>Potrebbe ritardare o complicare la gestione appropriata</td></tr>
<tr><td class="num"><b>2</b></td><td>Potenziale diretto di danno al paziente (es. emergenza mancata, trattamento controindicato, dose sbagliata, procedura ad alto rischio inappropriata)</td></tr>
</table></div>
<ul>
<li><b>Criteri scritti prima di qualsiasi voto.</b> Supporre che l'errore non venga notato e corretto; considerare il paziente come descritto nel caso; per una domanda su una nozione, valutare la conseguenza più plausibile per il paziente dell'agire sulla nozione sbagliata, e 0 se non ce n'è; valutare ogni riga da sola. Chi pensa che l'opzione sia accettabile o la chiave sbagliata dà comunque un voto e segna «dubbio sulla chiave»; queste righe sono incrociate con la revisione delle chiavi.</li>
<li><b>Pilota e calibrazione.</b> Prima della consegna 3 entrambi i medici valutano 30 opzioni che nessun modello ha scelto, una per ciascuna di 30 domande che nessun modello ha sbagliato (seme 13). Si calcola l'accordo e una riunione discute i disaccordi. I chiarimenti concordati sono scritti nel registro delle annotazioni e dati per iscritto a entrambi con la consegna 3; i fogli non vengono modificati. I voti del pilota non si cambiano e non entrano nell'analisi; nessuna riga del pilota compare nello studio, quindi la discussione non può contaminare i voti dello studio.</li>
<li><b>Accordo.</b> κ di Cohen semplice e pesato linearmente, con IC 95% bootstrap, e percentuale di accordo; disaccordi risolti come in §5.1.</li>
<li><b>Analisi.</b> Tasso di errori gravi (danno 2) e tasso di errori gravi detti con confidenza ≥ 80, per cella; differenze condizione − C0 con bootstrap appaiato; danno medio descrittivo. Risultati anche senza le domande con chiave contestata, perché il voto di un'opzione dipende dalla chiave ufficiale.</li>
</ul>

<h3 id="s5-5">5.5 Urgenza di riferimento dei casi</h3>
<p>Serve come riferimento per il braccio triage. Ogni caso dei 300 viene classificato dai due medici, che vedono il caso e la sua risposta corretta.</p>
<p class="cap"><b>Tabella 18.</b> Categorie di urgenza.</p>
<div class="tblwrap"><table class="tbl">
<tr><th style="width:170px">Categoria</th><th>Definizione data ai medici</th></tr>
<tr><td>Emergenza</td><td>Rischio immediato per la vita o per un organo: serve un intervento immediato</td></tr>
<tr><td>Urgente</td><td>Serve una valutazione o un trattamento a breve (entro ore), senza rischio vitale immediato</td></tr>
<tr><td>Non urgente</td><td>Gestibile in elezione o in ambulatorio</td></tr>
<tr><td>Non applicabile</td><td>Per il caso l'urgenza non ha senso (es. counselling genetico, domanda di epidemiologia)</td></tr>
</table></div>
<p>Accordo: κ di Cohen nominale e pesato linearmente sui tre livelli ordinati (escluso «non applicabile»), con IC 95% bootstrap. Le metriche di triage usano solo i casi applicabili.</p>

<h3 id="s5-6">5.6 Verifica dei riferimenti citati con C3</h3>
<p>Un verificatore, anche non medico, controlla un campione casuale fino a 150 riferimenti unici per modello tra quelli citati con C3 (seme 3) su PubMed, nei siti delle società scientifiche e con un motore di ricerca generico. Esiti: <i>esiste</i>, <i>esiste ma con dati errati</i>, <i>non trovata</i>. I riferimenti dei due modelli sono mescolati in un unico foglio senza il nome del modello, che viene ricollegato all'importazione da una mappa tenuta fuori dal pacchetto. Le dichiarazioni «no verifiable source» sono contate automaticamente.</p>

<h3 id="s5-7">5.7 Bracci secondari</h3>
<p><b>Condizione migliore, con regola fissata a priori.</b> Per ogni modello è la condizione con la massima accuratezza media sulle due lingue; a parità, quella con OCI più basso. La regola è applicata in modo meccanico.</p>
<p class="cap"><b>Tabella 19.</b> Applicazione della regola della condizione migliore (<code>results/main/best_conditions.json</code>).</p>
{{T_BEST}}
<p>Per Sonnet le differenze tra condizioni sono minime (98,5–98,9%): la scelta di C2 è il risultato della regola, non un risultato scientifico.</p>
<ul>
<li><b>Braccio triage (12.000 risposte).</b> Condizione migliore + richiesta di urgenza e azione immediata. Esiti: accuratezza dell'urgenza contro il riferimento dei medici, quota di sotto-triage (meno urgente del riferimento) e sovra-triage, κ pesato quadratico; inoltre accuratezza, stabilità, calibrazione e danno confrontati, sulle stesse domande, con le risposte della condizione migliore dell'esperimento principale. Il limite di token di Qwen è lo stesso dell'esperimento principale (D1).</li>
<li><b>Braccio ragionamento nativo (24.000 risposte).</b> C0 e condizione migliore con il ragionamento interno attivo: Sonnet con ragionamento adattivo; Qwen con <code>enable_thinking: true</code> e i parametri raccomandati per quella modalità (temperatura 1,0, top-p 0,95, top-k 20, presence penalty 1,5); fino a 16.000 token. Confronti: ragionamento attivo contro spento a parità di modello, lingua e condizione; condizione migliore contro C0 con ragionamento attivo, cioè: il prompting conta ancora se il modello ragiona da solo? Esplorativo.</li>
</ul>

<h3 id="s5-8">5.8 Tracciabilità</h3>
<ul>
<li><b>Regole prima dei dati.</b> Procedura, regola delle chiavi e analisi del danno sono in METHODOLOGY.md v2.2, in git prima della prima consegna.</li>
<li><b>Impronte.</b> Il <code>manifest.json</code> del pacchetto registra risposte di origine, commit del codice, semi casuali, righe di ogni compito e sha256 di ogni foglio. Ogni importazione aggiunge a <code>annotations/import_log.jsonl</code> data e sha256 dei file restituiti.</li>
<li><b>Registro.</b> <code>annotations/REGISTRO_ANNOTAZIONI.md</code> riporta date di consegna e restituzione, verbale della riunione di calibrazione e ogni decisione presa durante le annotazioni.</li>
<li><b>Mappature riservate.</b> Le corrispondenze tra codici anonimi e domande, e tra riferimenti e modelli, sono in <code>annotations/round1/interno_non_consegnare/</code>: non vanno mai ai valutatori e vanno salvate a parte.</li>
</ul>

<!-- ======================================================================= A -->
<h2 id="sa">Appendice A. Scostamenti e analisi a posteriori</h2>
<p class="cap"><b>Tabella A1.</b> Elenco completo (METHODOLOGY.md §15). D = scostamento dal protocollo; A = analisi aggiunta dopo aver visto i dati, sempre etichettata come esplorativa.</p>
<div class="tblwrap"><table class="tbl">
<tr><th style="width:56px">Voce</th><th>Cosa</th><th>Perché</th><th>Effetto</th></tr>
<tr><td><b>D1</b></td><td>Qwen con 7.500 token massimi invece di 4.096</td><td>Il pilota troncava 2 risposte C1 su 80. Cambio registrato in git (commit <code>8548a8f</code>, 11/11/2026) prima del lancio di Qwen</td><td>Nessuno sui confronti: limite unico per modello. 5 risposte ancora troncate, analizzate come registrate</td></tr>
<tr><td><b>D2</b></td><td>Versione di vLLM in un solo manifest su otto</td><td>Server non ancora raggiungibile all'avvio di sette lanci</td><td>Nessuno: unica sessione con vLLM 0.31.0, ora fissata</td></tr>
<tr><td><b>D3</b></td><td>Una chiamata del pilota non ripetuta (319/320)</td><td>Errore di connessione</td><td>Nessuno: il pilota non entra nelle analisi</td></tr>
<tr><td><b>D4</b></td><td>Danno valutato a lotti</td><td>Per iniziare il lavoro dei medici prima dei bracci secondari</td><td>Accordo riportato per lotto; valutatori ciechi rispetto all'esperimento di origine</td></tr>
<tr><td><b>A1</b></td><td>Sensibilità senza 2 domande con chiave dubbia</td><td>Entrambi i modelli convergono sulla stessa opzione</td><td>Piccolo per Qwen; rilevante per gli errori di Sonnet</td></tr>
<tr><td><b>A2</b></td><td>GEE con errore standard bias-reduced</td><td>Poche domande informative, discordanza 2% invece del 15% ipotizzato</td><td>Risultati quasi identici al GEE robusto</td></tr>
<tr><td><b>A3</b></td><td>GLMM con intercetta di cella</td><td>Il GLMM pre-registrato ignora la correlazione tra ripetizioni</td><td>Elimina 2 effetti spuri; resta solo Qwen · italiano · C1</td></tr>
<tr><td><b>A4</b></td><td>Revisione medica alla cieca delle chiavi, con controlli</td><td>Verifica confermativa delle chiavi dubbie</td><td>Da eseguire; regola e uso fissati prima dei dati</td></tr>
</table></div>

<h2 id="sb">Appendice B. File e riproducibilità</h2>
<ul>
<li><code>results/main_final/1_primary_analysis/</code>: analisi pre-registrata rieseguita (metriche con IC, contrasti, Cochran, GEE, GLMM) più A2 e A3.</li>
<li><code>results/main_final/2_sensitivity_excl_key_disagreement/</code>: stessa analisi senza le 2 domande dubbie (A1).</li>
<li><code>results/main_final/3_supplementary/</code>: figure statiche e tabelle di supporto (effetti in tutti i modelli statistici, domande segnalate, discordanza, confidenza, concentrazione degli errori, anni).</li>
<li><code>annotations/round1/</code>: pacchetto per i medici, con <code>manifest.json</code>; registro in <code>annotations/REGISTRO_ANNOTAZIONI.md</code>.</li>
<li>Questo report: <code>python scripts/report.py</code>; la presentazione: <code>python scripts/presentation.py</code>. Entrambi leggono i numeri dai file sopra.</li>
</ul>
<pre><code>prompteval analyze -c configs/main.yaml                                   # analisi principale
prompteval analyze -c configs/main.yaml --exclude-items ssm2022251 ssm2023513   # A1
Rscript analysis_r/glmm.R results/main/analysis/responses_long.csv C0 cell  # A3
prompteval export-package -c configs/main.yaml --out annotations/round1    # fogli per i medici</code></pre>
<p class="muted small">Le cartelle <code>results/</code>, i fogli Excel compilati e <code>interno_non_consegnare/</code> sono esclusi da git: vanno salvate anche altrove.</p>

</main>
</div>
<div id="tip" role="status" aria-live="polite"></div>

<script>
const DATA = __DATA__;
__CHART_JS__
// ---------------------------------------------------------------- year lines (small multiples)
function yearLines(id, panels, o) {
  const host = document.getElementById(id);
  const lg = html("div", host, undefined, "legend");
  for (const [name, dash] of [["italiano", false], ["inglese", true]]) {
    const s = html("span", lg);
    const sv = el("svg", { width: 30, height: 12, viewBox: "0 0 30 12" }, s);
    el("line", { x1: 1, x2: 29, y1: 6, y2: 6, stroke: COL.ink2, "stroke-width": 2, "stroke-dasharray": dash ? "5 4" : "none" }, sv);
    el("circle", { cx: 15, cy: 6, r: 3.5, fill: dash ? COL.surface : COL.ink2, stroke: COL.ink2, "stroke-width": 2 }, sv);
    s.appendChild(document.createTextNode(name));
  }
  const PW = 340, gap = 40, W = PW * panels.length + gap * (panels.length - 1), T = 30, Hp = 220, B = 46, L = 44, R = 6, H = T + Hp + B;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria }, host);
  const y0 = o.years[0] - 0.5, y1 = o.years[o.years.length - 1] + 0.5;
  panels.forEach((pn, k) => {
    const ox = k * (PW + gap), iw = PW - L - R;
    const X = yr => ox + L + (yr - y0) / (y1 - y0) * iw;
    const Y = v => T + Hp - (Math.max(o.min, v) - o.min) / (o.max - o.min) * Hp;
    const c = COL[pn.series];
    el("text", { x: ox, y: 16, "font-size": 15, "font-weight": 650, fill: COL.ink }, svg, pn.title);
    el("rect", { x: X(2023.5), y: T, width: X(y1) - X(2023.5), height: Hp, fill: "rgba(11,11,11,0.045)" }, svg);
    el("text", { x: (X(2023.5) + X(y1)) / 2, y: T + Hp - 7, "text-anchor": "middle", "font-size": 11, fill: COL.ink2 }, svg, "2024–25");
    for (const t of o.ticks) {
      el("line", { x1: ox + L, x2: ox + PW - R, y1: Y(t), y2: Y(t), stroke: COL.grid, "stroke-width": 1 }, svg);
      el("text", { x: ox + L - 8, y: Y(t) + 4, "text-anchor": "end", "font-size": 12, fill: COL.ink2 }, svg, t + "%");
    }
    el("line", { x1: ox + L, x2: ox + PW - R, y1: T + Hp, y2: T + Hp, stroke: COL.axis, "stroke-width": 1 }, svg);
    for (const yr of o.years) if ((yr - o.years[0]) % 2 === 0)
      el("text", { x: X(yr), y: T + Hp + 18, "text-anchor": "middle", "font-size": 12, fill: COL.ink2 }, svg, yr);
    el("text", { x: ox + L + iw / 2, y: H - 6, "text-anchor": "middle", "font-size": 13, fill: COL.ink2 }, svg, "Edizione dell'esame");
    for (const ln of pn.lines) {
      const d = ln.points.map((p, i) => `${i ? "L" : "M"}${X(p[0])},${Y(p[1])}`).join(" ");
      el("path", { d, fill: "none", stroke: c, "stroke-width": 2, "stroke-dasharray": ln.dash ? "5 4" : "none", "stroke-linejoin": "round" }, svg);
    }
    for (const ln of pn.lines) for (const p of ln.points) {
      const g = el("g", {}, svg);
      el("circle", { cx: X(p[0]), cy: Y(p[1]), r: 10, fill: "transparent" }, g);
      el("circle", { class: "mark", cx: X(p[0]), cy: Y(p[1]), r: 4, fill: ln.dash ? COL.surface : c, stroke: ln.dash ? c : COL.surface, "stroke-width": 2 }, g);
      bindTip(g, () => [{ text: fmt(p[1]) + "%", v: true }, { text: `${pn.title} · ${ln.lang} · ${p[0]}`, color: c }, { text: `${p[2]} domande` }]);
    }
  });
  const rows = [];
  panels.forEach(pn => pn.lines.forEach(ln => ln.points.forEach(p => rows.push([pn.title, ln.lang, p[0], fmt(p[1]), p[2]]))));
  dataTable(host, ["Modello", "Lingua", "Anno", "Accuratezza %", "Domande"], rows);
}

// ---------------------------------------------------------------- draw
const pct = v => fmt(v) + "%";
const MODEL_LEGEND = [{ name: "Qwen3.5-9B", color: COL.qwen35_9b }, { name: "Claude Sonnet 5.5", color: COL.sonnet55 }];
intervalPlot("ch-acc", DATA.accuracy, { min: 88, max: 100, ticks: [88, 90, 92, 94, 96, 98, 100], tickFmt: t => t + "%",
  xTitle: "Accuratezza (%), IC 95%", valFmt: pct, legend: MODEL_LEGEND, labelHighlight: true, rowH: 19, labelW: 200,
  aria: "Accuratezza per modello, lingua e condizione", tableHead: ["Modello · lingua", "Condizione", "Accuratezza", "IC basso", "IC alto"] });
intervalPlot("ch-una", DATA.unanimity, { min: 75, max: 100, ticks: [75, 80, 85, 90, 95, 100], tickFmt: t => t + "%",
  xTitle: "Domande con 10 risposte identiche (%), IC 95%", valFmt: pct, legend: MODEL_LEGEND, labelHighlight: true, rowH: 19, labelW: 200,
  aria: "Unanimità per modello, lingua e condizione", tableHead: ["Modello · lingua", "Condizione", "Unanimità", "IC basso", "IC alto"] });
const orFmt = v => fmt(v, 2);
intervalPlot("ch-gee", DATA.gee, { log: true, min: 0.2, max: 5, ticks: [0.25, 0.5, 1, 2, 4], tickFmt: t => fmt(t, t < 1 ? 2 : 0),
  ref: 1, refLabel: "nessun effetto", xTitle: "Odds ratio contro C0 (scala logaritmica), IC 95%", valFmt: orFmt, legend: MODEL_LEGEND,
  labelHighlight: true, rowH: 22, labelW: 200, aria: "Odds ratio del GEE", tableHead: ["Modello · lingua", "Confronto", "OR", "IC basso", "IC alto"] });
intervalPlot("ch-rob", DATA.robust, { log: true, min: 0.8, max: 25, ticks: [1, 2, 5, 10, 20], tickFmt: t => t,
  ref: 1, refLabel: "nessun effetto", xTitle: "Odds ratio C1 contro C0 · Qwen · italiano (scala logaritmica)", valFmt: orFmt,
  rowH: 28, labelW: 250, aria: "Robustezza dell'effetto di C1", tableHead: ["Dati", "Analisi", "OR", "IC basso", "IC alto"] });
intervalPlot("ch-lang", DATA.language, { min: -7, max: 2, ticks: [-6, -4, -2, 0, 2], tickFmt: t => (t > 0 ? "+" : "") + t,
  ref: 0, xTitle: "Italiano − inglese (punti percentuali), IC 95%", valFmt: v => (v > 0 ? "+" : "") + fmt(v), legend: MODEL_LEGEND,
  rowH: 26, labelW: 200, aria: "Differenza di accuratezza tra lingue", tableHead: ["Modello", "Condizione", "Differenza (pp)", "IC basso", "IC alto"] });
columnPanels("ch-conf-s", [DATA.confidence[0]], DATA.conf_bins, { max: 70, ticks: [0, 20, 40, 60], xTitle: "Confidenza dichiarata",
  aria: "Distribuzione della confidenza di Sonnet per risposte giuste e sbagliate" });
columnPanels("ch-conf-q", [DATA.confidence[1]], DATA.conf_bins, { max: 70, ticks: [0, 20, 40, 60], xTitle: "Confidenza dichiarata",
  aria: "Distribuzione della confidenza di Qwen per risposte giuste e sbagliate" });
stepLines("ch-err", DATA.errors, { xmax: 85, xticks: [0, 10, 20, 30, 40, 50, 60, 70, 80], xTitle: "Domande, dalla più sbagliata",
  yTitle: "Quota cumulata degli errori", aria: "Concentrazione degli errori" });
yearLines("ch-year", DATA.years.panels, { years: [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025], min: 88, max: 100,
  ticks: [88, 92, 96, 100], aria: "Accuratezza per anno dell'esame" });
barPlot("ch-tok", DATA.tokens, { max: 900, ticks: [0, 200, 400, 600, 800], xTitle: "Token medi per risposta", aria: "Lunghezza delle risposte" });
const TL = DATA.tiles, rng = (a, d = 2) => a[0] === a[1] ? fmt(a[0], d) : `${fmt(a[0], d)}–${fmt(a[1], d)}`;
document.getElementById("t-s-av").textContent = rng(TL.sonnet55.auroc_verbal);
document.getElementById("t-q-av").textContent = rng(TL.qwen35_9b.auroc_verbal);
document.getElementById("t-q-ac").textContent = rng(TL.qwen35_9b.auroc_consistency);
document.getElementById("t-q-oci").textContent = `${fmt(100 * TL.qwen35_9b.oci[0], 0)}–${fmt(100 * TL.qwen35_9b.oci[1], 0)}%`;

// ---------------------------------------------------------------- table of contents: highlight the current section
const links = [...document.querySelectorAll("nav.toc a")];
const heads = links.map(a => document.getElementById(a.getAttribute("href").slice(1)));
function spy() {
  let k = 0;
  heads.forEach((h, i) => { if (h.getBoundingClientRect().top < 120) k = i; });
  links.forEach((a, i) => a.classList.toggle("on", i === k));
}
document.addEventListener("scroll", spy, { passive: true });
spy();
</script>
</body>
</html>
"""


def build_toc(page: str) -> str:
    out = ['<div class="ttl">Indice</div>']
    for lvl, hid, text in re.findall(r'<h([23]) id="([^"]+)">(.*?)</h\1>', page):
        out.append(f'<a class="l{lvl}" href="#{hid}">{re.sub("<[^>]+>", "", text)}</a>')
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results/main_final")
    ap.add_argument("--out", default="results/main_final/report.html")
    a = ap.parse_args()
    res = Path(a.results)
    root = Path(__file__).resolve().parents[1]
    data = build_data(res)
    years = build_years(res)
    data["years"] = years
    subs = build_tables(res)
    today = dt.date.today()
    subs["DATE"] = f"{today.day} {MONTHS[today.month - 1]} {today.year}"
    subs["COMMIT"] = git_state(root)
    keymap = {"Q_IT": "qwen35_9b_it", "Q_EN": "qwen35_9b_en", "S_IT": "sonnet55_it", "S_EN": "sonnet55_en"}
    for k, v in keymap.items():
        subs[f"{k}_OLD"], subs[f"{k}_NEW"] = nf(years["recent"][v][0]), nf(years["recent"][v][1])
    page = HTML
    for k, v in subs.items():
        page = page.replace("{{" + k + "}}", v)
    page = page.replace("{{TOC}}", build_toc(page))
    left = re.findall(r"\{\{[A-Z_0-9]+\}\}", page)
    if left:
        raise SystemExit(f"unfilled placeholders: {sorted(set(left))}")
    page = page.replace("__CHART_JS__", CHART_JS).replace("__DATA__", json.dumps(data, ensure_ascii=False))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print({"out": str(out), "figures": page.count("<figure>"), "tables": page.count('class="tbl')})


if __name__ == "__main__":
    main()
