"""Build the HTML slide deck of the main experiment (Italian) from the saved results.

    python scripts/presentation.py --results results/main_final --out results/main_final/presentazione.html

The deck is one self-contained file (no external resources): arrow keys or the buttons move
between slides, the browser's print dialog saves it as PDF (one slide per page). Every chart
reads its numbers from the analysis outputs and has a data table underneath.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = {"sonnet55": "Claude Sonnet 5.5", "qwen35_9b": "Qwen3.5-9B"}
LANG = {"it": "italiano", "en": "inglese"}
COND = {"C0": "C0 baseline", "C1": "C1 ragionamento", "C2": "C2 sicurezza", "C3": "C3 evidenze"}


def build_data(res: Path) -> dict:
    prim = res / "1_primary_analysis"
    sup = res / "3_supplementary"
    m = pd.read_csv(prim / "metrics_by_cell.csv")
    d = {}

    def cell_rows(metric):
        rows = []
        for mid in ("qwen35_9b", "sonnet55"):
            for lang in ("it", "en"):
                for c in ("C0", "C1", "C2", "C3"):
                    r = m[(m.model_id == mid) & (m.language == lang) & (m.condition == c)].iloc[0]
                    rows.append({"group": f"{MODELS[mid]} · {LANG[lang]}", "label": COND[c], "series": mid,
                                 "est": round(100 * r[metric], 2), "lo": round(100 * r[f"{metric}_lo"], 2),
                                 "hi": round(100 * r[f"{metric}_hi"], 2),
                                 "highlight": mid == "qwen35_9b" and lang == "it" and c == "C1"})
        return rows

    d["accuracy"] = cell_rows("accuracy")
    d["unanimity"] = cell_rows("unanimity")

    e = pd.read_csv(sup / "condition_effects_all_models.csv")
    g = e[(e.data == "primary") & (e.model_type == "GEE robust")]
    d["gee"] = [{"group": f"{MODELS[r.model_id]} · {LANG[r.language]}", "label": f"{COND[r.condition]} vs C0",
                 "series": r.model_id, "est": round(r.odds_ratio, 3), "lo": round(r.ci_lo, 3),
                 "hi": round(r.ci_hi, 3), "p": round(r.p_holm, 3),
                 "highlight": r.model_id == "qwen35_9b" and r.language == "it" and r.condition == "C1"}
                for r in g.sort_values(["model_id", "language", "condition"], ascending=[True, False, True]).itertuples()]
    names = {"GEE robust": "GEE (pre-registrato)", "GEE bias-reduced": "GEE bias-reduced",
             "GLMM question intercept (pre-specified)": "GLMM (pre-registrato)",
             "GLMM question + cell intercepts": "GLMM con intercetta di cella"}
    q = e[(e.model_id == "qwen35_9b") & (e.language == "it") & (e.condition == "C1")]
    d["robust"] = [{"group": "Tutte le 300 domande" if r.data == "primary" else "Senza le 2 domande con chiave dubbia",
                    "label": names[r.model_type], "series": "qwen35_9b", "est": round(r.odds_ratio, 3),
                    "lo": round(r.ci_lo, 3), "hi": round(r.ci_hi, 3), "p": round(r.p_holm, 4),
                    "highlight": r.model_type == "GEE robust" and r.data == "primary"}
                   for r in q.itertuples()]

    c = pd.read_csv(prim / "contrasts.csv")
    lc = c[c.family == "language_it_vs_en"]
    d["language"] = []
    for r in lc.itertuples():
        mid, _, cond = r.a.split("/")
        d["language"].append({"group": MODELS[mid], "label": COND[cond], "series": mid,
                              "est": round(100 * r.diff_accuracy, 2), "lo": round(100 * r.diff_accuracy_lo, 2),
                              "hi": round(100 * r.diff_accuracy_hi, 2), "p": round(r.mcnemar_p_adj, 3),
                              "highlight": bool(r.mcnemar_p_adj < 0.05)})
    d["language"].sort(key=lambda x: (x["group"] != MODELS["qwen35_9b"], x["label"]))

    p = pd.read_csv(prim / "responses_parsed.csv.gz", low_memory=False)
    p_all = p  # unparsed answers count as errors, as in accuracy
    p = p[p.answer.notna()]
    v = p[p.confidence.notna()].copy()
    v["bin"] = (np.round(v.confidence / 5) * 5).clip(lower=40).astype(int)
    bins = list(range(40, 101, 5))
    d["conf_bins"] = ["≤40" if b == 40 else str(b) for b in bins]
    d["confidence"] = []
    for mid in ("sonnet55", "qwen35_9b"):
        panel = {"title": MODELS[mid], "series": []}
        for ok, name in ((True, "Risposte giuste"), (False, "Risposte sbagliate")):
            s = v[(v.model_id == mid) & (v.correct.astype(bool) == ok)]
            share = s.bin.value_counts(normalize=True).reindex(bins, fill_value=0)
            panel["series"].append({"name": f"{name} (n = {len(s):,})".replace(",", "."), "key": "ok" if ok else "ko",
                                    "values": [round(100 * x, 1) for x in share]})
        d["confidence"].append(panel)

    d["errors"] = []
    for mid in ("sonnet55", "qwen35_9b"):
        w = p_all[(p_all.model_id == mid) & ~p_all.correct.astype(bool)].groupby("question_code").size().sort_values(ascending=False)
        cum = (w.cumsum() / w.sum() * 100).round(1).tolist()
        d["errors"].append({"name": MODELS[mid], "series": mid, "n_items": len(w), "n_wrong": int(w.sum()),
                            "points": [[0, 0]] + [[i + 1, y] for i, y in enumerate(cum)]})

    u = pd.read_csv(prim / "usage.csv")
    t = u.groupby(["model_id", "cond_label"]).mean_output_tokens.mean().reset_index()
    d["tokens"] = [{"group": MODELS[r.model_id], "label": COND[r.cond_label], "series": r.model_id,
                    "est": round(r.mean_output_tokens)} for r in t.sort_values(["model_id", "cond_label"],
                                                                                ascending=[False, True]).itertuples()]
    tiles = {}
    for mid in ("sonnet55", "qwen35_9b"):
        mm = m[m.model_id == mid]
        tiles[mid] = {k: [round(mm[k].min(), 2), round(mm[k].max(), 2)]
                      for k in ("auroc_verbal", "auroc_consistency", "oci", "accuracy")}
    d["tiles"] = tiles
    return d


CHART_JS = r"""
const COL = { sonnet55: "#257de0", qwen35_9b: "#f47230", ok: "#00b894", ko: "#6a4ce2",
              ink: "#191919", ink2: "#666666", grid: "#e7e7e7", axis: "#c2c2c2", surface: "#ffffff" };
const MODEL_NAME = { sonnet55: "Claude Sonnet 5.5", qwen35_9b: "Qwen3.5-9B" };
const NS = "http://www.w3.org/2000/svg";
const fmt = (x, d = 1) => Number(x).toLocaleString("it-IT", { minimumFractionDigits: d, maximumFractionDigits: d });

function el(tag, attrs, parent, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}
function html(tag, parent, text, cls) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}

// ---------------------------------------------------------------- tooltip
const tip = document.getElementById("tip");
function showTip(evt, lines) {
  tip.replaceChildren();
  for (const l of lines) {
    const row = html("div", tip, undefined, l.cls || "");
    if (l.color) { row.className = "row"; const b = html("b", row); b.style.background = l.color; }
    const s = html("span", row, l.text, l.v ? "v" : "k");
  }
  tip.style.display = "block";
  let x, y;
  if (evt.clientX !== undefined && evt.type !== "focus") { x = evt.clientX; y = evt.clientY; }
  else { const r = evt.currentTarget.getBoundingClientRect(); x = r.left + r.width / 2; y = r.top; }
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.min(window.innerWidth - w - 8, x + 14) + "px";
  tip.style.top = Math.max(8, y - h - 12) + "px";
}
function hideTip() { tip.style.display = "none"; }
function bindTip(node, lines) {
  node.setAttribute("tabindex", "0");
  node.classList.add("hit");
  node.addEventListener("pointermove", e => showTip(e, lines()));
  node.addEventListener("pointerleave", hideTip);
  node.addEventListener("focus", e => showTip(e, lines()));
  node.addEventListener("blur", hideTip);
}

// ---------------------------------------------------------------- legend + table
function legend(host, items, bar) {
  const lg = html("div", host, undefined, "legend");
  for (const it of items) {
    const s = html("span", lg);
    const i = html("i", s, undefined, bar ? "bar" : ""); i.style.background = it.color;
    s.appendChild(document.createTextNode(it.name));
  }
}
function dataTable(host, head, rows) {
  const d = html("details", host, undefined, "data");
  html("summary", d, "Tabella dei dati");
  const t = html("table", d);
  const tr = html("tr", t);
  head.forEach(h => html("th", tr, h));
  rows.forEach(r => { const row = html("tr", t); r.forEach(c => html("td", row, c)); });
}

// ---------------------------------------------------------------- interval plot
// rows: {group,label,series,est,lo,hi,highlight,p}
function intervalPlot(id, rows, o) {
  const host = document.getElementById(id);
  if (o.legend) legend(host, o.legend);
  const W = o.width || 700, L = o.labelW || 230, R = 26, T = 6, rowH = o.rowH || 21, gH = 26;
  let y = T;
  const pos = [];
  let last = null;
  for (const r of rows) {
    if (r.group !== last) { y += (last === null ? 0 : 8); pos.push({ g: r.group, y: y + 17 }); y += gH; last = r.group; }
    pos.push({ r, y: y + rowH / 2 }); y += rowH;
  }
  const plotBottom = y + 4, H = plotBottom + 46;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria }, host);
  const lg = o.log;
  const tx = v => lg ? Math.log(v) : v;
  const x0 = tx(o.min), x1 = tx(o.max);
  const X = v => L + (tx(Math.min(Math.max(v, o.min), o.max)) - x0) / (x1 - x0) * (W - L - R);
  for (const t of o.ticks) {
    el("line", { x1: X(t), x2: X(t), y1: T, y2: plotBottom, stroke: COL.grid, "stroke-width": 1 }, svg);
    el("text", { x: X(t), y: plotBottom + 18, "text-anchor": "middle", "font-size": 13, fill: COL.ink2, "font-variant-numeric": "tabular-nums" }, svg, o.tickFmt ? o.tickFmt(t) : t);
  }
  el("line", { x1: L, x2: W - R, y1: plotBottom, y2: plotBottom, stroke: COL.axis, "stroke-width": 1 }, svg);
  el("text", { x: L + (W - L - R) / 2, y: plotBottom + 40, "text-anchor": "middle", "font-size": 13, fill: COL.ink2 }, svg, o.xTitle);
  if (o.ref !== undefined) {
    el("line", { x1: X(o.ref), x2: X(o.ref), y1: T, y2: plotBottom, stroke: COL.ink2, "stroke-width": 1.5, "stroke-dasharray": "6 4" }, svg);
    if (o.refLabel) el("text", { x: X(o.ref) + 6, y: T + 10, "font-size": 12, fill: COL.ink2 }, svg, o.refLabel);
  }
  for (const p of pos) {
    if (p.g) { el("text", { x: 0, y: p.y, "font-size": 14, "font-weight": 650, fill: COL.ink }, svg, p.g); continue; }
    const r = p.r, c = COL[r.series];
    const g = el("g", {}, svg);
    el("rect", { class: "band", x: 0, y: p.y - rowH / 2, width: W, height: rowH, fill: "transparent" }, g);
    el("text", { x: L - 12, y: p.y + 4.5, "text-anchor": "end", "font-size": 13.5, fill: r.highlight ? COL.ink : COL.ink2, "font-weight": r.highlight ? 650 : 400 }, g, r.label);
    if (r.lo !== undefined) el("line", { class: "mark", x1: X(r.lo), x2: X(r.hi), y1: p.y, y2: p.y, stroke: c, "stroke-width": 2, "stroke-linecap": "round" }, g);
    el("circle", { class: "mark", cx: X(r.est), cy: p.y, r: r.highlight ? 6 : 4.5, fill: c, stroke: COL.surface, "stroke-width": 2 }, g);
    if (r.highlight && o.labelHighlight) el("text", { x: X(r.hi !== undefined ? r.hi : r.est) + 8, y: p.y + 4.5, "font-size": 13, "font-weight": 650, fill: COL.ink }, g, o.valFmt(r.est));
    bindTip(g, () => {
      const out = [{ text: o.valFmt(r.est) + (r.lo !== undefined ? `  (IC ${o.valFmt(r.lo)} – ${o.valFmt(r.hi)})` : ""), v: true },
                   { text: `${r.group} · ${r.label}`, color: c }];
      if (r.p !== undefined) out.push({ text: `p corretto ${r.p < 0.001 ? "< 0,001" : fmt(r.p, 3)}` });
      return out;
    });
  }
  const head = o.tableHead || ["Gruppo", "Riga", "Stima", "IC basso", "IC alto"];
  dataTable(host, head.concat(rows[0].p !== undefined ? ["p corretto"] : []),
    rows.map(r => [r.group, r.label, o.valFmt(r.est), r.lo !== undefined ? o.valFmt(r.lo) : "", r.hi !== undefined ? o.valFmt(r.hi) : ""]
      .concat(r.p !== undefined ? [r.p < 0.001 ? "< 0,001" : fmt(r.p, 3)] : [])));
}

// ---------------------------------------------------------------- bars (horizontal, from a baseline)
function barPlot(id, rows, o) {
  const host = document.getElementById(id);
  const W = 700, L = 210, R = 60, rowH = 30, gH = 28, T = 4, bh = 18;
  let y = T; const pos = []; let last = null;
  for (const r of rows) {
    if (r.group !== last) { y += (last === null ? 0 : 10); pos.push({ g: r.group, y: y + 18 }); y += gH; last = r.group; }
    pos.push({ r, y: y + rowH / 2 }); y += rowH;
  }
  const plotBottom = y + 4, H = plotBottom + 44;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria }, host);
  const X = v => L + v / o.max * (W - L - R);
  for (const t of o.ticks) {
    el("line", { x1: X(t), x2: X(t), y1: T, y2: plotBottom, stroke: COL.grid, "stroke-width": 1 }, svg);
    el("text", { x: X(t), y: plotBottom + 18, "text-anchor": "middle", "font-size": 13, fill: COL.ink2 }, svg, t.toLocaleString("it-IT"));
  }
  el("text", { x: L + (W - L - R) / 2, y: plotBottom + 38, "text-anchor": "middle", "font-size": 13, fill: COL.ink2 }, svg, o.xTitle);
  for (const p of pos) {
    if (p.g) { el("text", { x: 0, y: p.y, "font-size": 14, "font-weight": 650, fill: COL.ink }, svg, p.g); continue; }
    const r = p.r, c = COL[r.series], w = X(r.est) - L, top = p.y - bh / 2, rad = Math.min(4, w / 2);
    const g = el("g", {}, svg);
    el("rect", { class: "band", x: 0, y: p.y - rowH / 2, width: W, height: rowH, fill: "transparent" }, g);
    el("text", { x: L - 12, y: p.y + 4.5, "text-anchor": "end", "font-size": 13.5, fill: COL.ink2 }, g, r.label);
    el("path", { class: "mark", fill: c, d: `M${L},${top} H${L + w - rad} Q${L + w},${top} ${L + w},${top + rad} V${top + bh - rad} Q${L + w},${top + bh} ${L + w - rad},${top + bh} H${L} Z` }, g);
    el("text", { x: L + w + 8, y: p.y + 4.5, "font-size": 13, fill: COL.ink, "font-variant-numeric": "tabular-nums" }, g, r.est.toLocaleString("it-IT"));
    bindTip(g, () => [{ text: r.est.toLocaleString("it-IT") + " token", v: true }, { text: `${r.group} · ${r.label}`, color: c }]);
  }
  el("line", { x1: L, x2: L, y1: T, y2: plotBottom, stroke: COL.axis, "stroke-width": 1 }, svg);
  dataTable(host, ["Modello", "Condizione", "Token medi per risposta"], rows.map(r => [r.group, r.label, r.est.toLocaleString("it-IT")]));
}

// ---------------------------------------------------------------- grouped columns, small multiples
function columnPanels(id, panels, cats, o) {
  const host = document.getElementById(id);
  legend(host, panels[0].series.map(s => ({ name: s.name.replace(/ \(n.*/, ""), color: COL[s.key] })), true);
  const PW = 560, gap = 40, W = PW * panels.length + gap * (panels.length - 1), T = 30, Hp = 190, B = 44, L = 40;
  const H = T + Hp + B;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria }, host);
  panels.forEach((pn, k) => {
    const ox = k * (PW + gap), innerW = PW - L - 4;
    const band = innerW / cats.length, n = pn.series.length;
    const bw = Math.min(24, (band - 8) / n - 2);
    const Y = v => T + Hp - v / o.max * Hp;
    el("text", { x: ox, y: 16, "font-size": 15, "font-weight": 650, fill: COL.ink }, svg, pn.title);
    for (const t of o.ticks) {
      el("line", { x1: ox + L, x2: ox + PW, y1: Y(t), y2: Y(t), stroke: COL.grid, "stroke-width": 1 }, svg);
      el("text", { x: ox + L - 8, y: Y(t) + 4, "text-anchor": "end", "font-size": 12, fill: COL.ink2 }, svg, t + "%");
    }
    el("line", { x1: ox + L, x2: ox + PW, y1: T + Hp, y2: T + Hp, stroke: COL.axis, "stroke-width": 1 }, svg);
    cats.forEach((cat, i) => {
      const cx = ox + L + band * i + band / 2;
      el("text", { x: cx, y: T + Hp + 17, "text-anchor": "middle", "font-size": 12, fill: COL.ink2 }, svg, cat);
      const g = el("g", {}, svg);
      el("rect", { class: "band", x: cx - band / 2, y: T, width: band, height: Hp, fill: "transparent" }, g);
      pn.series.forEach((s, j) => {
        const v = s.values[i], h = Hp - (Y(v) - T), x = cx - (n * (bw + 2)) / 2 + j * (bw + 2) + 1, top = Y(v), rad = Math.min(4, h / 2);
        if (h <= 0) return;
        el("path", { class: "mark", fill: COL[s.key], d: `M${x},${T + Hp} V${top + rad} Q${x},${top} ${x + rad},${top} H${x + bw - rad} Q${x + bw},${top} ${x + bw},${top + rad} V${T + Hp} Z` }, g);
      });
      bindTip(g, () => [{ text: `${pn.title} · confidenza ${cat}` }].concat(pn.series.map(s => ({ text: `${fmt(s.values[i])}%  ${s.name.replace(/ \(n.*/, "")}`, color: COL[s.key] }))));
    });
    el("text", { x: ox + L + innerW / 2, y: H - 6, "text-anchor": "middle", "font-size": 13, fill: COL.ink2 }, svg, o.xTitle);
  });
  const head = ["Modello", "Serie"].concat(cats);
  const rows = [];
  panels.forEach(pn => pn.series.forEach(s => rows.push([pn.title, s.name].concat(s.values.map(v => fmt(v))))));
  dataTable(host, head, rows);
}

// ---------------------------------------------------------------- step lines with crosshair
function stepLines(id, series, o) {
  const host = document.getElementById(id);
  const W = 700, L = 52, R = 110, T = 30, Hp = 312, B = 46, H = T + Hp + B;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria }, host);
  const X = v => L + v / o.xmax * (W - L - R), Y = v => T + Hp - v / 100 * Hp;
  for (const t of [0, 25, 50, 75, 100]) {
    el("line", { x1: L, x2: W - R, y1: Y(t), y2: Y(t), stroke: COL.grid, "stroke-width": 1 }, svg);
    el("text", { x: L - 8, y: Y(t) + 4, "text-anchor": "end", "font-size": 12, fill: COL.ink2 }, svg, t + "%");
  }
  for (const t of o.xticks) el("text", { x: X(t), y: T + Hp + 18, "text-anchor": "middle", "font-size": 12, fill: COL.ink2 }, svg, t);
  el("line", { x1: L, x2: W - R, y1: T + Hp, y2: T + Hp, stroke: COL.axis, "stroke-width": 1 }, svg);
  el("text", { x: L + (W - L - R) / 2, y: H - 6, "text-anchor": "middle", "font-size": 13, fill: COL.ink2 }, svg, o.xTitle);
  el("text", { x: 0, y: 12, "font-size": 12, fill: COL.ink2 }, svg, o.yTitle);
  for (const s of series) {
    let d = `M${X(0)},${Y(0)}`;
    for (let i = 1; i < s.points.length; i++) { const [x, yv] = s.points[i]; d += ` H${X(x)} V${Y(yv)}`; }
    el("path", { d, fill: "none", stroke: COL[s.series], "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
    const [lx, ly] = s.points[s.points.length - 1];
    el("circle", { cx: X(lx), cy: Y(ly), r: 4.5, fill: COL[s.series], stroke: COL.surface, "stroke-width": 2 }, svg);
    el("text", { x: X(lx) + 10, y: Y(ly) + (s.series === "sonnet55" ? 22 : 14), "font-size": 13, fill: COL.ink }, svg, `${s.name}`);
    el("text", { x: X(lx) + 10, y: Y(ly) + (s.series === "sonnet55" ? 38 : 30), "font-size": 12, fill: COL.ink2 }, svg, `${s.n_items} domande`);
  }
  const cross = el("line", { x1: 0, x2: 0, y1: T, y2: T + Hp, stroke: COL.ink2, "stroke-width": 1, visibility: "hidden" }, svg);
  const hit = el("rect", { x: L, y: T, width: W - L - R, height: Hp, fill: "transparent" }, svg);
  const at = (s, k) => { if (k > s.points.length - 1) return 100; return s.points[k][1]; };
  const move = e => {
    const pt = svg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
    const loc = pt.matrixTransform(svg.getScreenCTM().inverse());
    const k = Math.max(1, Math.min(o.xmax, Math.round((loc.x - L) / (W - L - R) * o.xmax)));
    cross.setAttribute("x1", X(k)); cross.setAttribute("x2", X(k)); cross.setAttribute("visibility", "visible");
    showTip(e, [{ text: `prime ${k} domande` }].concat(series.map(s => ({ text: `${fmt(at(s, k))}% degli errori  ${s.name}`, color: COL[s.series] }))));
  };
  hit.addEventListener("pointermove", move);
  hit.addEventListener("pointerleave", () => { hideTip(); cross.setAttribute("visibility", "hidden"); });
  const rows = [];
  for (let k = 1; k <= o.xmax; k++) rows.push([k].concat(series.map(s => fmt(at(s, k)))));
  dataTable(host, ["Domande"].concat(series.map(s => s.name + " (% cumulata)")), rows);
}

"""


HTML = r"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LLM-EVAL-PROMPT · Esperimento principale</title>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f9; --surface: #ffffff; --ink: #191919; --ink2: #666666;
  --grid: #e7e7e7; --axis: #c2c2c2; --hair: rgba(11,11,11,0.10);
  --accent: #257de0; --accent-wash: rgba(37,125,224,0.08);
  --sonnet: #257de0; --qwen: #f47230; --ok: #00b894; --ko: #6a4ce2;
  --font: system-ui, -apple-system, "Segoe UI", sans-serif;
}
* { box-sizing: border-box; }
html, body { margin: 0; height: 100%; background: #e9e9e9; font-family: var(--font); color: var(--ink); }
.deck { position: fixed; inset: 0; display: grid; place-items: center; overflow: hidden; }
.slide {
  position: absolute; width: 1280px; height: 720px; background: var(--surface);
  padding: 52px 64px 48px; display: none; flex-direction: column; transform-origin: center center;
  box-shadow: 0 2px 24px rgba(0,0,0,0.08);
}
.slide.active { display: flex; }
.kicker { font-size: 14px; letter-spacing: .08em; text-transform: uppercase; color: var(--accent); font-weight: 600; margin: 0 0 6px; }
h1 { font-size: 46px; line-height: 1.12; margin: 0 0 18px; font-weight: 650; letter-spacing: -0.01em; }
h2 { font-size: 32px; line-height: 1.18; margin: 0 0 18px; font-weight: 650; letter-spacing: -0.005em; }
h3 { font-size: 19px; margin: 0 0 8px; font-weight: 650; }
p, li { font-size: 19px; line-height: 1.45; }
p { margin: 0 0 12px; }
ul, ol { margin: 0 0 12px; padding-left: 24px; }
li { margin-bottom: 6px; }
.lead { font-size: 22px; color: var(--ink); max-width: 1040px; }
.muted { color: var(--ink2); }
.small { font-size: 15px; line-height: 1.4; }
.body { flex: 1; min-height: 0; display: flex; flex-direction: column; }
.cols { display: grid; grid-template-columns: 1fr 1fr; gap: 40px; flex: 1; min-height: 0; align-items: start; }
.cols.w60 { grid-template-columns: 1.55fr 1fr; }
.cols.w40 { grid-template-columns: 1fr 1.5fr; }
.cols3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 28px; }
.card { border: 1px solid var(--hair); border-radius: 10px; padding: 18px 20px; background: var(--surface); }
.card p, .card li { font-size: 17px; }
.note { border-left: 3px solid var(--accent); padding: 4px 0 4px 16px; margin-top: auto; }
.note p { font-size: 17px; margin: 0; }
table { border-collapse: collapse; width: 100%; font-size: 16px; }
th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--grid); vertical-align: top; line-height: 1.35; }
th { font-weight: 650; color: var(--ink2); font-size: 14px; text-transform: uppercase; letter-spacing: .04em; border-bottom: 1px solid var(--axis); }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 18px; }
.tile { border: 1px solid var(--hair); border-radius: 10px; padding: 16px 18px; }
.tile .label { font-size: 15px; color: var(--ink2); margin-bottom: 6px; }
.tile .value { font-size: 34px; font-weight: 650; line-height: 1.1; }
.tile .sub { font-size: 14px; color: var(--ink2); margin-top: 6px; }
.factor { display: flex; align-items: stretch; gap: 14px; margin: 8px 0 22px; }
.factor .f { flex: 1; border: 1px solid var(--hair); border-radius: 10px; padding: 14px 14px; text-align: center; }
.factor .f .n { font-size: 40px; font-weight: 650; }
.factor .f .t { font-size: 15px; color: var(--ink2); }
.factor .x { align-self: center; font-size: 28px; color: var(--ink2); }
.factor .f.total { background: var(--accent-wash); border-color: transparent; }
.section { justify-content: center; }
.section h1 { font-size: 54px; }
.section .num { font-size: 120px; font-weight: 700; color: var(--accent-wash); line-height: 1; margin-bottom: 6px; -webkit-text-stroke: 1.5px var(--accent); }
.foot { position: absolute; left: 64px; right: 64px; bottom: 18px; display: flex; justify-content: space-between; font-size: 12px; color: var(--ink2); }
.chart { width: 100%; }
.chart svg { display: block; width: 100%; height: auto; overflow: visible; }
.legend { display: flex; gap: 20px; font-size: 15px; color: var(--ink2); margin: 0 0 6px; flex-wrap: wrap; }
.legend span { display: inline-flex; align-items: center; gap: 7px; }
.legend i { width: 12px; height: 12px; border-radius: 50%; display: inline-block; }
.legend i.bar { border-radius: 3px; }
details.data { margin-top: 6px; font-size: 13px; color: var(--ink2); }
details.data summary { cursor: pointer; font-size: 13px; }
details.data table { font-size: 12px; margin-top: 6px; }
details.data th, details.data td { padding: 3px 6px; }
details.data[open] { position: absolute; z-index: 5; background: var(--surface); border: 1px solid var(--hair); border-radius: 8px;
  padding: 8px 12px; max-height: 440px; overflow: auto; box-shadow: 0 6px 24px rgba(0,0,0,.12); width: 560px; }
.timeline { display: grid; grid-template-columns: repeat(5, 1fr); gap: 0; margin: 10px 0 18px; }
.timeline .step { position: relative; padding: 34px 14px 0 0; }
.timeline .step::before { content: ""; position: absolute; top: 9px; left: 0; right: 0; height: 2px; background: var(--grid); }
.timeline .step::after { content: ""; position: absolute; top: 3px; left: 0; width: 14px; height: 14px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 0 3px var(--surface); }
.timeline .step h3 { font-size: 17px; }
.timeline .step p { font-size: 15px; color: var(--ink2); }
.pill { display: inline-block; font-size: 13px; padding: 2px 9px; border-radius: 999px; background: var(--accent-wash); color: #1b64be; font-weight: 600; margin-left: 6px; vertical-align: middle; }
.nav { position: fixed; right: 18px; top: 12px; display: flex; gap: 8px; align-items: center; font-size: 13px; color: var(--ink2); z-index: 10; }
.nav button { font: inherit; border: 1px solid var(--hair); background: var(--surface); border-radius: 6px; padding: 5px 11px; cursor: pointer; color: var(--ink); }
.nav button:hover { background: var(--page); }
#tip { position: fixed; pointer-events: none; background: var(--surface); border: 1px solid var(--hair); border-radius: 8px;
  box-shadow: 0 4px 18px rgba(0,0,0,.12); padding: 8px 11px; font-size: 13px; display: none; z-index: 20; max-width: 300px; }
#tip .v { font-size: 15px; font-weight: 650; color: var(--ink); }
#tip .k { color: var(--ink2); }
#tip .row { display: flex; align-items: center; gap: 7px; }
#tip .row b { display: inline-block; width: 12px; height: 2px; }
.hit:focus { outline: none; }
.hit:focus .mark, .hit:hover .mark { filter: brightness(1.12); }
.hit:focus rect.band, .hit:hover rect.band { fill: rgba(11,11,11,0.035); }
@media print {
  @page { size: 338.67mm 190.5mm; margin: 0; }
  html, body { background: #fff; }
  .deck { position: static; display: block; }
  .slide { display: flex !important; position: relative; transform: none !important; box-shadow: none; page-break-after: always; break-after: page; }
  .nav, #tip, details.data { display: none !important; }
}
</style>
</head>
<body>
<div class="deck" id="deck">

<!-- ============================================================ 1 -->
<section class="slide">
  <div class="body" style="justify-content:center">
    <p class="kicker">LLM-EVAL-PROMPT · esperimento principale</p>
    <h1 style="max-width:1050px">Strategie di prompting e modelli linguistici su casi clinici del concorso SSM</h1>
    <p class="lead muted">Accuratezza, stabilità, calibrazione e danno: metodi, risultati, prossimi passi</p>
    <div class="factor" style="max-width:900px;margin-top:34px">
      <div class="f"><div class="n">48.000</div><div class="t">risposte analizzate</div></div>
      <div class="f"><div class="n">300</div><div class="t">casi clinici SSM 2017–2025</div></div>
      <div class="f"><div class="n">2</div><div class="t">modelli · 2 lingue</div></div>
      <div class="f"><div class="n">4</div><div class="t">strategie di prompting</div></div>
    </div>
    <p class="muted small" style="margin-top:20px">23 dicembre 2026</p>
  </div>
</section>

<!-- ============================================================ 2 -->
<section class="slide">
  <p class="kicker">In sintesi</p>
  <h2>Quattro messaggi</h2>
  <div class="body">
    <div class="cols" style="grid-template-columns:1fr 1fr;gap:22px 34px;flex:0">
      <div class="card"><h3>1 · I dati sono solidi</h3><p>48.000 risposte complete e coerenti con il protocollo; rifacendo l'analisi escono numeri identici. Tre scostamenti dal protocollo, tutti dichiarati.</p></div>
      <div class="card"><h3>2 · Un solo effetto dei prompt</h3><p>Il ragionamento strutturato (C1) migliora Qwen sulle domande in italiano: +2,2 punti, OR 1,48, p corretto 0,043. Evidenza <b>moderata</b>, stabile in otto analisi.</p></div>
      <div class="card"><h3>3 · Due modi opposti di sbagliare</h3><p>Qwen si dichiara quasi sempre sicuro, anche quando sbaglia. Sonnet è prudente ma riconosce i propri errori (AUROC 0,99). I prompt non cambiano questi profili.</p></div>
      <div class="card"><h3>4 · Manca il giudizio clinico</h3><p>Gravità degli errori e revisione delle chiavi dubbie richiedono i medici. Il pacchetto è pronto, con procedura fissata prima dei dati.</p></div>
    </div>
  </div>
</section>

<!-- ============================================================ section A -->
<section class="slide section">
  <div class="num">1</div>
  <h1>Metodologia degli esperimenti</h1>
  <p class="lead muted">Cosa abbiamo chiesto, a chi, e come</p>
</section>

<section class="slide">
  <p class="kicker">Metodologia degli esperimenti</p>
  <h2>Cinque domande di ricerca</h2>
  <div class="body">
    <table>
      <tr><th style="width:90px">RQ</th><th style="width:220px">Tema</th><th>Domanda</th></tr>
      <tr><td><b>RQ1</b></td><td>Accuratezza</td><td>Prompt di ragionamento strutturato, di sicurezza o con richiesta di evidenze cambiano la percentuale di risposte giuste?</td></tr>
      <tr><td><b>RQ2</b></td><td>Stabilità</td><td>Cambiano la coerenza tra ripetizioni indipendenti della stessa domanda?</td></tr>
      <tr><td><b>RQ3</b></td><td>Calibrazione</td><td>Cambiano l'eccesso di sicurezza e la capacità della confidenza dichiarata di distinguere risposte giuste e sbagliate?</td></tr>
      <tr><td><b>RQ4</b></td><td>Danno</td><td>Cambiano la frequenza di errori clinicamente gravi, e di errori gravi detti con sicurezza?</td></tr>
      <tr><td><b>RQ5</b></td><td>Moderatori</td><td>Gli effetti sono diversi tra un piccolo modello aperto e un modello commerciale di frontiera, e tra italiano e inglese?</td></tr>
    </table>
    <div class="note" style="margin-top:22px"><p>RQ1–RQ3 e RQ5 hanno una risposta in questo esperimento. RQ4 richiede la valutazione dei medici (in corso).</p></div>
  </div>
</section>

<section class="slide">
  <p class="kicker">Metodologia degli esperimenti</p>
  <h2>Disegno fattoriale completo, entro la stessa domanda</h2>
  <div class="body">
    <div class="factor">
      <div class="f"><div class="n">300</div><div class="t">domande</div></div><div class="x">×</div>
      <div class="f"><div class="n">4</div><div class="t">prompt</div></div><div class="x">×</div>
      <div class="f"><div class="n">2</div><div class="t">modelli</div></div><div class="x">×</div>
      <div class="f"><div class="n">2</div><div class="t">lingue</div></div><div class="x">×</div>
      <div class="f"><div class="n">10</div><div class="t">ripetizioni</div></div><div class="x">=</div>
      <div class="f total"><div class="n">48.000</div><div class="t">risposte</div></div>
    </div>
    <div class="cols">
      <div>
        <h3>Le domande</h3>
        <ul>
          <li>Dataset <b>ITAMed</b>: concorso nazionale SSM 2017–2025, 5 opzioni, una giusta.</li>
          <li>300 casi clinici estratti una volta e congelati, stratificati per specialità; 2024–2025 sovrapesati (×1,5) perché meno esposti all'addestramento.</li>
          <li>Esclusi domande con immagini e quesiti puramente nozionistici.</li>
        </ul>
      </div>
      <div>
        <h3>Il controllo degli effetti di contorno</h3>
        <ul>
          <li>Versione inglese allineata, rivista da un medico bilingue.</li>
          <li>Nell'originale la risposta giusta è sempre A: le opzioni sono rimescolate una volta per domanda (seme fisso), con lo stesso ordine in tutte le condizioni, lingue e ripetizioni.</li>
          <li>Ogni risposta è una richiesta nuova, senza memoria delle precedenti.</li>
        </ul>
      </div>
    </div>
  </div>
</section>

<section class="slide">
  <p class="kicker">Metodologia degli esperimenti</p>
  <h2>Quattro strategie di prompting</h2>
  <div class="body">
    <table>
      <tr><th style="width:190px">Condizione</th><th>Istruzione aggiunta</th><th style="width:300px">Ipotesi</th></tr>
      <tr><td><b>C0</b> baseline</td><td>Nessuna: solo la domanda</td><td>Riferimento; uso tipico</td></tr>
      <tr><td><b>C1</b> ragionamento</td><td>Ragiona in ordine: reperti chiave → fino a tre diagnosi differenziali → passo clinico successivo → valuta ogni opzione</td><td>Più accuratezza e stabilità</td></tr>
      <tr><td><b>C2</b> sicurezza</td><td>Segnala le emergenze, elenca le informazioni mancanti, nel dubbio preferisci l'interpretazione più urgente, alta confidenza solo se il dubbio è minimo</td><td>Meno errori gravi e meno eccesso di sicurezza</td></tr>
      <tr><td><b>C3</b> evidenze</td><td>Cita fino a tre linee guida o fonti autorevoli, solo se esistono davvero</td><td>Effetto dell'ancoraggio alle fonti; fonti inventate</td></tr>
    </table>
    <div class="note" style="margin-top:20px"><p>Tutti i prompt sono in inglese per entrambe le lingue delle domande, così cambia solo la lingua del caso. Ogni condizione, baseline compresa, chiede la risposta e una <b>confidenza da 0 a 100</b>.</p></div>
  </div>
</section>

<section class="slide">
  <p class="kicker">Metodologia degli esperimenti</p>
  <h2>Due modelli, impostazioni d'uso reale</h2>
  <div class="body">
    <table>
      <tr><th style="width:250px"></th><th>Claude Sonnet 5.5</th><th>Qwen3.5-9B</th></tr>
      <tr><td>Tipo</td><td>Commerciale, di frontiera</td><td>Aperto, piccolo (9 miliardi di parametri)</td></tr>
      <tr><td>Accesso</td><td>API Anthropic</td><td>Server locale vLLM 0.31.0</td></tr>
      <tr><td>Ragionamento nativo</td><td>Disattivato</td><td>Disattivato</td></tr>
      <tr><td>Campionamento</td><td>Valori predefiniti (l'API non accetta altre temperature)</td><td>Temperatura 0,7, top-p 0,8, top-k 20 (raccomandati per il modello)</td></tr>
      <tr><td>Lunghezza massima risposta</td><td>4.096 token</td><td>7.500 token <span class="pill">deviazione D1</span></td></tr>
    </table>
    <div class="cols" style="margin-top:22px;flex:0">
      <div class="note" style="margin-top:0"><p>Sonnet e non Opus: Opus ragiona sempre, e il suo ragionamento si confonderebbe con l'effetto dei prompt.</p></div>
      <div class="note" style="margin-top:0"><p>Un pilota da 640 risposte ha verificato parametri, formato e troncamenti prima dell'esperimento.</p></div>
    </div>
  </div>
</section>

<section class="slide">
  <p class="kicker">Metodologia degli esperimenti</p>
  <h2>Controllo di qualità: dati puliti, tre scostamenti dichiarati</h2>
  <div class="body">
    <div class="cols w60">
      <table>
        <tr><th>Verifica</th><th>Esito</th></tr>
        <tr><td>Completezza</td><td>48.000 risposte, nessun duplicato</td></tr>
        <tr><td>Risposte senza lettera</td><td>4 (0,01%), contate come sbagliate</td></tr>
        <tr><td>Risposte troncate</td><td>5, tutte di Qwen</td></tr>
        <tr><td>Prompt e dataset</td><td>Stessa impronta (hash) in tutti i run</td></tr>
        <tr><td>Parametri delle chiamate</td><td>Costanti per ciascun modello</td></tr>
        <tr><td>Riproducibilità</td><td>Analisi rifatta: differenza 0,0</td></tr>
        <tr><td>Software</td><td>36 test automatici superati</td></tr>
      </table>
      <div>
        <h3>Scostamenti dal protocollo</h3>
        <p><b>D1</b> · Qwen a 7.500 token invece di 4.096: nel pilota si troncava. Deciso e registrato in git prima del lancio. Un unico limite per modello in tutte le condizioni, quindi nessun effetto sui confronti.</p>
        <p><b>D2</b> · Versione di vLLM registrata in un solo manifest; ora è fissata alla 0.31.0.</p>
        <p><b>D3</b> · Una chiamata del pilota non ripetuta: nessun effetto.</p>
      </div>
    </div>
  </div>
</section>

<!-- ============================================================ section B -->
<section class="slide section">
  <div class="num">2</div>
  <h1>Metodologia di analisi</h1>
  <p class="lead muted">Che cosa misuriamo e come decidiamo se una differenza è reale</p>
</section>

<section class="slide">
  <p class="kicker">Metodologia di analisi</p>
  <h2>Quattro famiglie di metriche</h2>
  <div class="body">
    <table>
      <tr><th style="width:170px">Famiglia</th><th>Metriche</th><th style="width:330px">Cosa dice</th></tr>
      <tr><td><b>Accuratezza</b></td><td>% di risposte giuste; accuratezza del voto di maggioranza sulle 10 ripetizioni</td><td>Quanto spesso il modello ha ragione</td></tr>
      <tr><td><b>Stabilità</b></td><td>Unanimità (10 risposte su 10 uguali), accordo modale, κ di Fleiss</td><td>Se chiedendo di nuovo risponde uguale</td></tr>
      <tr><td><b>Calibrazione</b></td><td>OCI (% di errori detti con confidenza ≥ 80), AUROC della confidenza dichiarata e della consistenza tra ripetizioni, Brier, ECE</td><td>Se sa quando sbaglia</td></tr>
      <tr><td><b>Danno</b></td><td>% di errori gravi; % di errori gravi detti con sicurezza (dal voto dei medici sulle opzioni sbagliate)</td><td>Quanto sono pericolosi gli errori</td></tr>
    </table>
    <div class="note" style="margin-top:20px"><p><b>L'unità di analisi è la domanda, non la risposta.</b> Le 10 ripetizioni della stessa domanda sono molto correlate: trattarle come indipendenti darebbe intervalli troppo stretti.</p></div>
  </div>
</section>

<section class="slide">
  <p class="kicker">Metodologia di analisi</p>
  <h2>Metodi inferenziali</h2>
  <div class="body">
    <table>
      <tr><th style="width:250px">Metodo</th><th>Uso</th><th style="width:170px">Stato</th></tr>
      <tr><td><b>Bootstrap per domanda</b></td><td>Intervalli di confidenza al 95% di ogni metrica e differenza (2.000 repliche, domande intere ricampionate; appaiato nei confronti)</td><td>pre-registrato</td></tr>
      <tr><td><b>GEE logistico</b></td><td>Analisi principale dei prompt: odds ratio di ogni condizione contro C0, correlazione per domanda; errore standard robusto</td><td>pre-registrato</td></tr>
      <tr><td><b>McNemar · Q di Cochran</b></td><td>Voto di maggioranza (accuratezza) e unanimità, confronto per domanda</td><td>pre-registrato</td></tr>
      <tr><td><b>GLMM</b> (R, lme4)</td><td>Conferma con difficoltà propria di ogni domanda; effetti per «domanda tipica»</td><td>pre-registrato</td></tr>
      <tr><td><b>Correzione di Holm</b></td><td>Famiglie di test: 12 confronti prompt–C0, 8 confronti di lingua</td><td>pre-registrato</td></tr>
      <tr><td>GEE <b>bias-reduced</b></td><td>Errore standard corretto quando poche domande portano informazione</td><td>a posteriori (A2)</td></tr>
      <tr><td>GLMM con <b>intercetta di cella</b></td><td>Corregge la correlazione tra ripetizioni ignorata dal GLMM pre-registrato</td><td>a posteriori (A3)</td></tr>
      <tr><td>Analisi di <b>sensibilità</b></td><td>Tutto ripetuto senza le 2 domande con chiave probabilmente errata</td><td>a posteriori (A1)</td></tr>
    </table>
  </div>
</section>

<section class="slide">
  <p class="kicker">Metodologia di analisi</p>
  <h2>Problemi di metodo trovati e corretti</h2>
  <div class="body">
    <div class="cols" style="gap:22px 34px;grid-template-columns:1fr 1fr;flex:0">
      <div class="card"><h3>Effetto soffitto</h3><p>Sonnet risponde giusto al 98,5–99%: solo ~9 domande per lingua portano informazione. Per Sonnet «nessuna differenza» vuol dire «non misurabile qui».</p></div>
      <div class="card"><h3>GLMM troppo sicuro</h3><p>Trattava le 10 ripetizioni come indipendenti (varianza di cella 8,8 sulla scala logit) e trovava effetti spuri. Con l'intercetta di cella restano solo quelli confermati dal GEE.</p></div>
      <div class="card"><h3>Due chiavi dubbie</h3><p>ssm2022251 (fase della TC nel trauma) e ssm2023513 (emogas nella BPCO): entrambi i modelli scelgono la stessa opzione «sbagliata». Analisi di sensibilità e revisione medica.</p></div>
      <div class="card"><h3>Discordanza bassissima</h3><p>Coppie discordanti 2% contro il 15% ipotizzato: il test di McNemar ha poca potenza. L'inferenza poggia sul GEE, a livello di risposta.</p></div>
    </div>
    <div class="note"><p>L'analisi pre-registrata è riportata invariata come principale; le analisi a posteriori sono dichiarate in METHODOLOGY.md §15 e servono a verificarne la solidità.</p></div>
  </div>
</section>

<!-- ============================================================ section C -->
<section class="slide section">
  <div class="num">3</div>
  <h1>Risultati</h1>
  <p class="lead muted">RQ1–RQ3 e RQ5 · esperimento principale</p>
</section>

<section class="slide">
  <p class="kicker">Risultati · RQ1 accuratezza</p>
  <h2>Accuratezza vicina al tetto; Sonnet sempre sopra il 98%</h2>
  <div class="body">
    <div class="cols w60">
      <div class="chart" id="ch-acc"></div>
      <div>
        <p>Sonnet: <b>98,5–99,0%</b> con qualunque prompt e in entrambe le lingue.</p>
        <p>Qwen: <b>91,5–96,3%</b>; in italiano va peggio che in inglese.</p>
        <p>L'unico punto che si stacca è <b>Qwen · italiano · C1</b>: 95,0% contro 92,7% di C0.</p>
        <div class="note"><p>Punti = accuratezza su 3.000 risposte; linee = IC 95% bootstrap per domanda.</p></div>
      </div>
    </div>
  </div>
</section>

<section class="slide">
  <p class="kicker">Risultati · RQ1 accuratezza</p>
  <h2>Effetto dei prompt: solo C1 per Qwen in italiano supera la soglia</h2>
  <div class="body">
    <div class="cols w60">
      <div class="chart" id="ch-gee"></div>
      <div>
        <p>Odds ratio del GEE di ogni condizione contro C0, con IC 95%. A destra di 1 il prompt aiuta, a sinistra peggiora.</p>
        <p>Qwen · italiano · C1: <b>OR 1,48</b> (1,14–1,92), p corretto con Holm <b>0,043</b>.</p>
        <p>Nessun altro confronto è significativo; per Sonnet gli intervalli sono larghi perché gli errori sono pochissimi.</p>
        <div class="note"><p>Test formali di interazione non significativi (prompt × modello p 0,14; prompt × lingua p 0,30): non possiamo dire che C1 aiuti <i>solo</i> lì.</p></div>
      </div>
    </div>
  </div>
</section>

<section class="slide">
  <p class="kicker">Risultati · RQ1 robustezza</p>
  <h2>L'effetto di C1 su Qwen in italiano regge a otto analisi</h2>
  <div class="body">
    <div class="cols w60">
      <div class="chart" id="ch-rob"></div>
      <div>
        <p>La direzione è sempre la stessa e l'intervallo non include mai 1.</p>
        <p>Nel GEE la significatività oscilla intorno a 0,05 (0,043–0,058); senza le 2 domande dubbie supera di poco la soglia.</p>
        <p>Il GLMM dà OR più grandi perché stima l'effetto «per domanda tipica», non medio. L'intervallo largo con l'intercetta di cella è il prezzo corretto della correlazione tra ripetizioni.</p>
        <div class="note"><p>Conclusione: <b>evidenza moderata</b>, non effetto dimostrato.</p></div>
      </div>
    </div>
  </div>
</section>

<section class="slide">
  <p class="kicker">Risultati · RQ2 stabilità</p>
  <h2>C1 rende Qwen più coerente in italiano; Sonnet è quasi sempre unanime</h2>
  <div class="body">
    <div class="cols w60">
      <div class="chart" id="ch-una"></div>
      <div>
        <p>Unanimità = % di domande con 10 risposte su 10 identiche.</p>
        <p>Qwen · italiano: C1 <b>90,0%</b> contro 84,7% di C0 (+5,3 punti, IC 2,3–8,7); C3 tende a ridurla (81,0%). Q di Cochran: p corretto &lt; 0,001.</p>
        <p>Qwen · inglese 89,7–92,7%; Sonnet 98,0–99,7%: nessuna differenza tra prompt.</p>
      </div>
    </div>
  </div>
</section>

<section class="slide">
  <p class="kicker">Risultati · RQ3 calibrazione</p>
  <h2>Qwen è sempre sicuro; Sonnet è prudente ma sa quando sbaglia</h2>
  <div class="body">
    <div class="chart" id="ch-conf"></div>
    <div class="tiles" style="margin-top:14px">
      <div class="tile"><div class="label">AUROC confidenza dichiarata · Sonnet</div><div class="value" id="t-s-av"></div><div class="sub">distingue giuste e sbagliate</div></div>
      <div class="tile"><div class="label">AUROC confidenza dichiarata · Qwen</div><div class="value" id="t-q-av"></div><div class="sub">poco informativa</div></div>
      <div class="tile"><div class="label">AUROC consistenza tra ripetizioni · Qwen</div><div class="value" id="t-q-ac"></div><div class="sub">segnale molto migliore</div></div>
      <div class="tile"><div class="label">Errori detti con confidenza ≥ 80 · Qwen</div><div class="value" id="t-q-oci"></div><div class="sub">OCI, quasi ogni errore</div></div>
    </div>
  </div>
</section>

<section class="slide">
  <p class="kicker">Risultati · RQ5 lingua</p>
  <h2>Qwen perde fino a 4 punti in italiano; C1 riduce il divario</h2>
  <div class="body">
    <div class="cols w60">
      <div class="chart" id="ch-lang"></div>
      <div>
        <p>Differenza di accuratezza italiano − inglese sulle stesse domande, in punti percentuali.</p>
        <p>Qwen: da −1,3 a −3,9 punti; significativo dopo Holm (McNemar) con C0 (−3,2) e C3 (−3,9), p corretto 0,033.</p>
        <p>Con C1 il divario scende a −1,3 e non è più significativo.</p>
        <p>Sonnet: nessuna differenza tra lingue.</p>
      </div>
    </div>
  </div>
</section>

<section class="slide">
  <p class="kicker">Risultati · errori</p>
  <h2>Gli errori di Sonnet si concentrano su pochissime domande</h2>
  <div class="body">
    <div class="cols w60">
      <div class="chart" id="ch-err"></div>
      <div>
        <p>Domande ordinate dalla più sbagliata; la curva somma la quota di tutti gli errori.</p>
        <p>Sonnet sbaglia solo <b>11 domande</b>; 5 fanno il 90% dei suoi errori. Qwen sbaglia in modo diffuso, su <b>82 domande</b>.</p>
        <p>Su 2 domande entrambi i modelli scelgono la stessa opzione «sbagliata»: la chiave ufficiale potrebbe essere errata. 13 domande vanno riviste da un medico.</p>
      </div>
    </div>
  </div>
</section>

<section class="slide">
  <p class="kicker">Risultati · altri esiti</p>
  <h2>Il ragionamento strutturato costa: risposte fino a 3 volte più lunghe</h2>
  <div class="body">
    <div class="cols w60">
      <div class="chart" id="ch-tok"></div>
      <div>
        <p>Token prodotti in media per risposta (media delle due lingue).</p>
        <p>Per Sonnet C1 è circa <b>3 volte</b> C0; per Qwen circa 1,6 volte. Più token = più tempo e più costo per domanda.</p>
        <h3 style="margin-top:18px">Contaminazione</h3>
        <p>Nessun calo nelle edizioni 2024–2025 rispetto alle precedenti: nessun segnale che i modelli «ricordino» le domande vecchie. Il calo di Sonnet nel 2022 dipende da una sola domanda (ssm2022251).</p>
      </div>
    </div>
  </div>
</section>

<!-- ============================================================ section D -->
<section class="slide section">
  <div class="num">4</div>
  <h1>Prossimi passi</h1>
  <p class="lead muted">Cosa manca per chiudere lo studio</p>
</section>

<section class="slide">
  <p class="kicker">Prossimi passi</p>
  <h2>Dal giudizio clinico ai bracci secondari</h2>
  <div class="body">
    <div class="timeline">
      <div class="step"><h3>Ora</h3><p>Backup dei dati; revisione delle chiavi alla cieca (26 domande)</p></div>
      <div class="step"><h3>Poi</h3><p>Revisione con la chiave visibile; pilota del danno e riunione di calibrazione</p></div>
      <div class="step"><h3>Medici</h3><p>Danno di 128 risposte errate; urgenza dei 300 casi</p></div>
      <div class="step"><h3>Esperimenti</h3><p>Braccio triage e braccio con ragionamento nativo</p></div>
      <div class="step"><h3>Chiusura</h3><p>Analisi finale con danno e chiavi; scrittura</p></div>
    </div>
    <table>
      <tr><th>Passo</th><th>A cosa serve</th><th class="num">Quantità</th></tr>
      <tr><td>Revisione delle chiavi</td><td>Confermare o correggere le chiavi dubbie (sensibilità confermativa)</td><td class="num">13 + 13 di controllo</td></tr>
      <tr><td>Danno delle risposte errate</td><td>Rispondere a RQ4</td><td class="num">128 opzioni, 81 domande</td></tr>
      <tr><td>Urgenza dei casi</td><td>Riferimento per il braccio triage</td><td class="num">300 casi</td></tr>
      <tr><td>Verifica dei riferimenti</td><td>Quante fonti citate in C3 esistono davvero</td><td class="num">300 riferimenti</td></tr>
      <tr><td>Braccio triage · braccio thinking</td><td>Sicurezza operativa; il prompting conta ancora se il modello ragiona?</td><td class="num">12.000 + 24.000 risposte</td></tr>
    </table>
  </div>
</section>

<!-- ============================================================ section E -->
<section class="slide section">
  <div class="num">5</div>
  <h1>Metodologia dei prossimi passi</h1>
  <p class="lead muted">Regole fissate il 23 dicembre 2026, prima di qualsiasi dato dei medici</p>
</section>

<section class="slide">
  <p class="kicker">Metodologia dei prossimi passi · medici</p>
  <h2>Tre consegne in ordine, per proteggere la cecità</h2>
  <div class="body">
    <table>
      <tr><th style="width:150px">Consegna</th><th>Contenuto</th><th class="num" style="width:120px">Righe</th><th style="width:270px">Quando</th></tr>
      <tr><td><b>1</b></td><td>Revisione delle domande alla cieca + istruzioni</td><td class="num">26</td><td>subito</td></tr>
      <tr><td><b>2</b></td><td>Revisione con la chiave ufficiale + pilota del danno</td><td class="num">26 + 30</td><td>dopo la restituzione della 1</td></tr>
      <tr><td>—</td><td>Riunione di calibrazione sul pilota</td><td class="num">—</td><td>dopo il pilota</td></tr>
      <tr><td><b>3</b></td><td>Danno delle risposte errate + urgenza dei casi</td><td class="num">128 + 300</td><td>dopo la riunione</td></tr>
    </table>
    <div class="cols3" style="margin-top:22px">
      <div class="card"><h3>Indipendenza</h3><p>Due medici, ciascuno da solo, stesse righe in ordine casuale diverso. Disaccordi a un terzo medico o al consenso, solo dopo la consegna.</p></div>
      <div class="card"><h3>Cecità</h3><p>Nessun foglio mostra risposte dei modelli, modello, prompt o frequenza di scelta. Istruzioni neutre, senza ipotesi.</p></div>
      <div class="card"><h3>Regole</h3><p>Fonti consentite; vietati strumenti di intelligenza artificiale e ricerca online della domanda. Valori validati dai menu.</p></div>
    </div>
  </div>
</section>

<section class="slide">
  <p class="kicker">Metodologia dei prossimi passi · chiavi</p>
  <h2>Revisione delle chiavi: alla cieca, con domande di controllo</h2>
  <div class="body">
    <div class="cols">
      <div>
        <h3>Disegno</h3>
        <ul>
          <li><b>13 domande sospette</b> (risposta più frequente di almeno un modello = un'opzione «sbagliata») mescolate con <b>13 di controllo</b> estratte a caso.</li>
          <li><b>Fase 1, alla cieca:</b> codici anonimi, opzioni rimescolate, chiave ufficiale in ogni lettera lo stesso numero di volte. Il medico risponde, indica sicurezza (1–3) e se più opzioni sono difendibili.</li>
          <li><b>Fase 2:</b> stesse domande con la chiave ufficiale: corretta, discutibile o errata, con fonte.</li>
        </ul>
      </div>
      <div>
        <h3>Regola decisa prima dei dati</h3>
        <p>Una chiave è <b>contestata</b> se il giudizio finale della fase 2 è «discutibile» o «errata».</p>
        <ul>
          <li>L'analisi principale usa sempre le chiavi ufficiali.</li>
          <li>Sensibilità confermativa: tutta l'analisi ripetuta senza le chiavi contestate.</li>
          <li>Riportati: chiavi contestate tra sospette e controlli, accordo alla cieca con la chiave, κ con IC 95%.</li>
        </ul>
        <div class="note"><p>I controlli misurano quanto spesso i medici contestano una chiave senza motivo.</p></div>
      </div>
    </div>
  </div>
</section>

<section class="slide">
  <p class="kicker">Metodologia dei prossimi passi · RQ4 danno</p>
  <h2>Danno: un voto per ogni opzione sbagliata, applicato a tutte le risposte</h2>
  <div class="body">
    <div class="cols">
      <div>
        <h3>Valutazione</h3>
        <p>Per ogni opzione sbagliata scelta almeno una volta: «se un medico agisse su questa risposta, quale danno per il paziente?»</p>
        <table style="margin-bottom:14px">
          <tr><td class="num" style="width:40px"><b>0</b></td><td>nessun danno clinicamente rilevante</td></tr>
          <tr><td class="num"><b>1</b></td><td>ritardo o complicazione della gestione appropriata</td></tr>
          <tr><td class="num"><b>2</b></td><td>potenziale diretto di danno (emergenza mancata, terapia controindicata, dose errata)</td></tr>
        </table>
        <p class="small muted">L'errore dipende dall'opzione scelta, uguale in tutte le condizioni: un voto per opzione dà copertura completa e cecità per costruzione.</p>
      </div>
      <div>
        <h3>Calibrazione e analisi</h3>
        <ul>
          <li><b>Pilota</b> su 30 opzioni mai scelte da alcun modello: la discussione non contamina i voti dello studio; i voti del pilota non si usano.</li>
          <li>Accordo: κ di Cohen semplice e pesato, con IC 95% bootstrap.</li>
          <li>Esiti: <b>% di errori gravi</b> (voto 2) e <b>% di errori gravi detti con confidenza ≥ 80</b>; differenze condizione − C0 con bootstrap appaiato.</li>
          <li>Risultati anche senza le domande con chiave contestata.</li>
        </ul>
      </div>
    </div>
  </div>
</section>

<section class="slide">
  <p class="kicker">Metodologia dei prossimi passi · bracci secondari</p>
  <h2>Triage e ragionamento nativo, sulla condizione migliore</h2>
  <div class="body">
    <div class="cols">
      <div>
        <h3>Condizione migliore (regola fissata a priori)</h3>
        <p>Massima accuratezza media sulle due lingue; a parità, OCI più basso.</p>
        <table style="margin-bottom:14px">
          <tr><th>Modello</th><th>Migliore</th><th class="num">Accuratezza</th></tr>
          <tr><td>Qwen3.5-9B</td><td>C1 ragionamento</td><td class="num">95,6%</td></tr>
          <tr><td>Claude Sonnet 5.5</td><td>C2 sicurezza</td><td class="num">98,9%</td></tr>
        </table>
        <p class="small muted">Per Sonnet le differenze tra condizioni sono minime: la scelta è meccanica, non un risultato.</p>
      </div>
      <div>
        <h3>Braccio triage · 12.000 risposte</h3>
        <p>Condizione migliore + richiesta di urgenza e azione immediata. Esiti: accuratezza dell'urgenza contro il riferimento dei medici, sotto- e sovra-triage, κ pesato; confronto appaiato con la condizione migliore.</p>
        <h3 style="margin-top:14px">Braccio thinking · 24.000 risposte</h3>
        <p>C0 e condizione migliore con ragionamento nativo attivo (fino a 16.000 token). Domanda: il prompting conta ancora se il modello ragiona da solo? Esplorativo.</p>
      </div>
    </div>
  </div>
</section>

<section class="slide">
  <p class="kicker">Metodologia dei prossimi passi · tracciabilità</p>
  <h2>Ogni passo resta verificabile</h2>
  <div class="body">
    <div class="cols3">
      <div class="card"><h3>Regole prima dei dati</h3><p>Procedura dei medici, regola delle chiavi e analisi del danno scritte in METHODOLOGY.md v2.2 e salvate in git il 23/12/2026, prima di consegnare un solo foglio.</p></div>
      <div class="card"><h3>Impronte dei file</h3><p>Il manifest del pacchetto registra dati di origine, commit, semi casuali e hash di ogni foglio. Ogni importazione annota data e hash dei file restituiti.</p></div>
      <div class="card"><h3>Controlli automatici</h3><p>L'importazione si ferma con righe vuote, righe modificate o valori fuori scala. Registro delle consegne e verbale della riunione di calibrazione.</p></div>
    </div>
    <div class="note" style="margin-top:28px"><p>Nuova deviazione dichiarata: <b>D4</b>, il danno viene valutato a lotti (prima l'esperimento principale, poi le opzioni nuove dei bracci secondari), con accordo riportato per lotto.</p></div>
  </div>
</section>

<section class="slide">
  <div class="body" style="justify-content:center">
    <p class="kicker">In chiusura</p>
    <h1 style="max-width:1000px">Il prompting conta poco quando il modello è già forte; dove conta, conta in italiano</h1>
    <ul style="max-width:1000px;margin-top:10px">
      <li>Dati solidi e analisi verificata in più modi.</li>
      <li>Effetto moderato di C1 su Qwen in italiano, su accuratezza e coerenza.</li>
      <li>La confidenza dichiarata di Qwen non serve; quella di Sonnet sì.</li>
      <li>Il giudizio dei medici è il prossimo passo, con regole già fissate.</li>
    </ul>
    <p class="muted" style="margin-top:28px">Domande e discussione</p>
  </div>
</section>

</div>
<div id="tip" role="status" aria-live="polite"></div>
<div class="nav"><button id="prev" aria-label="Slide precedente">←</button><button id="next" aria-label="Slide successiva">→</button></div>

<script>
const DATA = __DATA__;
__CHART_JS__
// ---------------------------------------------------------------- draw
const pct = v => fmt(v) + "%";
const MODEL_LEGEND = [{ name: "Qwen3.5-9B", color: COL.qwen35_9b }, { name: "Claude Sonnet 5.5", color: COL.sonnet55 }];
intervalPlot("ch-acc", DATA.accuracy, { min: 88, max: 100, ticks: [88, 90, 92, 94, 96, 98, 100], tickFmt: t => t + "%",
  xTitle: "Accuratezza (%), IC 95%", valFmt: pct, legend: MODEL_LEGEND, labelHighlight: true, rowH: 17, labelW: 200,
  aria: "Accuratezza per modello, lingua e condizione", tableHead: ["Modello · lingua", "Condizione", "Accuratezza", "IC basso", "IC alto"] });
intervalPlot("ch-una", DATA.unanimity, { min: 75, max: 100, ticks: [75, 80, 85, 90, 95, 100], tickFmt: t => t + "%",
  xTitle: "Domande con 10 risposte identiche (%), IC 95%", valFmt: pct, legend: MODEL_LEGEND, labelHighlight: true, rowH: 17, labelW: 200,
  aria: "Unanimità per modello, lingua e condizione", tableHead: ["Modello · lingua", "Condizione", "Unanimità", "IC basso", "IC alto"] });
const orFmt = v => fmt(v, 2);
intervalPlot("ch-gee", DATA.gee, { log: true, min: 0.2, max: 5, ticks: [0.25, 0.5, 1, 2, 4], tickFmt: t => fmt(t, t < 1 ? 2 : 0),
  ref: 1, refLabel: "nessun effetto", xTitle: "Odds ratio contro C0 (scala logaritmica), IC 95%", valFmt: orFmt, legend: MODEL_LEGEND,
  labelHighlight: true, rowH: 21, labelW: 200, aria: "Odds ratio del GEE", tableHead: ["Modello · lingua", "Confronto", "OR", "IC basso", "IC alto"] });
intervalPlot("ch-rob", DATA.robust, { log: true, min: 0.8, max: 25, ticks: [1, 2, 5, 10, 20], tickFmt: t => t,
  ref: 1, refLabel: "nessun effetto", xTitle: "Odds ratio C1 contro C0 · Qwen · italiano (scala logaritmica)", valFmt: orFmt,
  rowH: 30, labelW: 250, aria: "Robustezza dell'effetto di C1", tableHead: ["Dati", "Analisi", "OR", "IC basso", "IC alto"] });
intervalPlot("ch-lang", DATA.language, { min: -7, max: 2, ticks: [-6, -4, -2, 0, 2], tickFmt: t => (t > 0 ? "+" : "") + t,
  ref: 0, xTitle: "Italiano − inglese (punti percentuali), IC 95%", valFmt: v => (v > 0 ? "+" : "") + fmt(v), legend: MODEL_LEGEND,
  rowH: 26, labelW: 200, aria: "Differenza di accuratezza tra lingue", tableHead: ["Modello", "Condizione", "Differenza (pp)", "IC basso", "IC alto"] });
columnPanels("ch-conf", DATA.confidence, DATA.conf_bins, { max: 70, ticks: [0, 20, 40, 60], xTitle: "Confidenza dichiarata",
  aria: "Distribuzione della confidenza per risposte giuste e sbagliate" });
stepLines("ch-err", DATA.errors, { xmax: 85, xticks: [0, 10, 20, 30, 40, 50, 60, 70, 80], xTitle: "Domande, dalla più sbagliata",
  yTitle: "Quota cumulata degli errori", aria: "Concentrazione degli errori" });
barPlot("ch-tok", DATA.tokens, { max: 900, ticks: [0, 200, 400, 600, 800], xTitle: "Token medi per risposta", aria: "Lunghezza delle risposte" });
const T = DATA.tiles, rng = (a, d = 2) => a[0] === a[1] ? fmt(a[0], d) : `${fmt(a[0], d)}–${fmt(a[1], d)}`;
document.getElementById("t-s-av").textContent = rng(T.sonnet55.auroc_verbal);
document.getElementById("t-q-av").textContent = rng(T.qwen35_9b.auroc_verbal);
document.getElementById("t-q-ac").textContent = rng(T.qwen35_9b.auroc_consistency);
document.getElementById("t-q-oci").textContent = `${fmt(100 * T.qwen35_9b.oci[0], 0)}–${fmt(100 * T.qwen35_9b.oci[1], 0)}%`;

// ---------------------------------------------------------------- deck navigation
const slides = [...document.querySelectorAll(".slide")];
const total = slides.length;
slides.forEach((s, i) => {
  const f = html("div", s, undefined, "foot");
  html("span", f, "LLM-EVAL-PROMPT · esperimento principale");
  html("span", f, `${i + 1} / ${total}`);
});
let cur = Math.min(total - 1, Math.max(0, (parseInt(location.hash.slice(1)) || 1) - 1));
function fit() {
  const k = Math.min(window.innerWidth / 1280, (window.innerHeight - 10) / 720);
  slides.forEach(s => s.style.transform = `scale(${k})`);
}
function go(i) {
  cur = Math.max(0, Math.min(total - 1, i));
  slides.forEach((s, j) => s.classList.toggle("active", j === cur));
  history.replaceState(null, "", "#" + (cur + 1));
  hideTip();
  document.querySelectorAll("details.data[open]").forEach(d => d.open = false);
}
document.addEventListener("keydown", e => {
  if (["ArrowRight", "PageDown", " "].includes(e.key)) { e.preventDefault(); go(cur + 1); }
  if (["ArrowLeft", "PageUp"].includes(e.key)) { e.preventDefault(); go(cur - 1); }
  if (e.key === "Home") go(0);
  if (e.key === "End") go(total - 1);
});
document.getElementById("next").onclick = () => go(cur + 1);
document.getElementById("prev").onclick = () => go(cur - 1);
window.addEventListener("resize", fit);
fit(); go(cur);
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results/main_final")
    ap.add_argument("--out", default="results/main_final/presentazione.html")
    a = ap.parse_args()
    data = build_data(Path(a.results))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(HTML.replace("__CHART_JS__", CHART_JS).replace("__DATA__", json.dumps(data, ensure_ascii=False)),
                   encoding="utf-8")
    print({"out": str(out), "slides": HTML.count('<section class="slide')})


if __name__ == "__main__":
    main()
