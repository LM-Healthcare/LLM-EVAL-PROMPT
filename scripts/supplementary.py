"""Supplementary figures and tables for the main experiment.

Reads the raw responses and the outputs of `prompteval analyze` (primary and
sensitivity runs) and writes publication figures plus the tables used to
discuss the ceiling effect, calibration and items whose official key may be
questionable.

    python scripts/supplementary.py \
        --config configs/main.yaml \
        --primary results/main_final/1_primary_analysis \
        --sensitivity results/main_final/2_sensitivity_excl_key_disagreement \
        --out results/main_final/3_supplementary

Nothing here changes the pre-specified analysis; every output is descriptive or
a labelled sensitivity analysis.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prompteval import LETTERS  # noqa: E402
from prompteval.analysis import load_all  # noqa: E402
from prompteval.config import load_config  # noqa: E402
from prompteval.dataset import load_itamed  # noqa: E402

# reference palette, light mode (categorical slots in fixed order)
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LANG_COLOR = {"it": SLOT[0], "en": SLOT[1]}
LANG_NAME = {"it": "Italian items", "en": "English items"}
MODEL_NAME = {"sonnet55": "Claude Sonnet 5.5", "qwen35_9b": "Qwen3.5-9B"}
CONDS = ["C0", "C1", "C2", "C3"]
COND_NAME = {"C0": "C0 baseline", "C1": "C1 structured", "C2": "C2 safety", "C3": "C3 evidence"}
ASSUMED_DISCORDANCE = 0.15  # METHODOLOGY.md §10.9

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.titlesize": 10, "axes.titleweight": "bold",
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def _style(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _models(df):
    order = [m for m in ("sonnet55", "qwen35_9b") if m in set(df["model_id"])]
    return order + sorted(set(df["model_id"]) - set(order))


# ---------------------------------------------------------------- figures
def fig_metric_by_condition(metrics: pd.DataFrame, metric: str, ylabel: str, out: Path, fname: str,
                            title: str) -> None:
    models = _models(metrics)
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.3), squeeze=False)
    for ax, m in zip(axes[0], models):
        for k, lang in enumerate(("it", "en")):
            g = metrics[(metrics.model_id == m) & (metrics.language == lang)].set_index("condition").loc[CONDS]
            x = np.arange(len(CONDS)) + (k - 0.5) * 0.22
            y = g[metric] * 100
            ax.errorbar(x, y, yerr=[y - g[f"{metric}_lo"] * 100, g[f"{metric}_hi"] * 100 - y],
                        fmt="o", ms=6, color=LANG_COLOR[lang], ecolor=LANG_COLOR[lang], elinewidth=1.5,
                        capsize=0, markeredgecolor="white", markeredgewidth=1.5, label=LANG_NAME[lang])
        ax.set_xticks(range(len(CONDS)), [COND_NAME[c] for c in CONDS], rotation=20, ha="right")
        ax.set_title(MODEL_NAME.get(m, m), loc="left")
        ax.set_ylabel(ylabel)
        _style(ax)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, fontsize=8, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.text(0.01, -0.04, "Points: estimate; bars: 95% cluster-bootstrap CI over questions (2,000 "
             "replicates). Y axes differ between panels.", fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(out / fname)
    plt.close(fig)


def fig_gee_forest(primary: Path, sensitivity: Path | None, out: Path) -> pd.DataFrame:
    series = [("Robust SE (primary)", primary / "gee_condition_effects.csv"),
              ("Bias-reduced SE", primary / "gee_condition_effects_bias_reduced.csv")]
    if sensitivity:
        series.append(("Robust SE, 2 key-disagreement items excluded",
                       sensitivity / "gee_condition_effects.csv"))
    frames = []
    for name, p in series:
        if p.exists():
            frames.append(pd.read_csv(p).assign(series=name))
    d = pd.concat(frames, ignore_index=True)
    rows = (d[["model_id", "language", "condition"]].drop_duplicates()
            .sort_values(["model_id", "language", "condition"], key=lambda s: s.map(
                {"sonnet55": 0, "qwen35_9b": 1}).fillna(s) if s.name == "model_id" else s))
    rows = rows.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(rows) + 1.2))
    for k, (name, _) in enumerate(series):
        s = d[d.series == name]
        for i, r in rows.iterrows():
            hit = s[(s.model_id == r.model_id) & (s.language == r.language) & (s.condition == r.condition)]
            if hit.empty or pd.isna(hit.iloc[0].odds_ratio):
                continue
            h = hit.iloc[0]
            y = i + (k - (len(series) - 1) / 2) * 0.24
            ax.plot([h.or_lo, h.or_hi], [y, y], color=SLOT[k], lw=2, solid_capstyle="round")
            ax.plot(h.odds_ratio, y, "o", ms=6, color=SLOT[k], markeredgecolor="white",
                    markeredgewidth=1.2, label=name if i == 0 else None)
    ax.axvline(1, color=INK2, lw=1, ls="--")
    ax.set_xscale("log")
    ticks = [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4]
    lo, hi = d.or_lo.min(), d.or_hi.max()
    ticks = [t for t in ticks if lo / 1.3 <= t <= hi * 1.3]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(range(len(rows)), [f"{MODEL_NAME.get(r.model_id, r.model_id)} · {r.language.upper()} · "
                                     f"{r.condition} vs C0" for r in rows.itertuples()])
    ax.invert_yaxis()
    ax.set_xlabel("Odds ratio of a correct response vs C0 (log scale, 95% CI)")
    ax.set_title("Prompting effect on accuracy: logistic GEE clustered by question\n", loc="left")
    _style(ax, "x")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(series), fontsize=7.5,
              handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(out / "fig3_gee_odds_ratios.png")
    plt.close(fig)
    return d


def fig_confidence(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    models = _models(df)
    bins = np.arange(-2.5, 105, 5)  # centred on multiples of 5, so 90 / 95 / 100 stay apart
    fig, axes = plt.subplots(1, len(models), figsize=(3.8 * len(models), 3.2), squeeze=False, sharey=True)
    for ax, m in zip(axes[0], models):
        g = df[(df.model_id == m) & df.confidence.notna()]
        for k, (lab, mask) in enumerate((("Correct", g.correct), ("Wrong", ~g.correct))):
            v = g[mask].confidence.clip(0, 100)
            h, _ = np.histogram(v, bins=bins)
            share = h / max(len(v), 1) * 100
            ax.bar(bins[:-1] + 2.5 + (k - 0.5) * 2.1, share, width=2.0, color=SLOT[k],
                   label=f"{lab} (n={len(v):,})")
        ax.set_xlim(32, 103)
        ax.set_xlabel("Stated confidence (bins centred on multiples of 5)")
        ax.set_title(MODEL_NAME.get(m, m), loc="left")
        ax.legend(loc="upper left", fontsize=8)
        _style(ax)
    axes[0][0].set_ylabel("Share of responses (%)")
    fig.text(0.01, -0.03, "All conditions and languages pooled; responses with a valid confidence.",
             fontsize=7.5, color=INK2)
    fig.suptitle("Stated confidence: correct vs wrong responses",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "fig4_confidence_distribution.png")
    plt.close(fig)

    rows = []
    for (m, l, c), g in df.groupby(["model_id", "language", "cond_label"]):
        cg = g[g.confidence.notna()]
        rows.append({
            "model_id": m, "language": l, "condition": c,
            "n_distinct_confidence_values": int(cg.confidence.nunique()),
            "share_conf_ge_90": float((cg.confidence >= 90).mean()),
            "share_conf_95_or_100": float(cg.confidence.isin([95, 100]).mean()),
            "mean_conf_correct": float(cg[cg.correct].confidence.mean()),
            "mean_conf_wrong": float(cg[~cg.correct].confidence.mean()),
            "accuracy": float(g.correct.mean()),
            "mean_conf_minus_accuracy_pp": float(cg.confidence.mean() - 100 * g.correct.mean()),
        })
    return pd.DataFrame(rows)


def fig_reliability(rel: pd.DataFrame, out: Path, min_n: int = 20) -> None:
    models = _models(rel)
    fig, axes = plt.subplots(len(models), 2, figsize=(7.2, 3.3 * len(models)), squeeze=False)
    for i, m in enumerate(models):
        for j, lang in enumerate(("it", "en")):
            ax = axes[i][j]
            ax.plot([0, 1], [0, 1], ls="--", color=INK2, lw=1)
            g = rel[(rel.model_id == m) & (rel.language == lang)]
            for k, c in enumerate(CONDS):
                h = g[(g.condition == c) & (g.n >= min_n)]
                ax.plot(h.mean_conf, h.accuracy, "-o", color=SLOT[k], lw=2, ms=5,
                        markeredgecolor="white", markeredgewidth=1, label=COND_NAME[c])
            ax.set_xlim(0.3, 1.01)
            ax.set_ylim(0, 1.02)
            ax.set_title(f"{MODEL_NAME.get(m, m)} · {LANG_NAME[lang]}", loc="left", fontsize=9)
            ax.set_xlabel("Mean stated confidence in bin")
            ax.set_ylabel("Observed accuracy")
            _style(ax, "both")
    axes[0][0].legend(loc="lower right", fontsize=7.5)
    fig.suptitle(f"Reliability diagrams (10 equal-width bins; bins with < {min_n} responses hidden)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "fig5_reliability_diagrams.png")
    plt.close(fig)


def fig_error_concentration(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    models = _models(df)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    rows = []
    for k, m in enumerate(models):
        e = (~df[df.model_id == m].correct).groupby(df[df.model_id == m].question_code).sum()
        e = e.sort_values(ascending=False)
        e = e[e > 0]
        cum = e.cumsum() / e.sum() * 100
        x = np.arange(1, len(e) + 1)
        ax.step(np.r_[0, x], np.r_[0, cum.to_numpy()], where="post", color=SLOT[k], lw=2)
        ax.text(x[-1] + 1, 100, f"{MODEL_NAME.get(m, m)}\n{len(e)} items", va="center", fontsize=8,
                color=INK)
        rows.append({"model_id": m, "wrong_responses": int(e.sum()), "items_with_any_error": int(len(e)),
                     "share_errors_top5_items": float(e.head(5).sum() / e.sum()),
                     "share_errors_top10_items": float(e.head(10).sum() / e.sum()),
                     "items_wrong_in_majority_of_runs": int((e > 40).sum())})
    ax.set_xlabel("Items, sorted by number of wrong responses (of 300)")
    ax.set_ylabel("Cumulative share of all wrong responses (%)")
    ax.set_ylim(0, 105)
    ax.set_xlim(0, None)
    ax.set_title("Errors are concentrated on few items", loc="left")
    _style(ax, "both")
    fig.tight_layout()
    fig.savefig(out / "fig6_error_concentration.png")
    plt.close(fig)
    return pd.DataFrame(rows)


def fig_year(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    t = (df.groupby(["model_id", "language", "year"])
         .agg(accuracy=("correct", "mean"), n_items=("question_code", "nunique")).reset_index())
    models = _models(df)
    fig, axes = plt.subplots(1, len(models), figsize=(3.8 * len(models), 3.1), squeeze=False)
    for ax, m in zip(axes[0], models):
        for lang in ("it", "en"):
            g = t[(t.model_id == m) & (t.language == lang)]
            ax.plot(g.year, g.accuracy * 100, "-o", color=LANG_COLOR[lang], lw=2, ms=5,
                    markeredgecolor="white", markeredgewidth=1, label=LANG_NAME[lang])
        ax.axvspan(2023.5, 2025.5, color=GRID, alpha=0.6, lw=0)
        ax.text(2024.5, ax.get_ylim()[1], "2024–25", ha="center", va="top", fontsize=7.5, color=INK2)
        ax.set_title(MODEL_NAME.get(m, m), loc="left")
        ax.set_xlabel("Exam year")
        ax.set_ylabel("Accuracy (%), all conditions")
        ax.set_xticks(sorted(t.year.unique()), [str(y)[2:] for y in sorted(t.year.unique())])
        _style(ax)
    axes[0][0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Accuracy by exam edition (descriptive; 25–49 items per year)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "fig7_accuracy_by_year.png")
    plt.close(fig)
    t["recent_2024_2025"] = t.year >= 2024
    return t


def fig_tokens(usage: pd.DataFrame, out: Path) -> None:
    models = _models(usage)
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.0), squeeze=False, sharey=True)
    for ax, m in zip(axes[0], models):
        for k, lang in enumerate(("it", "en")):
            g = usage[(usage.model_id == m) & (usage.language == lang)].set_index("cond_label").loc[CONDS]
            x = np.arange(len(CONDS)) + (k - 0.5) * 0.36
            ax.bar(x, g.mean_output_tokens, width=0.34, color=LANG_COLOR[lang], label=LANG_NAME[lang])
        ax.set_xticks(range(len(CONDS)), [COND_NAME[c] for c in CONDS], rotation=20, ha="right")
        ax.set_title(MODEL_NAME.get(m, m), loc="left")
        _style(ax)
    axes[0][0].set_ylabel("Mean output tokens per response")
    axes[0][0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Response length by condition (cost driver)", x=0.01, ha="left", fontsize=11,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "fig8_output_tokens.png")
    plt.close(fig)


# ---------------------------------------------------------------- tables
def key_review_table(df: pd.DataFrame, items, out: Path) -> pd.DataFrame:
    """Items whose pooled modal answer is a distractor for at least one model."""
    rows = []
    modal = {}
    for (m, code), g in df[df.answer.notna()].groupby(["model_id", "question_code"]):
        vc = g.pred_orig.astype(int).value_counts()
        modal[(m, code)] = (int(vc.index[0]), float(vc.iloc[0] / len(g)), float(1 - g.correct.mean()))
    models = _models(df)
    codes = sorted({c for (m, c), (o, _, _) in modal.items() if o != items[c].correct_orig})
    for c in codes:
        it = items[c]
        r = {"question_code": c, "year": it.year, "specialties": "; ".join(it.specialties),
             "official_key": LETTERS[it.correct_orig],
             "official_key_text_it": it.options["it"][it.correct_orig]}
        wrong_modes = []
        for m in models:
            o, share, err = modal.get((m, c), (None, np.nan, np.nan))
            r[f"{m}_error_rate"] = round(err, 3)
            r[f"{m}_modal_answer"] = LETTERS[o] if o is not None else ""
            r[f"{m}_modal_share"] = round(share, 3)
            if o is not None and o != it.correct_orig:
                wrong_modes.append(o)
        r["both_models_same_distractor"] = len(wrong_modes) == len(models) and len(set(wrong_modes)) == 1
        r["question_it"] = it.question["it"]
        for k, opt in enumerate(it.options["it"]):
            r[f"option_{LETTERS[k]}_it"] = opt
        rows.append(r)
    t = pd.DataFrame(rows).sort_values(["both_models_same_distractor"] +
                                       [f"{m}_error_rate" for m in models], ascending=False)
    t.to_csv(out / "items_flagged_for_key_review.csv", index=False, encoding="utf-8-sig")
    return t


def discordance_table(primary: Path) -> pd.DataFrame:
    c = pd.read_csv(primary / "contrasts.csv")
    c = c[c.family == "condition_vs_reference"].copy()
    c["discordant_items"] = c.a_right_b_wrong + c.a_wrong_b_right
    c["discordance_rate"] = c.discordant_items / c.n_items
    c["assumed_discordance_rate"] = ASSUMED_DISCORDANCE
    return c[["a", "b", "n_items", "a_right_b_wrong", "a_wrong_b_right", "discordant_items",
              "discordance_rate", "assumed_discordance_rate", "mcnemar_p", "mcnemar_p_adj"]]


def sensitivity_comparison(primary: Path, sensitivity: Path) -> pd.DataFrame:
    keys = ["model_id", "language", "condition"]
    cols = ["accuracy", "unanimity", "fleiss_kappa", "oci", "auroc_verbal", "auroc_consistency", "ece"]
    a = pd.read_csv(primary / "metrics_by_cell.csv")[keys + ["n_items"] + cols]
    b = pd.read_csv(sensitivity / "metrics_by_cell.csv")[keys + ["n_items"] + cols]
    t = a.merge(b, on=keys, suffixes=("_primary", "_sensitivity"))
    ga = pd.read_csv(primary / "gee_condition_effects.csv")[keys + ["odds_ratio", "or_lo", "or_hi", "p_adj"]]
    gb = pd.read_csv(sensitivity / "gee_condition_effects.csv")[keys + ["odds_ratio", "or_lo", "or_hi", "p_adj"]]
    g = ga.merge(gb, on=keys, suffixes=("_primary", "_sensitivity"))
    return t.merge(g, on=keys, how="left")


def condition_effects_all(folders: dict[str, Path]) -> pd.DataFrame:
    """GEE (robust, bias-reduced) and GLMM (pre-specified, + cell intercept) odds ratios in one table.

    GLMM files are written by analysis_r/glmm.R and are included when present.
    """
    rows = []
    for run, folder in folders.items():
        for name, f in (("GEE robust", "gee_condition_effects.csv"),
                        ("GEE bias-reduced", "gee_condition_effects_bias_reduced.csv")):
            if (folder / f).exists():
                for _, r in pd.read_csv(folder / f).iterrows():
                    rows.append(dict(data=run, model_type=name, model_id=r.model_id, language=r.language,
                                     condition=r.condition, odds_ratio=r.odds_ratio, ci_lo=r.or_lo,
                                     ci_hi=r.or_hi, p_holm=r.p_adj, holm_family="12 tests"))
        for name, f in (("GLMM question intercept (pre-specified)", "glmm_condition_effects.csv"),
                        ("GLMM question + cell intercepts", "glmm_condition_effects_cell.csv")):
            if (folder / f).exists():
                for _, r in pd.read_csv(folder / f).iterrows():
                    rows.append(dict(data=run, model_type=name, model_id=r.model_id, language=r.language,
                                     condition=r.contrast.split(" /")[0], odds_ratio=r["odds.ratio"],
                                     ci_lo=r["asymp.LCL"], ci_hi=r["asymp.UCL"], p_holm=r["p.value"],
                                     holm_family="3 tests per model x language"))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/main.yaml")
    ap.add_argument("--primary", required=True)
    ap.add_argument("--sensitivity", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    primary = Path(a.primary)
    sens = Path(a.sensitivity) if a.sensitivity else None

    cfg = load_config(a.config)
    df = load_all(cfg)
    items = load_itamed(cfg["dataset"]["path"])
    df = df.merge(pd.DataFrame([{"question_code": c, "year": i.year} for c, i in items.items()]),
                  on="question_code", how="left")
    metrics = pd.read_csv(primary / "metrics_by_cell.csv")

    fig_metric_by_condition(metrics, "accuracy", "Accuracy (%)", out, "fig1_accuracy_by_condition.png",
                            "Accuracy by prompting condition")
    fig_metric_by_condition(metrics, "unanimity", "Items with 10/10 identical answers (%)", out,
                            "fig2_unanimity_by_condition.png", "Run-to-run stability (unanimity)")
    fig_gee_forest(primary, sens, out)
    conf = fig_confidence(df, out)
    fig_reliability(pd.read_csv(primary / "reliability_bins.csv"), out)
    conc = fig_error_concentration(df, out)
    year = fig_year(df, out)
    fig_tokens(pd.read_csv(primary / "usage.csv"), out)

    conf.to_csv(out / "confidence_summary.csv", index=False)
    conc.to_csv(out / "error_concentration.csv", index=False)
    year.to_csv(out / "accuracy_by_year_pooled.csv", index=False)
    kr = key_review_table(df, items, out)
    discordance_table(primary).to_csv(out / "mcnemar_discordance.csv", index=False)
    if sens:
        sensitivity_comparison(primary, sens).to_csv(out / "primary_vs_sensitivity.csv", index=False)
    folders = {"primary": primary, **({"excl_key_disagreement_items": sens} if sens else {})}
    condition_effects_all(folders).to_csv(out / "condition_effects_all_models.csv", index=False)
    print({"out": str(out), "flagged_items": len(kr),
           "consensus_items": kr.loc[kr.both_models_same_distractor, "question_code"].tolist()})


if __name__ == "__main__":
    main()
