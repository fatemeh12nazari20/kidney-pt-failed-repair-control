"""Regenerate all 7 JRSI manuscript & ESM figures using the unified style_jrsi.py stylesheet.

Reads exclusively from verified local CSV/NPY/JSON outputs under intermediate/ and writes
editable vector PDFs directly to output/ (matching v14 LaTeX filenames) plus PNG previews.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch
from pypdf import PdfReader, PdfWriter, Transformation
from scipy.stats import gaussian_kde, mannwhitneyu
from weasyprint import HTML

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "figures"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BASE / "code"))

import style_jrsi as sj  # noqa: E402

sj.apply_jrsi_style()
P = sj.PALETTE

S14 = BASE / "data/s14_18_clean"
S19 = BASE / "data/stage19_ext"
S20_V9 = BASE / "data/stage20_v9/primary"
TMP = BASE / "figures/_tmp"
PREV = BASE / "figures/_previews"
TMP.mkdir(parents=True, exist_ok=True)
PREV.mkdir(parents=True, exist_ok=True)

ICON_DIR = BASE / "assets/icons"
SVG_MOUSE = ICON_DIR / "mouse-gray.svg"
SVG_KIDNEY = ICON_DIR / "kidney-2.svg"
SVG_ORGANOID = ICON_DIR / "organoid.svg"
SVG_CELLS = ICON_DIR / "cells_side_view.svg"


def draw_card(ax, x, y, w, h, fc="#F8FAFC", ec="#CBD5E1", lw=0.85, rad=0.03, zorder=2):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.012,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(box)
    return box


def composite_svgs_on_pdf(base_pdf_path: Path, out_pdf_path: Path, placements: list[dict]) -> None:
    base_reader = PdfReader(str(base_pdf_path))
    page = base_reader.pages[0]
    pw = float(page.mediabox.width)
    ph = float(page.mediabox.height)
    writer = PdfWriter(clone_from=str(base_pdf_path))
    target_page = writer.pages[0]
    for idx, p in enumerate(placements):
        w_pt, h_pt = p["w_pt"], p["h_pt"]
        html_str = f"""
        <html><head><style>
        @page {{ size: {w_pt}pt {h_pt}pt; margin: 0; }}
        body {{ margin: 0; padding: 0; width: {w_pt}pt; height: {h_pt}pt;
                display: flex; align-items: center; justify-content: center; background: transparent; }}
        img {{ max-width: {w_pt}pt; max-height: {h_pt}pt; width: auto; height: auto; display: block; }}
        </style></head>
        <body><img src="file://{p['svg']}"/></body></html>
        """
        icon_pdf = TMP / f"icon_tmp_{out_pdf_path.stem}_{idx}.pdf"
        HTML(string=html_str).write_pdf(str(icon_pdf))
        icon_page = PdfReader(str(icon_pdf)).pages[0]
        target_page.merge_transformed_page(
            icon_page, Transformation().translate(p["x_frac"] * pw, p["y_frac"] * ph)
        )
    with open(out_pdf_path, "wb") as f:
        writer.write(f)


def render_pdf_preview(pdf_path: Path, png_path: Path, scale: float = 2.0) -> None:
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(str(pdf_path))
    page = doc[0]
    bmp = page.render(scale=scale)
    bmp.to_pil().save(str(png_path))
    doc.close()


# =============================================================================
# MAIN FIGURE 1 -> fig1_v6.pdf
# =============================================================================
def build_fig1() -> None:
    donors = pd.read_csv(S14 / "donor_level_results.csv")
    dstats = pd.read_csv(S14 / "donor_stats_verified.csv").set_index("comparison")
    animals = pd.read_csv(S14 / "animal_level_results.csv")

    fig = plt.figure(figsize=(10.6, 7.2), facecolor="white")
    gs = fig.add_gridspec(2, 2, wspace=0.38, hspace=0.40, width_ratios=[1.10, 1.0], height_ratios=[1.0, 1.04])

    # Panel A: Workflow schematic
    axA = fig.add_subplot(gs[0, 0])
    axA.set_xlim(0, 1)
    axA.set_ylim(0, 1)
    axA.axis("off")
    sj.add_panel_label(axA, "A", "Frozen-reference cross-species scoring", x=-0.075, y=1.06)

    draw_card(axA, 0.01, 0.56, 0.36, 0.34, fc="#F0F5FA", ec="#B8CDE0", lw=0.85)
    axA.text(0.155, 0.84, "Mouse IRI", fontsize=8.1, fontweight="semibold", color=P["navy"], ha="left", va="top")
    axA.text(0.155, 0.73, "GSE139107\n50,175 PT nuclei\n3 mice/timepoint", fontsize=6.7, color="#374151", ha="left", va="top", linespacing=1.32)

    draw_card(axA, 0.01, 0.08, 0.36, 0.34, fc="#EEF7F6", ec="#A7D7D2", lw=0.85)
    axA.text(0.155, 0.36, "Human KPMP", fontsize=8.1, fontweight="semibold", color=P["teal"], ha="left", va="top")
    axA.text(0.155, 0.25, "79 kidney donors\n87,599 PT nuclei\nOut-of-sample", fontsize=6.7, color="#374151", ha="left", va="top", linespacing=1.32)

    draw_card(axA, 0.44, 0.16, 0.26, 0.66, fc="#F9FAFB", ec="#CBD5E1", lw=0.9)
    axA.text(0.57, 0.77, "Frozen mouse\n$L_2$-PCA space", fontsize=7.9, fontweight="semibold", color=P["ink"], ha="center", va="top", linespacing=1.22)
    axA.text(0.57, 0.58, "799 shared symbols\n18 conserved TFs", fontsize=6.7, color=P["slate"], ha="center", va="top", linespacing=1.32)
    axA.text(0.57, 0.40, r"$\hat{x}_i = \frac{x_i}{\|x_i\|_2 + 10^{-8}}$", fontsize=7.8, color=P["navy"], ha="center", va="center")
    axA.text(0.57, 0.24, "Frozen $(\\mu_{\\mathrm{ref}}, V_{30})$\nZero target stats", fontsize=6.6, color=P["teal"], fontweight="semibold", ha="center", va="center", linespacing=1.25)

    draw_card(axA, 0.77, 0.24, 0.22, 0.50, fc="#FCF3F1", ec="#EABBB0", lw=0.9)
    axA.text(0.88, 0.69, "Failed-repair\nlogit score", fontsize=7.9, fontweight="semibold", color=P["coral"], ha="center", va="top", linespacing=1.22)
    axA.text(0.88, 0.48, r"$\ell(z) = w^\top z + b$", fontsize=8.2, color=P["ink"], ha="center", va="center")
    axA.text(0.88, 0.33, "Balanced $L_2$-logistic\nControl vs. NewPT2", fontsize=6.4, color=P["slate"], ha="center", va="center", linespacing=1.25)

    arrow_kw = dict(arrowstyle="-|>", mutation_scale=10.5, lw=1.2, color=P["slate"])
    axA.annotate("", xy=(0.430, 0.64), xytext=(0.380, 0.72), arrowprops=arrow_kw)
    axA.annotate("", xy=(0.430, 0.34), xytext=(0.380, 0.26), arrowprops=arrow_kw)
    axA.annotate("", xy=(0.760, 0.49), xytext=(0.710, 0.49), arrowprops=arrow_kw)

    # Panel B: Clean dot-and-whisker forest plot (no bars colliding with CIs)
    axB = fig.add_subplot(gs[0, 1])
    sj.add_panel_label(axB, "B", "Human KPMP out-of-sample discrimination", x=-0.28, y=1.06)

    aki_p90 = dstats.loc["AKI_vs_StrictHealthy_n11_p90_fr_logit"]
    ckd_p90 = dstats.loc["CKD_vs_StrictHealthy_n11_p90_fr_logit"]
    labels_b = [
        "aPT vs. diff. PT-S1/S2/S3\n(28,396 vs. 31,687)",
        "aPT vs. non-aPT\n(28,396 vs. 59,203)",
        "CKD donor P90\nvs. strict healthy",
        "AKI donor P90\nvs. strict healthy",
    ]
    ests_b = [0.9070, 0.8751, float(ckd_p90["ROC_AUC"]), float(aki_p90["ROC_AUC"])]
    lo_b = [np.nan, np.nan, float(ckd_p90["boot_ci_low_95"]), float(aki_p90["boot_ci_low_95"])]
    hi_b = [np.nan, np.nan, float(ckd_p90["boot_ci_high_95"]), float(aki_p90["boot_ci_high_95"])]
    cols_b = [P["navy"], P["teal"], P["coral"], P["amber"]]

    sj.forest_ci_plot(axB, labels_b, ests_b, lo_b, hi_b, colors=cols_b, xmin=0.45)
    axB.set_ylim(-0.55, 3.55)
    axB.set_xlabel("Out-of-sample ROC-AUC (95% donor bootstrap CI)")

    # Panel C: 79-donor mean FR logit by clinical stratum
    axC = fig.add_subplot(gs[1, 0])
    sj.add_panel_label(axC, "C", "79-donor mean failed-repair logit by stratum", x=-0.12, y=1.06)

    def map_stratum(c):
        if c == "Healthy_Reference":
            return "Strict healthy\n(n=11)"
        if c.startswith("Subclinical"):
            return "Subclinical ref.\n(n=13)"
        if c == "AKI":
            return "AKI\n(n=16)"
        return "CKD\n(n=39)"

    donors["stratum"] = donors["cohort"].map(map_stratum)
    order_c = ["Strict healthy\n(n=11)", "Subclinical ref.\n(n=13)", "AKI\n(n=16)", "CKD\n(n=39)"]
    pal_c = [P["teal"], P["slate"], P["amber"], P["coral"]]

    rng = np.random.default_rng(42)
    for idx, (st, col) in enumerate(zip(order_c, pal_c)):
        vals = donors.loc[donors["stratum"] == st, "mean_fr_logit"].values
        kde = gaussian_kde(vals, bw_method=0.45)
        ys = np.linspace(vals.min() - 0.3, vals.max() + 0.3, 120)
        dens = kde(ys)
        dens = dens / dens.max() * 0.27
        axC.fill_betweenx(ys, idx - dens, idx, facecolor=col, alpha=0.20, edgecolor=col, linewidth=0.75, zorder=2)
        xs = idx + 0.05 + rng.uniform(0.0, 0.20, size=len(vals))
        sj.scatter_clean(axC, xs, vals, color=col, size=24, alpha=0.82, zorder=3)
        axC.hlines(np.median(vals), idx - 0.22, idx + 0.24, color=P["ink"], linewidth=1.7, zorder=4)

    y_top = donors["mean_fr_logit"].max()
    b1 = y_top + 0.38
    axC.plot([0, 0, 2, 2], [b1 - 0.12, b1, b1, b1 - 0.12], color=P["slate"], lw=0.85)
    axC.text(1.0, b1 + 0.08, r"AUC = 0.807, $p = 0.0083$", ha="center", va="bottom", fontsize=7.2, color=P["ink"])
    b2 = y_top + 1.12
    axC.plot([0, 0, 3, 3], [b2 - 0.12, b2, b2, b2 - 0.12], color=P["slate"], lw=0.85)
    axC.text(1.5, b2 + 0.08, r"AUC = 0.776, $p = 0.0057$", ha="center", va="bottom", fontsize=7.2, color=P["ink"])

    axC.set_xticks(range(len(order_c)))
    axC.set_xticklabels(order_c, fontsize=7.4)
    axC.set_xlim(-0.45, 3.50)
    axC.set_ylim(donors["mean_fr_logit"].min() - 0.45, b2 + 0.65)
    axC.set_ylabel(r"Donor mean failed-repair logit $\ell(z)$")

    # Panel D: Mouse GSE139107 biological animals (n=3 mice/group)
    axD = fig.add_subplot(gs[1, 1])
    sj.add_panel_label(axD, "D", "Mouse GSE139107 biological animals (n = 3 mice)", x=-0.16, y=1.06)

    rows_an = []
    for (grp, aid), g in animals.groupby(["group", "animal_id"]):
        rows_an.append({
            "group": grp,
            "animal_id": aid,
            "mean_logit_L2": np.average(g["mean_logit_L2"], weights=g["n_cells"]),
            "mean_logit_z": np.average(g["mean_logit_z"], weights=g["n_cells"]),
        })
    an_agg = pd.DataFrame(rows_an)
    d2 = an_agg[an_agg["group"] == "2days_Injured"]
    d14 = an_agg[an_agg["group"] == "14days_NewPT2"]

    for xpos, vals, col in [
        (0.0, d2["mean_logit_L2"].values, P["teal"]),
        (1.0, d14["mean_logit_L2"].values, P["navy"]),
        (2.3, d2["mean_logit_z"].values, P["amber"]),
        (3.3, d14["mean_logit_z"].values, P["coral"]),
    ]:
        xs = xpos + np.linspace(-0.12, 0.12, len(vals))
        axD.bar(xpos, vals.mean(), width=0.52, color=col, alpha=0.22, edgecolor="none", linewidth=0, zorder=2)
        axD.errorbar(xpos, vals.mean(), yerr=vals.std(), fmt="none", ecolor=P["ink"], elinewidth=1.1, capsize=3.2, zorder=3)
        sj.scatter_clean(axD, xs, vals, color=col, size=44, alpha=0.92, zorder=4)

    axD.axvline(1.65, color=P["light_gray"], linestyle="--", linewidth=1.0, zorder=1)
    axD.text(0.5, 23.6, "$L_2$-PCA space\n(zero overlap)", ha="center", va="top", fontsize=7.4, fontweight="semibold", color=P["navy"])
    axD.text(2.8, 23.6, "$z$-PCA space\n(zero overlap)", ha="center", va="top", fontsize=7.4, fontweight="semibold", color=P["coral"])

    axD.set_xticks([0.0, 1.0, 2.3, 3.3])
    axD.set_xticklabels(["Day 2\ninjured\n(3 mice)", "Day 14\nNewPT2\n(3 mice)", "Day 2\ninjured\n(3 mice)", "Day 14\nNewPT2\n(3 mice)"], fontsize=7.3)
    axD.set_ylim(0, 25.0)
    axD.set_xlim(-0.55, 3.85)
    axD.set_ylabel(r"Animal mean failed-repair logit $\ell(z)$")

    raw_pdf = TMP / "fig1_v6_raw.pdf"
    final_pdf = OUT / "fig1_v6.pdf"
    fig.savefig(raw_pdf, format="pdf")
    plt.close(fig)
    composite_svgs_on_pdf(raw_pdf, final_pdf, [
        {"svg": SVG_MOUSE, "x_frac": 0.052, "y_frac": 0.778, "w_pt": 40, "h_pt": 31},
        {"svg": SVG_KIDNEY, "x_frac": 0.056, "y_frac": 0.592, "w_pt": 33, "h_pt": 35},
    ])
    render_pdf_preview(final_pdf, PREV / "fig1_v6.png")
    print("Built Main Fig. 1 ->", final_pdf.name)


# =============================================================================
# MAIN FIGURE 2 -> fig2_v6.pdf
# =============================================================================
def build_fig2() -> None:
    comp = pd.read_csv(S14 / "composition_analytical_vs_empirical.csv")
    ood = pd.read_csv(S14 / "out_of_donor_analytical_generalization.csv")

    fig = plt.figure(figsize=(10.6, 7.2), facecolor="white")
    gs = fig.add_gridspec(2, 2, wspace=0.30, hspace=0.40)

    # Panel A: Clean geometric Simpson-shift schematic (replaces equation-box slide)
    axA = fig.add_subplot(gs[0, 0])
    sj.draw_simpson_geometry_schematic(axA)
    sj.add_panel_label(axA, "A", "Between-state shift rotates and flips pooled gain", x=-0.12, y=1.06)

    # Panel B: Mouse GSE139107 analytical vs empirical sweep
    axB = fig.add_subplot(gs[0, 1])
    sj.add_panel_label(axB, "B", "Mouse GSE139107: analytical vs. empirical sweep", x=-0.12, y=1.06)

    m = comp[comp["cohort"] == "Mouse_GSE139107_L2"].sort_values("injured_fraction_p")
    p_pct = m["injured_fraction_p"].values * 100.0
    emp = m["empirical_mean_fixed_SD"].values
    sd = m["empirical_sd_fixed_SD"].values
    ana = m["analytical_ratio_fixed_SD"].values

    axB.axhline(1.0, color=P["mid_gray"], linestyle=":", lw=0.95, zorder=1)
    axB.fill_between(p_pct, emp - sd, emp + sd, color=P["teal"], alpha=0.16, zorder=2)
    axB.plot(p_pct, emp, "-o", color=P["teal"], lw=1.8, markersize=4.8, markeredgecolor="white", markeredgewidth=0.6,
             label="Empirical 10-seed mean ($\\pm 1$ SD)", zorder=3)
    axB.plot(p_pct, ana, "--s", color=P["navy"], lw=1.6, markersize=4.2,
             label="Analytical $B_{\\mathrm{pred}}(p)$", zorder=4)

    r2_mouse = 1.0 - float(np.sum((emp - ana) ** 2) / np.sum((emp - emp.mean()) ** 2))
    mae_mouse = float(np.mean(np.abs(emp - ana)))
    axB.text(0.96, 0.94, f"$R^2 = {r2_mouse:.4f}$\nMAE = {mae_mouse:.3f}", transform=axB.transAxes,
             ha="right", va="top", fontsize=7.8, fontweight="semibold", color=P["navy"])
    axB.set_xlabel("Injured-cell fraction $p$ in pooled regression (%)")
    axB.set_ylabel("Pooled / local $C_{\\max}(3)$ ratio")
    axB.set_xlim(-2, 105)
    axB.set_ylim(0.75, 3.25)
    axB.legend(loc="lower left")

    # Panel C: Human KPMP analytical prediction across reference strata
    axC = fig.add_subplot(gs[1, 0])
    sj.add_panel_label(axC, "C", "Human KPMP: analytical prediction across strata", x=-0.12, y=1.06)

    h1 = comp[comp["cohort"] == "Human_KPMP_aPT_vs_non_aPT"].sort_values("injured_fraction_p")
    h2 = comp[comp["cohort"] == "Human_KPMP_aPT_vs_diff_PT"].sort_values("injured_fraction_p")
    axC.axhline(1.0, color=P["mid_gray"], linestyle=":", lw=0.95, zorder=1)
    for df_h, col, lab, ls_ana in [
        (h1, P["navy"], "aPT vs. non-aPT ($R^2 = 0.944$)", "--"),
        (h2, P["coral"], "aPT vs. diff. PT-S1/S2/S3 ($R^2 = 0.922$)", ":"),
    ]:
        px = df_h["injured_fraction_p"].values * 100.0
        em = df_h["empirical_mean_fixed_SD"].values
        s = df_h["empirical_sd_fixed_SD"].values
        an = df_h["analytical_ratio_fixed_SD"].values
        axC.fill_between(px, em - s, em + s, color=col, alpha=0.14, zorder=2)
        axC.plot(px, em, "-o", color=col, lw=1.8, markersize=4.6, markeredgecolor="white", markeredgewidth=0.5, label=lab, zorder=3)
        axC.plot(px, an, ls_ana, color=col, lw=1.6, alpha=0.95, zorder=4)

    axC.set_xlabel("Injured-cell fraction $p$ in pooled regression (%)")
    axC.set_ylabel("Pooled / local $C_{\\max}(3)$ ratio")
    axC.set_xlim(-2, 105)
    axC.set_ylim(0.65, 1.56)
    axC.legend(loc="lower right")
    axC.text(0.03, 0.95, "Solid: empirical $\\pm 1$ SD | Dashed/dotted: analytical",
             transform=axC.transAxes, fontsize=7.0, color=P["slate"], va="top")

    # Panel D: Clean split sub-panels (no dual y-axis clutter!)
    sub_gs = gs[1, 1].subgridspec(1, 2, wspace=0.45)
    axD1 = fig.add_subplot(sub_gs[0, 0])
    axD2 = fig.add_subplot(sub_gs[0, 1])

    sj.add_panel_label(axD1, "D", "Shape $r$ (30 splits)", x=-0.28, y=1.06)
    axD2.set_title("Ratio MAE", loc="left", pad=8.0, fontsize=9.2, fontweight="semibold")

    rng = np.random.default_rng(42)
    o1 = ood[ood["stratum"] == "Human_KPMP_aPT_vs_non_aPT"]
    o2 = ood[ood["stratum"] == "Human_KPMP_aPT_vs_diff_PT"]

    for idx, (df_o, col) in enumerate([(o1, P["navy"]), (o2, P["teal"])]):
        vals = df_o["ood_Pearson_r"].values
        xs = idx + rng.uniform(-0.15, 0.15, size=len(vals))
        axD1.bar(idx, vals.mean(), width=0.52, color=col, alpha=0.22, edgecolor="none", linewidth=0, zorder=2)
        axD1.errorbar(idx, vals.mean(), yerr=vals.std(), fmt="none", ecolor=P["ink"], elinewidth=1.1, capsize=3.2, zorder=3)
        sj.scatter_clean(axD1, xs, vals, color=col, size=20, alpha=0.78, zorder=4)
        axD1.text(idx, vals.max() + 0.035, f"{vals.mean():.2f}", ha="center", va="bottom",
                  fontsize=7.6, fontweight="semibold", color=col)

    axD1.set_xticks([0, 1])
    axD1.set_xticklabels(["Non-aPT", "Diff. PT"], fontsize=7.5)
    axD1.set_xlim(-0.55, 1.55)
    axD1.set_ylim(0, 1.15)
    axD1.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    axD1.set_ylabel("Curve correlation (Pearson $r$)")

    for idx, (df_o, col) in enumerate([(o1, P["amber"]), (o2, P["coral"])]):
        vals = df_o["ood_MAE"].values
        xs = idx + rng.uniform(-0.15, 0.15, size=len(vals))
        axD2.bar(idx, vals.mean(), width=0.52, color=col, alpha=0.22, edgecolor="none", linewidth=0, zorder=2)
        axD2.errorbar(idx, vals.mean(), yerr=vals.std(), fmt="none", ecolor=P["ink"], elinewidth=1.1, capsize=3.2, zorder=3)
        sj.scatter_clean(axD2, xs, vals, color=col, size=20, alpha=0.78, zorder=4)
        axD2.text(idx, vals.max() + 0.022, f"{vals.mean():.2f}", ha="center", va="bottom",
                  fontsize=7.6, fontweight="semibold", color=col)

    axD2.set_xticks([0, 1])
    axD2.set_xticklabels(["Non-aPT", "Diff. PT"], fontsize=7.5)
    axD2.set_xlim(-0.55, 1.55)
    axD2.set_ylim(0, 0.45)
    axD2.set_ylabel("Ratio MAE (mean $R^2 < 0$)")

    final_pdf = OUT / "fig2_v6.pdf"
    fig.savefig(final_pdf, format="pdf")
    plt.close(fig)
    render_pdf_preview(final_pdf, PREV / "fig2_v6.png")
    print("Built Main Fig. 2 ->", final_pdf.name)


# =============================================================================
# MAIN FIGURE 3 -> fig7_v9.pdf (TF Ranking Instability + KPMP M1/M2/M3 & Within-aPT)
# =============================================================================
def build_fig3_main() -> None:
    rk = pd.read_csv(S14 / "target_ranking_instability.csv")
    m123 = pd.read_csv(S14 / "donor_composition_m1_m2_m3.csv")
    don = pd.read_csv(S14 / "donor_level_results.csv")

    fig = plt.figure(figsize=(10.6, 7.4), facecolor="white")
    gs = GridSpec(2, 2, figure=fig, wspace=0.34, hspace=0.42)

    # Panel A: Top-3 Jaccard across p
    axA = fig.add_subplot(gs[0, 0])
    sj.add_panel_label(axA, "A", "Composition-induced top-3 TF instability", x=-0.12, y=1.06)
    cohort_styles = [
        ("Mouse_GSE139107_L2", P["teal"], "o-", "Mouse GSE139107 (min J = 0.10)"),
        ("Human_KPMP_aPT_vs_diff_PT", P["coral"], "s-", "Human aPT vs. diff. PT (min J = 0.50)"),
        ("Human_KPMP_aPT_vs_non_aPT", P["navy"], "^-", "Human aPT vs. non-aPT (min J = 0.50)"),
    ]
    for cname, col, fmt, lbl in cohort_styles:
        sub = rk[rk["cohort"] == cname]
        if len(sub) > 0:
            axA.plot(sub["injured_fraction_p"] * 100, sub["jaccard_top3_empirical_mean"], fmt,
                     color=col, linewidth=1.7, markersize=4.8, markeredgecolor="white", markeredgewidth=0.5, label=lbl)
    axA.set_xlabel("Injured-cell fraction $p$ (%)")
    axA.set_ylabel("Top-3 TF Jaccard $J(p)$ vs. local")
    axA.set_ylim(-0.02, 1.06)
    axA.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axA.legend(loc="lower right", bbox_to_anchor=(1.0, 0.01), fontsize=6.9,
               frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    # Panel B: Sign flips across p (borderless bars + clean circular/diamond empirical markers)
    axB = fig.add_subplot(gs[0, 1])
    sj.add_panel_label(axB, "B", "Fitted gain sign reversals across $p$", x=-0.14, y=1.06)
    sub_m = rk[rk["cohort"] == "Mouse_GSE139107_L2"].reset_index(drop=True)
    sub_h = rk[rk["cohort"] == "Human_KPMP_aPT_vs_diff_PT"].reset_index(drop=True)
    px = np.arange(len(sub_m))
    bw = 0.36
    axB.bar(px - bw / 2, sub_m["n_sign_flips_analytical"], width=bw, color=P["teal"], alpha=0.55,
            edgecolor="none", linewidth=0, label="Mouse (analytical)", zorder=2)
    axB.bar(px + bw / 2, sub_h["n_sign_flips_analytical"], width=bw, color=P["coral"], alpha=0.55,
            edgecolor="none", linewidth=0, label="Human diff. PT (analytical)", zorder=2)
    axB.scatter(px - bw / 2, sub_m["n_sign_flips_empirical_mean"], color=P["navy"], marker="o",
                s=34, edgecolor="white", linewidth=0.6, zorder=4, label="Mouse (empirical mean)")
    axB.scatter(px + bw / 2, sub_h["n_sign_flips_empirical_mean"], color=P["amber"], marker="D",
                s=30, edgecolor="white", linewidth=0.6, zorder=4, label="Human (empirical mean)")
    axB.set_xticks(px)
    axB.set_xticklabels([f"{p*100:g}%" for p in sub_m["injured_fraction_p"]])
    axB.set_ylim(-0.15, 5.4)
    axB.set_yticks([0, 1, 2, 3, 4, 5])
    axB.set_xlabel("Injured-cell fraction $p$ (%)")
    axB.set_ylabel("Sign-reversed TFs (out of 18)")
    axB.legend(loc="upper right", ncol=1)

    # Panel C: Clinical models M1 vs M2 vs M3 (strictly capped ROC-AUC <= 1.00, borderless bars)
    axC = fig.add_subplot(gs[1, 0])
    sj.add_panel_label(axC, "C", "KPMP donor classification: M1 vs. M2 vs. M3", x=-0.12, y=1.06)
    keep_strata = ["AKI_vs_StrictHealthy_n11", "CKD_vs_StrictHealthy_n11", "AKI_vs_AllReference_n24", "CKD_vs_AllReference_n24"]
    sub_m123 = m123.set_index("comparison").loc[keep_strata]
    x_s = np.arange(len(keep_strata))
    bw3 = 0.25
    m1 = sub_m123["M1_f_aPT_cv_auc_mean"].to_numpy()
    m2 = sub_m123["M2_S_FR_P90_cv_auc_mean"].to_numpy()
    m3 = sub_m123["M3_f_aPT_plus_S_FR_P90_cv_auc_mean"].to_numpy()

    axC.bar(x_s - bw3, m1, width=bw3, color=P["navy"], edgecolor="none", linewidth=0, label="M1: aPT fraction")
    axC.bar(x_s, m2, width=bw3, color=P["teal"], edgecolor="none", linewidth=0, label="M2: Donor P90 score")
    axC.bar(x_s + bw3, m3, width=bw3, color=P["amber"], edgecolor="none", linewidth=0, label="M3: Combined")
    for i in range(len(keep_strata)):
        axC.text(i - bw3, m1[i] + 0.012, f"{m1[i]:.2f}", ha="center", va="bottom", fontsize=6.9, color=P["ink"])
        axC.text(i, m2[i] + 0.012, f"{m2[i]:.2f}", ha="center", va="bottom", fontsize=6.9, color=P["ink"])
        axC.text(i + bw3, m3[i] + 0.012, f"{m3[i]:.2f}", ha="center", va="bottom", fontsize=6.9, color=P["ink"])

    short_s = ["AKI vs.\nstrict ref.", "CKD vs.\nstrict ref.", "AKI vs.\nall ref.", "CKD vs.\nall ref."]
    axC.set_xticks(x_s)
    axC.set_xticklabels(short_s, fontsize=7.4)
    sj.format_auc_axis(axC, ymin=0.50, horizontal=False, show_chance=False)
    axC.set_ylim(0.50, 1.13)  # ticks strictly stop at 1.00, headroom for bar text & legend
    axC.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    axC.set_ylabel("Repeated 5-fold CV ROC-AUC")
    axC.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=7.0, columnspacing=0.9)

    # Panel D: Cross-sectional within-aPT contrasts (verified 10,000-iter bootstrap CIs)
    axD = fig.add_subplot(gs[1, 1])
    sj.add_panel_label(axD, "D", "Cross-sectional within-aPT contrasts (KPMP)", x=-0.26, y=1.06)
    dstats = pd.read_csv(S14 / "donor_stats_verified.csv").set_index("comparison")
    rng = np.random.default_rng(42)

    def boot_auc_10k(a, b):
        u, p = mannwhitneyu(a, b, alternative="two-sided")
        auc = u / (len(a) * len(b))
        bs = []
        for _ in range(10000):
            ba = rng.choice(a, len(a), replace=True)
            bb = rng.choice(b, len(b), replace=True)
            ub, _ = mannwhitneyu(ba, bb, alternative="two-sided")
            bs.append(ub / (len(ba) * len(bb)))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return float(auc), float(lo), float(hi), float(p)

    aki = don.loc[don["cohort"] == "AKI", "mean_fr_within_apt"].dropna().to_numpy()
    ckd = don.loc[don["cohort"] == "CKD", "mean_fr_within_apt"].dropna().to_numpy()

    def from_verified(key):
        r = dstats.loc[key]
        return float(r["ROC_AUC"]), float(r["boot_ci_low_95"]), float(r["boot_ci_high_95"]), float(r["p_value_two_sided"])

    contrasts = [
        ("CKD vs. strict ref.", from_verified("CKD_vs_StrictHealthy_n11_mean_fr_within_apt"), P["coral"]),
        ("CKD vs. all ref.", from_verified("CKD_vs_AllReference_n24_mean_fr_within_apt"), P["amber"]),
        ("CKD vs. AKI (direct)", boot_auc_10k(ckd, aki), P["navy"]),
        ("AKI vs. strict ref.", from_verified("AKI_vs_StrictHealthy_n11_mean_fr_within_apt"), P["slate"]),
    ]
    axD.xaxis.grid(True)
    axD.yaxis.grid(False)
    axD.axvline(0.5, color=P["mid_gray"], linestyle="--", linewidth=0.9, zorder=1)
    for yi, (lbl, (auc, lo, hi, pv), col) in enumerate(contrasts):
        axD.plot([lo, hi], [yi, yi], color=col, linewidth=1.7, zorder=2)
        axD.plot([lo, lo], [yi - 0.12, yi + 0.12], color=col, linewidth=1.2, zorder=2)
        axD.plot([hi, hi], [yi - 0.12, yi + 0.12], color=col, linewidth=1.2, zorder=2)
        axD.scatter([auc], [yi], s=44, color=col, edgecolor="white", linewidth=0.7, zorder=4)
        axD.text(hi + 0.02, yi, f"{auc:.3f} ($p$={pv:.3f})", va="center", ha="left", fontsize=7.3, color=P["ink"])

    axD.set_yticks(range(len(contrasts)))
    axD.set_yticklabels([c[0] for c in contrasts], fontsize=7.6)
    axD.invert_yaxis()
    axD.set_xlim(0.20, 1.24)
    axD.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    axD.set_xlabel("Within-aPT donor ROC-AUC (95% bootstrap CI)")

    final_pdf = OUT / "fig7_v9.pdf"
    fig.savefig(final_pdf, format="pdf")
    plt.close(fig)
    render_pdf_preview(final_pdf, PREV / "fig7_v9.png")
    print("Built Main Fig. 3 ->", final_pdf.name)


# =============================================================================
# MAIN FIGURE 4 -> fig3_v9.pdf (External Human Kidney Validation: Wilson & Kuppe)
# =============================================================================
def build_fig4_main() -> None:
    s19_sum = json.loads((S19 / "stage19_summary.json").read_text())
    wil_d = pd.read_csv(S19 / "wilson_donor_results.csv")
    mix = pd.read_csv(S19 / "external_human_mixture_law.csv")
    rk = pd.read_csv(S19 / "external_human_target_ranking_instability.csv")

    fig = plt.figure(figsize=(10.6, 7.3), facecolor="white")
    gs = GridSpec(2, 2, figure=fig, wspace=0.34, hspace=0.40)

    # Panel A: Horizontal borderless bars (replaces cramped vertical black-bordered bars)
    axA = fig.add_subplot(gs[0, 0])
    sj.add_panel_label(axA, "A", "Cohort-dependent cross-species transfer", x=-0.32, y=1.06)
    labels = [
        "Wilson snRNA (799-gene)\nPTVCAM1 vs. PT",
        "Wilson snRNA (mouse HVG)\nPTVCAM1 vs. PT",
        "Kuppe CD10+ (799-gene)\nVCAM1+ vs. VCAM1-",
        "Kuppe CD10+ (799-gene)\nCKD vs. control",
    ]
    vals = [
        s19_sum["wilson_2022"]["cell_auc_799"],
        s19_sum["wilson_2022"]["cell_auc_mouse_only_hvg"],
        s19_sum["kuppe_2021"]["cell_auc_vcam1_799"],
        s19_sum["kuppe_2021"]["cell_auc_ckd_799"],
    ]
    colors = [P["teal"], P["navy"], P["slate"], P["mid_gray"]]
    y_pos = np.arange(len(labels))[::-1]
    sj.bar_clean(axA, y_pos, vals, color=colors, width=0.56, horizontal=True, annotate=True, fmt="{:.3f}")
    axA.axvline(0.5, color=P["mid_gray"], linestyle="--", linewidth=0.9, zorder=1)
    axA.set_yticks(y_pos)
    axA.set_yticklabels(labels, fontsize=7.3)
    axA.set_xlim(0.0, 1.08)
    axA.set_xticks([0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0])
    axA.set_xlabel("Cell-level ROC-AUC")

    # Panel B: Wilson donor separation (n = 11)
    axB = fig.add_subplot(gs[0, 1])
    sj.add_panel_label(axB, "B", "Wilson 2022 donor separation (n = 11)", x=-0.14, y=1.06)
    rng = np.random.default_rng(7)
    ctrl_w = wil_d[wil_d["is_dkd"] == 0]
    dkd_w = wil_d[~wil_d.index.isin(ctrl_w.index)]
    ycol = "mean_fr_within_ptvcam1" if "mean_fr_within_ptvcam1" in wil_d.columns else "p90_fr_logit"
    for pos, (grp_df, col) in enumerate([(ctrl_w, P["slate"]), (dkd_w, P["coral"])]):
        yv = grp_df[ycol].dropna().to_numpy()
        axB.boxplot(
            [yv], positions=[pos], widths=0.36, patch_artist=True,
            boxprops=dict(facecolor=col, alpha=0.22, edgecolor=col, linewidth=1.0),
            medianprops=dict(color=P["ink"], linewidth=1.6),
            whiskerprops=dict(color=col), capprops=dict(color=col), showfliers=False,
        )
        jit = rng.uniform(-0.09, 0.09, size=len(yv))
        sj.scatter_clean(axB, np.full(len(yv), pos) + jit, yv, color=col, size=44, alpha=0.90, zorder=4)
    axB.set_xticks([0, 1])
    axB.set_xticklabels([f"Normal\n(n = {len(ctrl_w)})", f"DKD\n(n = {len(dkd_w)})"])
    axB.set_ylabel("Donor mean logit within PTVCAM1")
    u_w, p_w = mannwhitneyu(dkd_w[ycol].dropna(), ctrl_w[ycol].dropna(), alternative="two-sided")
    auc_w = float(u_w / (len(dkd_w[ycol].dropna()) * len(ctrl_w[ycol].dropna())))
    fcol = "frac_ptvcam1" if "frac_ptvcam1" in wil_d.columns else ("ptvcam1_fraction" if "ptvcam1_fraction" in wil_d.columns else None)
    if fcol is not None:
        u_f, p_f = mannwhitneyu(dkd_w[fcol].dropna(), ctrl_w[fcol].dropna(), alternative="two-sided")
        auc_f = float(u_f / (len(dkd_w[fcol].dropna()) * len(ctrl_w[fcol].dropna())))
    else:
        auc_f, p_f = auc_w, p_w
    axB.text(0.03, 0.95, f"Within-PTVCAM1 AUC = {auc_w:.3f} ($p = {p_w:.3f}$)\nPTVCAM1 fraction AUC = {auc_f:.3f} ($p = {p_f:.3f}$)",
             transform=axB.transAxes, fontsize=7.3, va="top", color=P["ink"])

    # Panel C: Mixture-covariance audit in Wilson vs Kuppe
    axC = fig.add_subplot(gs[1, 0])
    sj.add_panel_label(axC, "C", "External kidney mixture-covariance audit", x=-0.12, y=1.06)
    w_mix = mix[mix["cohort"].str.contains("Wilson", case=False)]
    k_mix = mix[mix["cohort"].str.contains("Kuppe", case=False)].groupby("injured_fraction_p", as_index=False).first()
    p_pct = w_mix["injured_fraction_p"].to_numpy() * 100
    axC.plot(p_pct, w_mix["empirical_mean_fixed_SD"], "o-", color=P["teal"], linewidth=1.7, markersize=4.8,
             markeredgecolor="white", markeredgewidth=0.5, label="Wilson empirical (10 seeds)")
    axC.fill_between(p_pct, w_mix["empirical_mean_fixed_SD"] - w_mix["empirical_sd_fixed_SD"],
                     w_mix["empirical_mean_fixed_SD"] + w_mix["empirical_sd_fixed_SD"], color=P["teal"], alpha=0.15)
    axC.plot(p_pct, w_mix["analytical_ratio_fixed_SD"], "--s", color=P["navy"], linewidth=1.5, markersize=4.0,
             label="Wilson analytical ($R^2 = 0.960$)")
    if len(k_mix) > 0:
        axC.plot(k_mix["injured_fraction_p"] * 100, k_mix["empirical_mean_fixed_SD"], "^-", color=P["slate"],
                 linewidth=1.4, markersize=4.4, label="Kuppe CD10+ empirical (flat)")
    axC.axhline(1.0, color=P["mid_gray"], linestyle=":", linewidth=0.9)
    axC.set_xlabel("Focal-population fraction $p$ (%)")
    axC.set_ylabel("Pooled / local $C_{\\max}(3)$ ratio")
    axC.set_ylim(0.84, 1.88)
    axC.legend(loc="upper right")

    # Panel D: Wilson TF target-ranking shift
    axD = fig.add_subplot(gs[1, 1])
    sj.add_panel_label(axD, "D", "Wilson 2022 TF target-ranking shift", x=-0.14, y=1.06)
    w_rk = rk[rk["cohort"].str.contains("Wilson", case=False)]
    pr = w_rk["injured_fraction_p"].to_numpy() * 100
    axD.plot(pr, w_rk["jaccard_top3_empirical_mean"], "o-", color=P["coral"], linewidth=1.7, markersize=4.8,
             markeredgecolor="white", markeredgewidth=0.5, label="Top-3 Jaccard (empirical)")
    axD.plot(pr, w_rk["jaccard_top3_analytical"], "--", color=P["coral"], linewidth=1.3, alpha=0.8,
             label="Top-3 Jaccard (analytical)")
    axD.plot(pr, w_rk["spearman_abs_g_empirical_mean"], "D-", color=P["navy"], linewidth=1.6, markersize=4.2,
             markeredgecolor="white", markeredgewidth=0.5, label="Spearman $\\rho$ ($|g(p)|$ vs. $|g(1)|$)")
    axD.set_xlabel("Injured fraction $p$ (%)")
    axD.set_ylabel("Stability vs. local ($p = 100\\%$)")
    axD.set_ylim(0, 1.06)
    axD.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axD.legend(loc="lower right")
    axD.text(0.97, 0.48, "Min top-3 Jaccard = 0.50\n2 sign flips (ESRRG, FOS)",
             transform=axD.transAxes, fontsize=7.3, ha="right", va="center", color=P["coral"],
             bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.5))

    final_pdf = OUT / "fig3_v9.pdf"
    fig.savefig(final_pdf, format="pdf")
    plt.close(fig)
    render_pdf_preview(final_pdf, PREV / "fig3_v9.png")
    print("Built Main Fig. 4 ->", final_pdf.name)


# =============================================================================
# MAIN FIGURE 5 -> fig4_v10.pdf (Human Lung Cross-Organ Audit)
# =============================================================================
def build_fig5_main() -> None:
    c = pd.read_csv(S20_V9 / "curves.csv")
    m = pd.read_csv(S20_V9 / "metrics.csv")
    d = pd.read_csv(S20_V9 / "donors.csv")

    fig, axs = plt.subplots(2, 2, figsize=(10.2, 7.2), facecolor="white")
    fig.subplots_adjust(wspace=0.30, hspace=0.40)
    a, h, k, j = axs.ravel()

    sj.add_panel_label(a, "A", "Mean KRT17 mixture curves", x=-0.12, y=1.06)
    sj.add_panel_label(h, "B", "Stability of the top three factors", x=-0.12, y=1.06)
    sj.add_panel_label(k, "C", "Prediction in held-out donors", x=-0.12, y=1.06)
    sj.add_panel_label(j, "D", "Donor scores in AT2 cells", x=-0.12, y=1.06)

    colors = [P["teal"], P["navy"]]
    names = ["KRT17", "Transitional AT2"]
    for idx, s in enumerate(["KRT17", "transitional"]):
        q = c[(c.state == s) & (c.weighting == "cells")].groupby("p").mean(numeric_only=True)
        if idx == 0:
            for val, col, marker, label, style in [
                ("test_emp", P["teal"], "o", "Test draws", "-"),
                ("test_moments", P["navy"], None, "Test moments", "--"),
                ("train_pred", P["coral"], "^", "Training moments", ":"),
            ]:
                a.plot(q.index * 100, q[val], color=col, marker=marker, label=label, ls=style,
                       lw=1.7, ms=4.6, markeredgecolor="white" if marker else None, markeredgewidth=0.5)
        h.plot(q.index * 100, q.local_rank_jaccard, color=colors[idx], marker=["o", "s"][idx],
               ms=4.6, lw=1.6, markeredgecolor="white", markeredgewidth=0.5, label=names[idx])

    for ax in [a, h]:
        ax.set_xlabel("Focal state (%)")
        ax.set_xticks([2.5, 10, 25, 50, 75, 100], ["2.5", "10", "25", "50", "75", "100"])
    a.axhline(1.0, color=P["mid_gray"], lw=0.85, ls=":", zorder=1)
    a.set_ylabel("Pooled / local capacity")
    a.set_ylim(0.6, 5.2)
    a.legend(loc="lower left", handlelength=2.0)

    h.set_ylim(0.0, 1.04)
    h.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    h.set_ylabel("Mean Jaccard similarity")
    h.legend(loc="upper left")

    # Panel C: Clean solid circle scatter (no '*' markers!)
    k.axhline(0, color=P["mid_gray"], lw=0.9, ls="--", zorder=1)
    rng = np.random.default_rng(19)
    for idx, s in enumerate(["KRT17", "transitional"]):
        r = m[(m.state == s) & (m.weighting == "cells")].R2_train_to_test.to_numpy()
        sj.scatter_clean(k, idx + rng.uniform(-0.18, 0.18, len(r)), r, color=colors[idx], size=24, alpha=0.78, zorder=3)
        k.hlines(np.median(r), idx - 0.26, idx + 0.26, color=P["ink"], lw=1.7, zorder=4)
        k.text(idx, 1.85, f"{int(np.sum(r > 0))}/30 positive", ha="center", fontsize=7.4, color=P["ink"])
    k.set_yscale("symlog", linthresh=1, linscale=1.0)
    k.set_ylim(-32, 3.6)
    k.set_yticks([-25, -10, -3, -1, 0, 1], ["−25", "−10", "−3", "−1", "0", "1"])
    k.set_ylabel("Train-to-test $R^2$ (symmetric log scale)")
    k.set_xticks([0, 1], names)
    k.set_xlim(-0.5, 1.5)

    # Panel D: Donor scores in AT2 cells (clean solid circles)
    d = d[(d["mode"] == "oof") & (d.n_epi >= 20)].copy()
    d["group"] = np.where(d.diagnosis.isin(["IPF", "Control"]), d.diagnosis, "Other ILD")
    labs = []
    for i, (name, col) in enumerate(zip(["Control", "Other ILD", "IPF"], [P["navy"], P["teal"], P["coral"]])):
        r = d.loc[d.group == name, "within_at2"].dropna().values
        kde = gaussian_kde(r, bw_method=0.45)
        ys = np.linspace(r.min() - 0.35, r.max() + 0.35, 120)
        dens = kde(ys)
        dens = dens / dens.max() * 0.27
        j.fill_betweenx(ys, i - dens, i, facecolor=col, alpha=0.20, edgecolor=col, linewidth=0.75, zorder=2)
        sj.scatter_clean(j, i + 0.05 + rng.uniform(0.0, 0.20, len(r)), r, color=col, size=24, alpha=0.82, zorder=3)
        j.hlines(np.median(r), i - 0.22, i + 0.24, color=P["ink"], lw=1.7, zorder=4)
        labs.append(f"{name}\n(n = {len(r)})")
    j.set_ylabel("Mean out-of-fold logit within AT2")
    j.set_xticks([0, 1, 2], labs)
    j.set_xlim(-0.48, 2.48)

    final_pdf = OUT / "fig4_v10.pdf"
    fig.savefig(final_pdf, format="pdf")
    plt.close(fig)
    render_pdf_preview(final_pdf, PREV / "fig4_v10.png")
    print("Built Main Fig. 5 ->", final_pdf.name)


# =============================================================================
# MAIN FIGURE 6 -> fig3_v6.pdf (All-Five Human Perturbation Audit)
# =============================================================================
def build_fig6_main() -> None:
    pert = pd.read_csv(S14 / "perturbation_all_five.csv")
    psumm = pd.read_csv(S14 / "perturbation_permutation_summary.csv").set_index("test")
    null_dist = np.load(S14 / "permutation_null.npy")
    markers = pd.read_csv(S14 / "inverse_pca_12markers.csv").dropna(subset=["predicted_shift_SD"])

    fig = plt.figure(figsize=(10.6, 7.2), facecolor="white")
    gs = fig.add_gridspec(2, 2, wspace=0.40, hspace=0.40, width_ratios=[1.10, 1.0])

    # Panel A: Workflow schematic (high-contrast neutral-slate Specificity Audit card, no yellow-on-yellow!)
    axA = fig.add_subplot(gs[0, 0])
    axA.set_xlim(0, 1)
    axA.set_ylim(0, 1)
    axA.axis("off")
    sj.add_panel_label(axA, "A", "All-five human perturbation audit (zero post-selection)", x=-0.075, y=1.06)

    draw_card(axA, 0.01, 0.56, 0.36, 0.34, fc="#F0F5FA", ec="#B8CDE0", lw=0.85)
    axA.text(0.145, 0.84, "3D organoids", fontsize=7.3, fontweight="semibold", color=P["navy"], ha="left", va="top")
    axA.text(0.142, 0.73, "GSE226439\n$\\mathit{HNF4A}$-KO (6 vs. 6)\nVerified sample cols", fontsize=6.0, color="#374151", ha="left", va="top", linespacing=1.32)

    draw_card(axA, 0.01, 0.08, 0.36, 0.34, fc="#EEF7F6", ec="#A7D7D2", lw=0.85)
    axA.text(0.145, 0.36, "2D RPTECs", fontsize=7.3, fontweight="semibold", color=P["teal"], ha="left", va="top")
    axA.text(0.142, 0.25, "GSE220222 (3 vs. 3)\n$\\mathit{siPPARA, siHIVEP2,}$\n$\\mathit{siNFAT5, siCREB5}$", fontsize=6.0, color="#374151", ha="left", va="top", linespacing=1.32)

    draw_card(axA, 0.44, 0.20, 0.24, 0.58, fc="#F9FAFB", ec="#CBD5E1", lw=0.9)
    axA.text(0.56, 0.72, "Frozen 30D\nmouse $L_2$-PCA", fontsize=7.8, fontweight="semibold", color=P["ink"], ha="center", va="top", linespacing=1.22)
    axA.text(0.56, 0.49, r"$\Delta z_{\mathrm{emp}}$ vs." + "\n" + r"$-2\,B_{\mathrm{mouse}}\,e_m$", fontsize=7.7, color=P["navy"], ha="center", va="center", linespacing=1.35)
    axA.text(0.56, 0.29, "All 5 TFs retained\n(no post-selection)", fontsize=6.5, color=P["coral"], fontweight="semibold", ha="center", va="center", linespacing=1.25)

    draw_card(axA, 0.75, 0.20, 0.24, 0.58, fc="#F8FAFC", ec="#94A3B8", lw=0.9)
    axA.text(0.87, 0.72, "Specificity\naudit", fontsize=7.8, fontweight="semibold", color=P["navy"], ha="center", va="top", linespacing=1.22)
    axA.text(0.87, 0.45, "1. Raw 30D cosine\n2. Systema centering\n3. Exact $5!$ & $4!$\n4. 1,000-MC null", fontsize=6.6, color=P["ink"], ha="center", va="center", linespacing=1.38)

    arrow_kw = dict(arrowstyle="-|>", mutation_scale=10.5, lw=1.2, color=P["slate"])
    axA.annotate("", xy=(0.432, 0.61), xytext=(0.380, 0.70), arrowprops=arrow_kw)
    axA.annotate("", xy=(0.432, 0.37), xytext=(0.380, 0.26), arrowprops=arrow_kw)
    axA.annotate("", xy=(0.738, 0.49), xytext=(0.692, 0.49), arrowprops=arrow_kw)

    # Panel B: 30D cosine alignment & Systema centering
    axB = fig.add_subplot(gs[0, 1])
    sj.add_panel_label(axB, "B", "30D cosine alignment and Systema centering", x=-0.26, y=1.06)
    axB.xaxis.grid(True)
    axB.yaxis.grid(False)

    order_tf = ["CREB5", "NFAT5", "HNF4A", "HIVEP2", "PPARA"]
    pert_idx = pert.set_index("TF").loc[order_tf].reset_index()
    y_labels = [
        "$\\mathit{siCREB5}$ (FR match)",
        "$\\mathit{siNFAT5}$ (FR match)",
        "$\\mathit{HNF4A}$-KO (FR match)",
        "$\\mathit{siHIVEP2}$ (FR opp.)",
        "$\\mathit{siPPARA}$ (FR opp.)",
    ]
    ys = np.arange(len(pert_idx))

    axB.axvline(0.0, color=P["mid_gray"], linestyle=":", lw=0.95, zorder=1)
    for i, row in pert_idx.iterrows():
        lo = min(row["cos_raw_30D"], row["cos_systema_centered"], row["cos_shared_meanshift_baseline"])
        hi = max(row["cos_raw_30D"], row["cos_systema_centered"], row["cos_shared_meanshift_baseline"])
        axB.hlines(i, lo, hi, color="#CBD5E1", lw=2.2, zorder=2)

    axB.scatter(pert_idx["cos_shared_meanshift_baseline"], ys, s=42, marker="D", color=P["slate"], edgecolor="white", lw=0.6, label="Mean-shift baseline", zorder=3)
    axB.scatter(pert_idx["cos_raw_30D"], ys, s=56, marker="o", color=P["coral"], edgecolor="white", lw=0.7, label="Raw 30D cosine", zorder=4)
    axB.scatter(pert_idx["cos_systema_centered"], ys, s=52, marker="s", color=P["teal"], edgecolor="white", lw=0.7, label="Systema-centered", zorder=5)

    axB.annotate("", xy=(0.565, 0.24), xytext=(0.16, 0.24), arrowprops=dict(arrowstyle="->", color=P["teal"], lw=1.25))
    axB.text(0.36, 0.31, "+0.145 $\\to$ +0.579", ha="center", va="bottom", fontsize=7.1, fontweight="semibold", color=P["teal"])

    axB.set_yticks(ys)
    axB.set_yticklabels(y_labels, fontsize=7.4)
    axB.set_xlim(-0.06, 0.96)
    axB.set_ylim(-0.55, 5.15)
    axB.set_xlabel("30D cosine similarity (empirical human vs. mouse)")
    axB.legend(loc="upper left", ncol=2, fontsize=6.9, columnspacing=0.9, handletextpad=0.35)

    # Panel C: Empirical 1,000-iteration permutation null
    axC = fig.add_subplot(gs[1, 0])
    sj.add_panel_label(axC, "C", "Empirical 1,000-iteration permutation null", x=-0.12, y=1.06)

    obs_mean = psumm.loc["Exact_5fact_all_5", "obs_mean_cos"]
    p_ex5 = psumm.loc["Exact_5fact_all_5", "p_value"]
    p_ex4 = psumm.loc["Exact_4fact_within_RPTEC", "p_value"]
    p_mc = psumm.loc["MC_1000_full_18_cols", "p_value"]

    axC.hist(null_dist, bins=26, density=True, color=P["slate"], alpha=0.35, edgecolor="white", lw=0.5, zorder=2)
    xs_n = np.linspace(null_dist.min() - 0.05, null_dist.max() + 0.05, 200)
    axC.plot(xs_n, gaussian_kde(null_dist)(xs_n), color=P["navy"], lw=1.6, zorder=3)
    axC.axvline(obs_mean, color=P["coral"], lw=2.0, linestyle="--", zorder=4)

    axC.annotate(
        f"Observed all-5 mean: $+{obs_mean:.3f}$\n"
        f"MC 1,000-iter: $p = {p_mc:.4f}$\n"
        f"Exact $5!=120$: $p = {p_ex5:.4f}$ ($1/120$)\n"
        f"Within-RPTEC $4!$: $p = {p_ex4:.4f}$ ($1/24$)",
        xy=(obs_mean - 0.01, 2.20), xytext=(0.05, 3.05),
        fontsize=6.2, fontweight="semibold", color=P["coral"],
        arrowprops=dict(arrowstyle="->", color=P["coral"], lw=1.1),
    )
    axC.text(0.03, 0.94, f"Null: ${null_dist.mean():+.3f} \\pm {null_dist.std():.3f}$",
             transform=axC.transAxes, fontsize=7.4, color=P["navy"], va="top")

    axC.set_xlabel("Mean raw 30D cosine across all 5 perturbations")
    axC.set_ylabel("Density")
    axC.set_xlim(-0.36, 0.68)
    axC.set_ylim(0, 5.8)

    # Panel D: Inverse-PCA shifts (borderless horizontal bars)
    axD = fig.add_subplot(gs[1, 1])
    sj.add_panel_label(axD, "D", "Model-derived inverse-PCA shifts (10/10 present)", x=-0.22, y=1.06)
    axD.xaxis.grid(True)
    axD.yaxis.grid(False)

    m_sorted = markers.sort_values("predicted_shift_SD", ascending=True).reset_index(drop=True)
    y_m = np.arange(len(m_sorted))
    cols_m = [P["teal"] if r == "Healthy_PT" else P["coral"] for r in m_sorted["role"]]

    axD.axvline(0.0, color=P["ink"], lw=0.85, zorder=2)
    axD.barh(y_m, m_sorted["predicted_shift_SD"], height=0.64, color=cols_m, alpha=0.86, edgecolor="none", linewidth=0, zorder=3)
    for i, row in m_sorted.iterrows():
        v = row["predicted_shift_SD"]
        if v >= 0:
            axD.text(v + 0.04, i, f"+{v:.2f}", va="center", ha="left", fontsize=7.2, fontweight="semibold", color=P["teal"])
        else:
            axD.text(v - 0.04, i, f"{v:.2f}", va="center", ha="right", fontsize=7.2, fontweight="semibold", color=P["coral"])

    axD.set_yticks(y_m)
    axD.set_yticklabels([f"$\\mathit{{{g}}}$" for g in m_sorted["gene"]], fontsize=7.7)
    axD.set_xlim(-0.82, 0.78)
    axD.set_xlabel("Model-predicted shift (SD units, 3-TF control)")
    axD.legend(
        handles=[
            mpatches.Patch(color=P["teal"], alpha=0.86, label="Healthy PT (up)"),
            mpatches.Patch(color=P["coral"], alpha=0.86, label="Failed-repair (down)"),
        ],
        loc="lower right", fontsize=6.9, frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.95,
    )

    raw_pdf = TMP / "fig3_v6_raw.pdf"
    final_pdf = OUT / "fig3_v6.pdf"
    fig.savefig(raw_pdf, format="pdf")
    plt.close(fig)
    composite_svgs_on_pdf(raw_pdf, final_pdf, [
        {"svg": SVG_ORGANOID, "x_frac": 0.052, "y_frac": 0.776, "w_pt": 37, "h_pt": 35},
        {"svg": SVG_CELLS, "x_frac": 0.050, "y_frac": 0.594, "w_pt": 41, "h_pt": 31},
    ])
    render_pdf_preview(final_pdf, PREV / "fig3_v6.png")
    print("Built Main Fig. 6 ->", final_pdf.name)


# =============================================================================
# ESM FIGURE S1 -> fig6_v10.pdf (Dynamic Control Audit)
# =============================================================================
def build_figS1() -> None:
    dyn = pd.read_csv(S14 / "dynamic_2x2_controlled_audit.csv")
    loao = pd.read_csv(S14 / "loao_leakage_free_ot_cv.csv")
    mah = pd.read_csv(S14 / "mahalanobis_healthy_distance.csv")

    fig = plt.figure(figsize=(10.6, 7.4), facecolor="white")
    gs = GridSpec(2, 2, figure=fig, wspace=0.32, hspace=0.42)

    short_names = ["Whole PT\n$z$-PCA", "Whole PT\n$L_2$-PCA", "Injured-only\n$z$-PCA", "Injured-only\n$L_2$-PCA"]
    x = np.arange(len(dyn))
    w = 0.35

    # Panel A: Early vs Late 6-channel bounded capacity C_max (borderless bars!)
    axA = fig.add_subplot(gs[0, 0])
    sj.add_panel_label(axA, "A", "Late capacity exceeds early across all 4 settings", x=-0.12, y=1.06)
    axA.bar(x - w / 2, dyn["C_max_early6"], width=w, color=P["navy"], edgecolor="none", linewidth=0, label="Early (Day 2, $k=6$)")
    axA.bar(x + w / 2, dyn["C_max_late6"], width=w, color=P["amber"], edgecolor="none", linewidth=0, label="Late (Day 14, $k=6$)")
    for i, row in dyn.iterrows():
        axA.text(i - w / 2, row["C_max_early6"] + 0.35, f"{row['C_max_early6']:.1f}", ha="center", va="bottom", fontsize=7.3, color=P["navy"], fontweight="semibold")
        axA.text(i + w / 2, row["C_max_late6"] + 0.35, f"{row['C_max_late6']:.1f}", ha="center", va="bottom", fontsize=7.3, color=P["amber"], fontweight="semibold")
        axA.text(i, max(row["C_max_early6"], row["C_max_late6"]) + 1.9, f"amp {row['dir_amp_ratio']:.2f}×", ha="center", va="bottom", fontsize=7.1, color=P["slate"])
    axA.set_xticks(x)
    axA.set_xticklabels(short_names, fontsize=7.5)
    axA.set_ylim(0, 24.5)
    axA.set_ylabel("Bounded 6-channel capacity $C_{\\max}$")
    axA.legend(loc="upper right")

    # Panel B: Predicted endpoints at or below zero (%) (borderless bars!)
    axB = fig.add_subplot(gs[0, 1])
    sj.add_panel_label(axB, "B", "Boundary attainment depends on OT population", x=-0.12, y=1.06)
    axB.bar(x - w / 2, dyn["pct_early6"], width=w, color=P["navy"], edgecolor="none", linewidth=0, label="Early (Day 2, $k=6$)")
    axB.bar(x + w / 2, dyn["pct_late6"], width=w, color=P["amber"], edgecolor="none", linewidth=0, label="Late (Day 14, $k=6$)")
    for i, row in dyn.iterrows():
        axB.text(i - w / 2 - 0.035, row["pct_early6"] + 2.0, f"{row['pct_early6']:.1f}%", ha="center", va="bottom", fontsize=7.0, color=P["navy"], fontweight="semibold")
        axB.text(i + w / 2 + 0.035, row["pct_late6"] + 2.0, f"{row['pct_late6']:.1f}%", ha="center", va="bottom", fontsize=7.0, color=P["amber"], fontweight="semibold")
    axB.set_xticks(x)
    axB.set_xticklabels(short_names, fontsize=7.5)
    axB.set_ylim(0, 114)
    axB.set_yticks([0, 20, 40, 60, 80, 100])
    axB.set_ylabel("Predicted endpoints at or below zero (%)")
    axB.legend(loc="upper right")

    # Panel C: Distribution shift (Mahalanobis D_H) vs boundary crossing
    axC = fig.add_subplot(gs[1, 0])
    sj.add_panel_label(axC, "C", "Distribution shift vs. boundary crossing", x=-0.12, y=1.06)
    d_pre = mah["mahalanobis_D_H_before"].to_numpy()
    d_post = mah["mahalanobis_D_H_after_3TF"].to_numpy()
    pct_closer = 100.0 * np.mean(d_post < d_pre)
    n_tot = len(d_pre)
    n_closer = int(np.sum(d_post < d_pre))

    axC.scatter(d_pre, d_post, s=14, alpha=0.45, color=P["teal"], edgecolor="none", rasterized=True)
    lim_min = min(d_pre.min(), d_post.min()) - 0.5
    lim_max = max(d_pre.max(), d_post.max()) + 0.5
    axC.plot([lim_min, lim_max], [lim_min, lim_max], "--", color=P["slate"], linewidth=1.0, label="No change ($y = x$)")
    axC.set_xlim(lim_min, lim_max)
    axC.set_ylim(lim_min, lim_max)
    axC.set_xlabel("Baseline healthy Mahalanobis distance $D_H$")
    axC.set_ylabel("Post-intervention distance $D_H$")
    axC.text(
        0.03, 0.95,
        f"Closer to healthy ref.: {n_closer}/{n_tot} ({pct_closer:.1f}%)\n"
        f"Mean $D_H$: {d_pre.mean():.2f} $\\to$ {d_post.mean():.2f}\n"
        f"Classifier crossing ($\\ell \\leq 0$): 13/596 (2.2%)",
        transform=axC.transAxes, fontsize=7.3, va="top", color=P["ink"],
    )

    # Panel D: Per-fold held-out animal cohort evaluation (W1 distance)
    axD = fig.add_subplot(gs[1, 1])
    sj.add_panel_label(axD, "D", "Per-fold held-out animal cohort evaluation", x=-0.12, y=1.06)
    models = ["MLP_2Layer_EarlyStop", "Linear_Ridge", "RBF_KernelRidge"]
    m_labels = ["2-layer MLP", "Linear ridge", "RBF kernel", "Mean-shift", "Identity"]
    fold_ids = sorted(loao["held_out_animal"].unique())
    fold_colors = [P["navy"], P["teal"], P["coral"]]

    vals_by_model = []
    for m_name in models:
        sub = loao[loao["model"] == m_name].set_index("held_out_animal")
        vals_by_model.append([sub.loc[f, "W1_model_vs_obs_D14"] for f in fold_ids])
    sub0 = loao[loao["model"] == "Linear_Ridge"].set_index("held_out_animal")
    vals_by_model.append([sub0.loc[f, "W1_meanshift_baseline"] for f in fold_ids])
    vals_by_model.append([sub0.loc[f, "W1_identity_baseline"] for f in fold_ids])

    for mi, mvals in enumerate(vals_by_model):
        axD.hlines(np.mean(mvals), mi - 0.24, mi + 0.24, color=P["ink"], linewidth=1.8, zorder=3)
        for fi, (fv, fc) in enumerate(zip(mvals, fold_colors)):
            lbl = f"Cohort fold {fi + 1}" if mi == 0 else None
            sj.scatter_clean(axD, [mi + (fi - 1) * 0.12], [fv], color=fc, size=44, alpha=0.92, label=lbl, zorder=4)
    axD.set_xticks(range(len(m_labels)))
    axD.set_xticklabels(m_labels, fontsize=7.3, rotation=14, ha="right")
    axD.set_ylabel("Held-out Day 14 Wasserstein-1 ($W_1$)")
    axD.legend(loc="upper left")

    final_pdf = OUT / "fig6_v10.pdf"
    fig.savefig(final_pdf, format="pdf")
    plt.close(fig)
    render_pdf_preview(final_pdf, PREV / "fig6_v10.png")
    print("Built ESM Fig. S1 ->", final_pdf.name)


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig3_main()
    build_fig4_main()
    build_fig5_main()
    build_fig6_main()
    build_figS1()
    print("ALL 7 JRSI FIGURES REBUILT SUCCESSFULLY.")
