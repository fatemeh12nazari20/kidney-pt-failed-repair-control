import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from scipy.stats import gaussian_kde
from weasyprint import HTML
from pypdf import PdfReader, PdfWriter, Transformation

# =============================================================================
# GLOBAL CELL SYSTEMS / NATURE PUBLICATION STYLE (v6)
# =============================================================================
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.5,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "axes.labelcolor": "#1F2937",
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "xtick.color": "#374151",
    "ytick.color": "#374151",
    "axes.edgecolor": "#4B5563",
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "legend.frameon": False,
    "legend.fontsize": 7.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.14,
})

BASE = "/working_dir/c_1be09d304b4dc1c3/artifacts/file_generation/ttl=63d"
DATA = os.path.join(BASE, "intermediate", "s14_18_clean")
OUT  = os.path.join(BASE, "output")
TMP  = os.path.join(BASE, "intermediate", "v6_figs_tmp")
os.makedirs(TMP, exist_ok=True)

ICON_DIR_1 = os.path.join(BASE, "intermediate", "icons_audit",
                          "ادامه عکس موش ارگانید و کلیه سری۲",
                          "ادامه عکس موش ارگانید و کلیه سری۲")
ICON_DIR_2 = os.path.join(BASE, "intermediate", "icons_audit",
                          "سل سری ۲", "سل سری ۲")

SVG_MOUSE    = os.path.join(ICON_DIR_1, "mouse-gray.svg")
SVG_KIDNEY   = os.path.join(ICON_DIR_1, "kidney-2.svg")
SVG_ORGANOID = os.path.join(ICON_DIR_1, "organoid.svg")
SVG_CELLS    = os.path.join(ICON_DIR_2, "cells_side_view.svg")

NAVY    = "#1D3557"
TEAL    = "#0F766E"
TEAL_LT = "#2A9D8F"
BLUE    = "#3B82F6"
SLATE   = "#64748B"
SLATE_L = "#94A3B8"
CORAL   = "#C0392B"
CORAL_L = "#E76F51"
AMBER   = "#D97706"
CHARCOAL= "#111827"
GRID_C  = "#E5E7EB"
CARD_BG = "#F8FAFC"
CARD_BD = "#CBD5E1"


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#4B5563")
    ax.spines["bottom"].set_color("#4B5563")
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.55, color=GRID_C, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)


def add_panel_label(ax, letter, x=-0.12, y=1.08):
    ax.text(x, y, letter, transform=ax.transAxes,
            fontsize=13.5, fontweight="bold", color=CHARCOAL,
            va="top", ha="left")


def draw_card(ax, x, y, w, h, fc=CARD_BG, ec=CARD_BD, lw=0.85, rad=0.03, zorder=2):
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle=f"round,pad=0.012,rounding_size={rad}",
                         facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    ax.add_patch(box)
    return box


def composite_svgs_on_pdf(base_pdf_path, out_pdf_path, placements):
    base_reader = PdfReader(base_pdf_path)
    page = base_reader.pages[0]
    pw = float(page.mediabox.width)
    ph = float(page.mediabox.height)
    writer = PdfWriter(clone_from=base_pdf_path)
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
        icon_pdf = os.path.join(TMP, f"icon_tmp_{idx}.pdf")
        HTML(string=html_str).write_pdf(icon_pdf)
        icon_page = PdfReader(icon_pdf).pages[0]
        target_page.merge_transformed_page(icon_page, Transformation().translate(p["x_frac"] * pw, p["y_frac"] * ph))
    with open(out_pdf_path, "wb") as f:
        writer.write(f)


def build_fig1():
    donors = pd.read_csv(os.path.join(DATA, "donor_level_results.csv"))
    dstats = pd.read_csv(os.path.join(DATA, "donor_stats_verified.csv")).set_index("comparison")
    animals = pd.read_csv(os.path.join(DATA, "animal_level_results.csv"))

    fig = plt.figure(figsize=(11.6, 7.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, wspace=0.40, hspace=0.38,
                          width_ratios=[1.12, 1.0], height_ratios=[1.0, 1.04])

    axA = fig.add_subplot(gs[0, 0])
    axA.set_xlim(0, 1); axA.set_ylim(0, 1); axA.axis("off")
    add_panel_label(axA, "A", x=-0.04, y=1.07)
    axA.set_title("Target-Cohort-Independent Cross-Species Scoring", loc="left", pad=8, color=CHARCOAL)

    draw_card(axA, 0.01, 0.56, 0.34, 0.34, fc="#EFF6FF", ec="#93C5FD", lw=0.9)
    axA.text(0.155, 0.84, "Mouse IRI", fontsize=8.4, fontweight="bold", color=NAVY, ha="left", va="top")
    axA.text(0.155, 0.74, "GSE139107\n50,175 PT nuclei\n3 mice/timepoint", fontsize=6.8, color="#334155", ha="left", va="top", linespacing=1.3)

    draw_card(axA, 0.01, 0.08, 0.34, 0.34, fc="#F0FDFA", ec="#5EEAD4", lw=0.9)
    axA.text(0.155, 0.36, "Human KPMP", fontsize=8.4, fontweight="bold", color=TEAL, ha="left", va="top")
    axA.text(0.155, 0.26, "79 kidney donors\n87,599 PT nuclei\nOut-of-sample", fontsize=6.8, color="#334155", ha="left", va="top", linespacing=1.3)

    draw_card(axA, 0.43, 0.16, 0.27, 0.66, fc="#F8FAFC", ec="#94A3B8", lw=0.95)
    axA.text(0.565, 0.77, "Frozen Mouse\n$L_2$-PCA Space", fontsize=8.2, fontweight="bold", color=CHARCOAL, ha="center", va="top", linespacing=1.2)
    axA.text(0.565, 0.58, "799 shared symbols\n18 conserved TFs", fontsize=6.9, color="#475569", ha="center", va="top", linespacing=1.3)
    axA.text(0.565, 0.40, r"$\hat{x}_i = \frac{x_i}{\|x_i\|_2 + 10^{-8}} \in S^{798}$", fontsize=7.6, color=NAVY, ha="center", va="center")
    axA.text(0.565, 0.24, "Frozen $(\\mu_{\\mathrm{ref}}, V_{30})$\nZero target stats", fontsize=6.8, color=TEAL, fontweight="bold", ha="center", va="center", linespacing=1.25)

    draw_card(axA, 0.77, 0.24, 0.22, 0.50, fc="#FEF2F2", ec="#FCA5A5", lw=0.95)
    axA.text(0.88, 0.69, "Failed-Repair\nLogit Score", fontsize=8.1, fontweight="bold", color=CORAL, ha="center", va="top", linespacing=1.2)
    axA.text(0.88, 0.48, r"$\ell(z) = w^\top z + b$", fontsize=8.5, color=CHARCOAL, ha="center", va="center")
    axA.text(0.88, 0.33, "Balanced $L_2$-logistic\nControl vs. NewPT2", fontsize=6.6, color="#475569", ha="center", va="center", linespacing=1.25)

    arrow_kw = dict(arrowstyle="-|>", mutation_scale=11, lw=1.3, color="#475569")
    axA.annotate("", xy=(0.418, 0.64), xytext=(0.362, 0.72), arrowprops=arrow_kw)
    axA.annotate("", xy=(0.418, 0.34), xytext=(0.362, 0.26), arrowprops=arrow_kw)
    axA.annotate("", xy=(0.758, 0.49), xytext=(0.712, 0.49), arrowprops=arrow_kw)

    axB = fig.add_subplot(gs[0, 1])
    style_ax(axB, grid_axis="x")
    add_panel_label(axB, "B", x=-0.20, y=1.07)
    axB.set_title("Human KPMP Out-of-Sample Discrimination", loc="left", pad=8, color=CHARCOAL)

    aki_p90 = dstats.loc["AKI_vs_StrictHealthy_n11_p90_fr_logit"]
    ckd_p90 = dstats.loc["CKD_vs_StrictHealthy_n11_p90_fr_logit"]
    labels_b = [
        "AKI Donor P90\nvs. Strict Healthy",
        "CKD Donor P90\nvs. Strict Healthy",
        "aPT (28,396)\nvs. Non-aPT",
        "aPT (28,396)\nvs. Diff. PT-S1/S2/S3",
    ]
    vals_b = [aki_p90["ROC_AUC"], ckd_p90["ROC_AUC"], 0.8751, 0.9070]
    cis_b  = [(aki_p90["boot_ci_low_95"], aki_p90["boot_ci_high_95"]),
              (ckd_p90["boot_ci_low_95"], ckd_p90["boot_ci_high_95"]),
              None, None]
    cols_b = [AMBER, CORAL, TEAL_LT, NAVY]
    y_pos = np.arange(len(labels_b))

    axB.axvline(0.5, color=SLATE_L, linestyle=":", linewidth=1.0, zorder=1)
    axB.text(0.506, -0.45, "Chance (0.50)", fontsize=6.9, color=SLATE, va="bottom")

    for i, (val, ci, col) in enumerate(zip(vals_b, cis_b, cols_b)):
        axB.hlines(i, 0.5, val, color=col, linewidth=3.0, alpha=0.82, zorder=2)
        if ci is not None:
            axB.errorbar(val, i, xerr=[[val - ci[0]], [ci[1] - val]], fmt="none",
                         ecolor=CHARCOAL, elinewidth=1.1, capsize=3.0, zorder=4)
        axB.scatter(val, i, s=66, color=col, edgecolor="white", linewidth=1.0, zorder=5)
        txt_x = (ci[1] + 0.012) if ci is not None else (val + 0.014)
        axB.text(txt_x, i, f"{val:.3f}", va="center", ha="left", fontsize=8.2, fontweight="bold", color=CHARCOAL)

    axB.set_yticks(y_pos); axB.set_yticklabels(labels_b, fontsize=7.5)
    axB.set_xlim(0.47, 1.07); axB.set_ylim(-0.55, 3.55)
    axB.set_xlabel("Out-of-Sample ROC-AUC (95% Donor Bootstrap CI)")

    axC = fig.add_subplot(gs[1, 0])
    style_ax(axC, grid_axis="y")
    add_panel_label(axC, "C", x=-0.12, y=1.07)
    axC.set_title("Verified 79-Donor Mean FR Logit by Clinical Stratum", loc="left", pad=8, color=CHARCOAL)

    def map_stratum(c):
        if c == "Healthy_Reference": return "Strict Healthy\n(n=11)"
        elif c.startswith("Subclinical"): return "Subclinical Ref.\n(n=13)"
        elif c == "AKI": return "AKI\n(n=16)"
        else: return "CKD\n(n=39)"

    donors["stratum"] = donors["cohort"].map(map_stratum)
    order_c = ["Strict Healthy\n(n=11)", "Subclinical Ref.\n(n=13)", "AKI\n(n=16)", "CKD\n(n=39)"]
    pal_c = [TEAL, SLATE, AMBER, CORAL]

    rng = np.random.default_rng(42)
    for idx, (st, col) in enumerate(zip(order_c, pal_c)):
        vals = donors.loc[donors["stratum"] == st, "mean_fr_logit"].values
        kde = gaussian_kde(vals, bw_method=0.45)
        ys = np.linspace(vals.min() - 0.3, vals.max() + 0.3, 120)
        dens = kde(ys); dens = dens / dens.max() * 0.28
        axC.fill_betweenx(ys, idx - dens, idx, facecolor=col, alpha=0.22, edgecolor=col, linewidth=0.8, zorder=2)
        xs = idx + 0.05 + rng.uniform(0.0, 0.20, size=len(vals))
        axC.scatter(xs, vals, s=18, color=col, alpha=0.82, edgecolor="white", linewidth=0.4, zorder=3)
        axC.hlines(np.median(vals), idx - 0.22, idx + 0.24, color=CHARCOAL, linewidth=1.8, zorder=4)

    y_top = donors["mean_fr_logit"].max()
    b1 = y_top + 0.35
    axC.plot([0, 0, 2, 2], [b1 - 0.12, b1, b1, b1 - 0.12], color="#374151", lw=0.85)
    axC.text(1.0, b1 + 0.08, r"$\mathrm{AUC}=0.807,\ p=0.0083$", ha="center", va="bottom", fontsize=7.3, color=CHARCOAL)
    b2 = y_top + 1.05
    axC.plot([0, 0, 3, 3], [b2 - 0.12, b2, b2, b2 - 0.12], color="#374151", lw=0.85)
    axC.text(1.5, b2 + 0.08, r"$\mathrm{AUC}=0.776,\ p=0.0057$", ha="center", va="bottom", fontsize=7.3, color=CHARCOAL)

    axC.set_xticks(range(len(order_c))); axC.set_xticklabels(order_c, fontsize=7.5)
    axC.set_xlim(-0.45, 3.50); axC.set_ylim(donors["mean_fr_logit"].min() - 0.45, b2 + 0.65)
    axC.set_ylabel("Donor Mean FR Logit $\\ell(z)$")

    axD = fig.add_subplot(gs[1, 1])
    style_ax(axD, grid_axis="y")
    add_panel_label(axD, "D", x=-0.20, y=1.07)
    axD.set_title("Mouse GSE139107 Biological Animals (n=3 Mice)", loc="left", pad=8, color=CHARCOAL)

    rows_an = []
    for (grp, aid), g in animals.groupby(["group", "animal_id"]):
        rows_an.append({
            "group": grp, "animal_id": aid,
            "mean_logit_L2": np.average(g["mean_logit_L2"], weights=g["n_cells"]),
            "mean_logit_z":  np.average(g["mean_logit_z"],  weights=g["n_cells"]),
        })
    an_agg = pd.DataFrame(rows_an)
    d2 = an_agg[an_agg["group"] == "2days_Injured"]
    d14 = an_agg[an_agg["group"] == "14days_NewPT2"]

    for xpos, vals, col, mk in [
        (0.0, d2["mean_logit_L2"].values, TEAL_LT, "o"),
        (1.0, d14["mean_logit_L2"].values, TEAL, "o"),
        (2.3, d2["mean_logit_z"].values, CORAL_L, "s"),
        (3.3, d14["mean_logit_z"].values, CORAL, "s"),
    ]:
        xs = xpos + np.linspace(-0.12, 0.12, len(vals))
        axD.bar(xpos, vals.mean(), width=0.52, color=col, alpha=0.22, edgecolor=col, linewidth=1.0, zorder=2)
        axD.errorbar(xpos, vals.mean(), yerr=vals.std(), fmt="none", ecolor=CHARCOAL, elinewidth=1.1, capsize=3.5, zorder=3)
        axD.scatter(xs, vals, s=44, marker=mk, color=col, edgecolor="white", linewidth=0.7, zorder=4)

    axD.axvline(1.65, color="#CBD5E1", linestyle="--", linewidth=0.9, zorder=1)
    axD.text(0.5, 23.6, "$L_2$-PCA Space\n(Zero overlap)", ha="center", va="top", fontsize=7.5, fontweight="bold", color=TEAL)
    axD.text(2.8, 23.6, "$z$-PCA Space\n(Zero overlap)", ha="center", va="top", fontsize=7.5, fontweight="bold", color=CORAL)

    axD.set_xticks([0.0, 1.0, 2.3, 3.3])
    axD.set_xticklabels(["Day 2\nInjured\n(3 mice)", "Day 14\nNewPT2\n(3 mice)", "Day 2\nInjured\n(3 mice)", "Day 14\nNewPT2\n(3 mice)"], fontsize=7.4)
    axD.set_ylim(0, 25.0); axD.set_xlim(-0.55, 3.85)
    axD.set_ylabel("Animal Mean FR Logit $\\ell(z)$")

    raw_pdf = os.path.join(TMP, "fig1_v6_raw.pdf")
    final_pdf = os.path.join(OUT, "fig1_v6.pdf")
    fig.savefig(raw_pdf, dpi=300); plt.close(fig)
    composite_svgs_on_pdf(raw_pdf, final_pdf, [
        {"svg": SVG_MOUSE,  "x_frac": 0.054, "y_frac": 0.778, "w_pt": 44, "h_pt": 34},
        {"svg": SVG_KIDNEY, "x_frac": 0.058, "y_frac": 0.592, "w_pt": 36, "h_pt": 38},
    ])
    print("Saved", final_pdf)


def build_fig2():
    comp = pd.read_csv(os.path.join(DATA, "composition_analytical_vs_empirical.csv"))
    ood  = pd.read_csv(os.path.join(DATA, "out_of_donor_analytical_generalization.csv"))

    fig = plt.figure(figsize=(11.4, 7.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, wspace=0.26, hspace=0.38)

    axA = fig.add_subplot(gs[0, 0])
    axA.set_xlim(0, 1); axA.set_ylim(0, 1); axA.axis("off")
    add_panel_label(axA, "A", x=-0.06, y=1.07)
    axA.set_title("Closed-Form Mixture-Covariance Law", loc="left", pad=8, color=CHARCOAL)

    draw_card(axA, 0.02, 0.76, 0.27, 0.16, fc="#F0FDFA", ec="#5EEAD4", lw=0.9)
    axA.text(0.155, 0.875, "Healthy Pool ($1-p$)", fontsize=7.5, fontweight="bold", color=TEAL, ha="center", va="center")
    axA.text(0.155, 0.798, r"Moments $(\mu_H, \Sigma_H)$", fontsize=7.1, color="#334155", ha="center", va="center")

    draw_card(axA, 0.36, 0.76, 0.27, 0.16, fc="#FEF2F2", ec="#FCA5A5", lw=0.9)
    axA.text(0.495, 0.875, "Injured Pool ($p$)", fontsize=7.5, fontweight="bold", color=CORAL, ha="center", va="center")
    axA.text(0.495, 0.798, r"Moments $(\mu_I, \Sigma_I)$", fontsize=7.1, color="#334155", ha="center", va="center")

    draw_card(axA, 0.70, 0.76, 0.28, 0.16, fc="#EFF6FF", ec="#93C5FD", lw=0.9)
    axA.text(0.84, 0.875, "Between-State Shift", fontsize=7.5, fontweight="bold", color=NAVY, ha="center", va="center")
    axA.text(0.84, 0.798, r"$\Delta\mu = \mu_I - \mu_H$", fontsize=7.3, color="#334155", ha="center", va="center")

    draw_card(axA, 0.02, 0.08, 0.96, 0.56, fc="#F8FAFC", ec="#CBD5E1", lw=0.95)
    axA.text(0.50, 0.55, r"$\Sigma_{XX}(p) = (1-p)\Sigma_{XX,H} + p\Sigma_{XX,I} + p(1-p)\,\Delta\mu_X\Delta\mu_X^\top$",
             fontsize=8.2, color=CHARCOAL, ha="center", va="center")
    axA.text(0.50, 0.41, r"$\Sigma_{ZX}(p) = (1-p)\Sigma_{ZX,H} + p\Sigma_{ZX,I} + p(1-p)\,\Delta\mu_Z\Delta\mu_X^\top$",
             fontsize=8.2, color=CHARCOAL, ha="center", va="center")
    axA.plot([0.08, 0.92], [0.32, 0.32], color="#CBD5E1", lw=0.8)
    axA.text(0.50, 0.22, r"$B_{\mathrm{pred}}(p) = \Sigma_{ZX}(p)\left[\Sigma_{XX}(p) + \lambda(p)I\right]^{-1} \;\longrightarrow\; C_{\max}^{\mathrm{pred}}(p)$",
             fontsize=8.3, color=NAVY, fontweight="bold", ha="center", va="center")
    axA.text(0.50, 0.12, "Predicts reachability distortion & target ranking shifts from pure moments",
             fontsize=7.0, color=TEAL, style="italic", ha="center", va="center")

    for cx in [0.155, 0.495, 0.84]:
        axA.annotate("", xy=(cx, 0.655), xytext=(cx, 0.745),
                     arrowprops=dict(arrowstyle="-|>", mutation_scale=10, lw=1.2, color=SLATE))

    axB = fig.add_subplot(gs[0, 1])
    style_ax(axB, grid_axis="both")
    add_panel_label(axB, "B", x=-0.12, y=1.07)
    axB.set_title("Mouse GSE139107: Analytical vs. Empirical Sweep", loc="left", pad=8, color=CHARCOAL)

    m = comp[comp["cohort"] == "Mouse_GSE139107_L2"].sort_values("injured_fraction_p")
    p_pct = m["injured_fraction_p"].values * 100.0
    emp, sd, ana = m["empirical_mean_fixed_SD"].values, m["empirical_sd_fixed_SD"].values, m["analytical_ratio_fixed_SD"].values

    axB.axhline(1.0, color=SLATE_L, linestyle=":", lw=1.0, zorder=1)
    axB.fill_between(p_pct, emp - sd, emp + sd, color=TEAL_LT, alpha=0.20, zorder=2)
    axB.plot(p_pct, emp, "-o", color=TEAL, lw=2.0, markersize=5.0, markeredgecolor="white", markeredgewidth=0.6,
             label="Empirical 10-seed mean ($\\pm 1$ SD)", zorder=3)
    axB.plot(p_pct, ana, "--s", color=NAVY, lw=1.8, markersize=4.4,
             label="Closed-form analytical $B_{\\mathrm{pred}}(p)$", zorder=4)

    axB.text(0.96, 0.93, "$R^2 = 0.963$\n$\\mathrm{MAE} = 0.067$", transform=axB.transAxes,
             ha="right", va="top", fontsize=7.9, fontweight="bold", color=NAVY,
             bbox=dict(boxstyle="round,pad=0.35", fc="#EFF6FF", ec="#93C5FD", lw=0.8))
    axB.set_xlabel("Injured-Cell Fraction $p$ in Pooled Regression (%)")
    axB.set_ylabel("Pooled / Local $C_{\\max}(3)$ Ratio")
    axB.set_xlim(-2, 105); axB.set_ylim(0.75, 3.30)
    axB.legend(loc="lower left")

    axC = fig.add_subplot(gs[1, 0])
    style_ax(axC, grid_axis="both")
    add_panel_label(axC, "C", x=-0.12, y=1.07)
    axC.set_title("Human KPMP: Analytical Prediction Across Reference Strata", loc="left", pad=8, color=CHARCOAL)

    h1 = comp[comp["cohort"] == "Human_KPMP_aPT_vs_non_aPT"].sort_values("injured_fraction_p")
    h2 = comp[comp["cohort"] == "Human_KPMP_aPT_vs_diff_PT"].sort_values("injured_fraction_p")
    axC.axhline(1.0, color=SLATE_L, linestyle=":", lw=1.0, zorder=1)
    for df_h, col, lab, ls_ana in [
        (h1, BLUE,  "aPT vs. Non-aPT ($R^2=0.944$)", "--"),
        (h2, CORAL, "aPT vs. Diff. PT-S1/S2/S3 ($R^2=0.922$)", ":"),
    ]:
        px = df_h["injured_fraction_p"].values * 100.0
        em, s, an = df_h["empirical_mean_fixed_SD"].values, df_h["empirical_sd_fixed_SD"].values, df_h["analytical_ratio_fixed_SD"].values
        axC.fill_between(px, em - s, em + s, color=col, alpha=0.14, zorder=2)
        axC.plot(px, em, "-o", color=col, lw=1.9, markersize=4.8, markeredgecolor="white", markeredgewidth=0.5, label=lab, zorder=3)
        axC.plot(px, an, ls_ana, color=col, lw=1.7, alpha=0.95, zorder=4)

    axC.set_xlabel("Injured-Cell Fraction $p$ in Pooled Regression (%)")
    axC.set_ylabel("Pooled / Local $C_{\\max}(3)$ Ratio")
    axC.set_xlim(-2, 105); axC.set_ylim(0.65, 1.56)
    axC.legend(loc="lower right", fontsize=7.3)
    axC.text(0.03, 0.95, "Solid: empirical $\\pm 1$ SD | Dashed/dotted: analytical",
             transform=axC.transAxes, fontsize=7.0, color=SLATE, va="top")

    axD = fig.add_subplot(gs[1, 1])
    style_ax(axD, grid_axis="y")
    add_panel_label(axD, "D", x=-0.12, y=1.07)
    axD.set_title("Out-of-Donor Generalization (30 Random 50/50 Splits)", loc="left", pad=8, color=CHARCOAL)

    rng = np.random.default_rng(42)
    o1 = ood[ood["stratum"] == "Human_KPMP_aPT_vs_non_aPT"]
    o2 = ood[ood["stratum"] == "Human_KPMP_aPT_vs_diff_PT"]

    axD2 = axD.twinx()
    axD2.spines["top"].set_visible(False)
    axD2.spines["right"].set_color(CORAL)
    axD2.tick_params(axis="y", colors=CORAL, labelsize=7.5)

    for idx, (df_o, col) in enumerate([(o1, BLUE), (o2, TEAL)]):
        vals = df_o["ood_Pearson_r"].values
        xs = idx + rng.uniform(-0.14, 0.14, size=len(vals))
        axD.bar(idx, vals.mean(), width=0.48, color=col, alpha=0.22, edgecolor=col, lw=1.0, zorder=2)
        axD.errorbar(idx, vals.mean(), yerr=vals.std(), fmt="none", ecolor=CHARCOAL, elinewidth=1.1, capsize=3.5, zorder=3)
        axD.scatter(xs, vals, s=18, color=col, alpha=0.80, edgecolor="white", lw=0.4, zorder=4)
        axD.text(idx, vals.mean() + vals.std() + 0.03, f"$r={vals.mean():.2f}$", ha="center", va="bottom",
                 fontsize=7.6, fontweight="bold", color=col)

    for idx, (df_o, col) in enumerate([(o1, CORAL_L), (o2, CORAL)], start=2):
        vals = df_o["ood_MAE"].values
        xs = idx + 0.35 + rng.uniform(-0.14, 0.14, size=len(vals))
        axD2.bar(idx + 0.35, vals.mean(), width=0.48, color=col, alpha=0.22, edgecolor=col, lw=1.0, zorder=2)
        axD2.errorbar(idx + 0.35, vals.mean(), yerr=vals.std(), fmt="none", ecolor=CHARCOAL, elinewidth=1.1, capsize=3.5, zorder=3)
        axD2.scatter(xs, vals, s=18, color=col, alpha=0.80, edgecolor="white", lw=0.4, zorder=4)
        axD2.text(idx + 0.35, vals.mean() + vals.std() + 0.015, f"$\\mathrm{{MAE}}={vals.mean():.2f}$", ha="center", va="bottom",
                  fontsize=7.4, fontweight="bold", color=col)

    axD.axvline(1.68, color="#CBD5E1", linestyle="--", lw=0.9)
    axD.set_xticks([0, 1, 2.35, 3.35])
    axD.set_xticklabels(["Non-aPT\nShape $r$", "Diff. PT\nShape $r$", "Non-aPT\nMAE", "Diff. PT\nMAE"], fontsize=7.4)
    axD.set_ylim(0, 1.42); axD2.set_ylim(0, 0.53)
    axD.set_ylabel("Out-of-Donor Curve Correlation (Pearson $r$)", color=NAVY)
    axD2.set_ylabel("Out-of-Donor Ratio MAE", color=CORAL)
    axD.text(0.50, 0.91, "Curve shape generalizes across unseen donors ($r=0.84$–$0.91$);\ninter-donor baseline offset yields negative $R^2$",
             transform=axD.transAxes, ha="center", va="bottom", fontsize=6.6, style="italic", color=SLATE,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#E2E8F0", alpha=0.92))

    out_pdf = os.path.join(OUT, "fig2_v6.pdf")
    fig.savefig(out_pdf, dpi=300); plt.close(fig)
    print("Saved", out_pdf)


def build_fig3():
    pert = pd.read_csv(os.path.join(DATA, "perturbation_all_five.csv"))
    psumm = pd.read_csv(os.path.join(DATA, "perturbation_permutation_summary.csv")).set_index("test")
    null_dist = np.load(os.path.join(DATA, "permutation_null.npy"))
    markers = pd.read_csv(os.path.join(DATA, "inverse_pca_12markers.csv")).dropna(subset=["predicted_shift_SD"])

    fig = plt.figure(figsize=(11.6, 7.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, wspace=0.40, hspace=0.38, width_ratios=[1.12, 1.0])

    axA = fig.add_subplot(gs[0, 0])
    axA.set_xlim(0, 1); axA.set_ylim(0, 1); axA.axis("off")
    add_panel_label(axA, "A", x=-0.04, y=1.07)
    axA.set_title("All-Five Human Perturbation Audit (Zero Post-Selection)", loc="left", pad=8, color=CHARCOAL)

    draw_card(axA, 0.01, 0.56, 0.37, 0.34, fc="#EFF6FF", ec="#93C5FD", lw=0.9)
    axA.text(0.145, 0.84, "3D Human Organoids", fontsize=7.2, fontweight="bold", color=NAVY, ha="left", va="top")
    axA.text(0.145, 0.74, "GSE226439\n$\\mathit{HNF4A}$-KO ($n=6$ vs. $6$)\nVerified sample.* cols", fontsize=6.3, color="#334155", ha="left", va="top", linespacing=1.3)

    draw_card(axA, 0.01, 0.08, 0.37, 0.34, fc="#F0FDFA", ec="#5EEAD4", lw=0.9)
    axA.text(0.145, 0.36, "2D Primary RPTECs", fontsize=7.2, fontweight="bold", color=TEAL, ha="left", va="top")
    axA.text(0.145, 0.26, "GSE220222 ($n=3$ vs. $3$)\n$\\mathit{siPPARA, siHIVEP2,}$\n$\\mathit{siNFAT5, siCREB5}$", fontsize=6.3, color="#334155", ha="left", va="top", linespacing=1.3)

    draw_card(axA, 0.44, 0.20, 0.24, 0.58, fc="#F8FAFC", ec="#94A3B8", lw=0.95)
    axA.text(0.56, 0.72, "Frozen 30D\nMouse $L_2$-PCA", fontsize=7.9, fontweight="bold", color=CHARCOAL, ha="center", va="top", linespacing=1.2)
    axA.text(0.56, 0.49, r"$\Delta z_{\mathrm{emp}}$ vs." + "\n" + r"$-2\,B_{\mathrm{mouse}}\,e_m$", fontsize=7.8, color=NAVY, ha="center", va="center", linespacing=1.35)
    axA.text(0.56, 0.29, "All 5 TFs retained\n(No post-selection)", fontsize=6.6, color=CORAL, fontweight="bold", ha="center", va="center", linespacing=1.2)

    draw_card(axA, 0.75, 0.20, 0.24, 0.58, fc="#FFFBEB", ec="#FCD34D", lw=0.95)
    axA.text(0.87, 0.72, "Specificity\nAudit", fontsize=7.9, fontweight="bold", color=AMBER, ha="center", va="top", linespacing=1.2)
    axA.text(0.87, 0.46, "1. Raw 30D cosine\n2. Systema centering\n3. Exact $5!$ & $4!$\n4. 1,000-MC null", fontsize=6.7, color="#334155", ha="center", va="center", linespacing=1.38)

    arrow_kw = dict(arrowstyle="-|>", mutation_scale=11, lw=1.25, color="#475569")
    axA.annotate("", xy=(0.432, 0.61), xytext=(0.392, 0.70), arrowprops=arrow_kw)
    axA.annotate("", xy=(0.432, 0.37), xytext=(0.392, 0.26), arrowprops=arrow_kw)
    axA.annotate("", xy=(0.738, 0.49), xytext=(0.692, 0.49), arrowprops=arrow_kw)

    axB = fig.add_subplot(gs[0, 1])
    style_ax(axB, grid_axis="x")
    add_panel_label(axB, "B", x=-0.22, y=1.07)
    axB.set_title("30D Cosine Alignment & Systema Centering", loc="left", pad=8, color=CHARCOAL)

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

    axB.axvline(0.0, color=SLATE_L, linestyle=":", lw=0.9, zorder=1)
    for i, row in pert_idx.iterrows():
        lo = min(row["cos_raw_30D"], row["cos_systema_centered"], row["cos_shared_meanshift_baseline"])
        hi = max(row["cos_raw_30D"], row["cos_systema_centered"], row["cos_shared_meanshift_baseline"])
        axB.hlines(i, lo, hi, color="#CBD5E1", lw=2.3, zorder=2)

    axB.scatter(pert_idx["cos_shared_meanshift_baseline"], ys, s=46, marker="D", color=SLATE, edgecolor="white", lw=0.6, label="Mean-shift baseline", zorder=3)
    axB.scatter(pert_idx["cos_raw_30D"], ys, s=64, marker="o", color=CORAL, edgecolor="white", lw=0.7, label="Raw 30D cosine", zorder=4)
    axB.scatter(pert_idx["cos_systema_centered"], ys, s=60, marker="s", color=TEAL, edgecolor="white", lw=0.7, label="Systema-centered", zorder=5)

    axB.annotate("", xy=(0.565, 0.24), xytext=(0.16, 0.24), arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.25))
    axB.text(0.36, 0.31, "+0.145 $\\to$ +0.579", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=TEAL)

    axB.set_yticks(ys); axB.set_yticklabels(y_labels, fontsize=7.5)
    axB.set_xlim(-0.06, 0.96); axB.set_ylim(-0.55, 5.10)
    axB.set_xlabel("30D Cosine Similarity (Empirical Human vs. Mouse)")
    axB.legend(loc="upper left", ncol=2, fontsize=6.9, columnspacing=0.9, handletextpad=0.35,
               frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.92)

    axC = fig.add_subplot(gs[1, 0])
    style_ax(axC, grid_axis="y")
    add_panel_label(axC, "C", x=-0.12, y=1.07)
    axC.set_title("Empirical 1,000-Iteration Permutation Null", loc="left", pad=8, color=CHARCOAL)

    obs_mean = psumm.loc["Exact_5fact_all_5", "obs_mean_cos"]
    p_ex5 = psumm.loc["Exact_5fact_all_5", "p_value"]
    p_ex4 = psumm.loc["Exact_4fact_within_RPTEC", "p_value"]
    p_mc  = psumm.loc["MC_1000_full_18_cols", "p_value"]

    axC.hist(null_dist, bins=26, density=True, color="#94A3B8", alpha=0.45, edgecolor="white", lw=0.6, zorder=2)
    xs_n = np.linspace(null_dist.min() - 0.05, null_dist.max() + 0.05, 200)
    axC.plot(xs_n, gaussian_kde(null_dist)(xs_n), color=NAVY, lw=1.7, zorder=3)
    axC.axvline(obs_mean, color=CORAL, lw=2.2, linestyle="--", zorder=4)

    axC.annotate(
        f"Observed all-5 mean: $+{obs_mean:.3f}$\n"
        f"MC 1,000-iter: $p = {p_mc:.4f}$\n"
        f"Exact $5!=120$: $p = {p_ex5:.4f}$ ($1/120$)\n"
        f"Within-RPTEC $4!$: $p = {p_ex4:.4f}$ ($1/24$)",
        xy=(obs_mean - 0.01, 2.25), xytext=(0.10, 2.85),
        fontsize=7.0, fontweight="bold", color=CORAL,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FEF2F2", ec="#FCA5A5", lw=0.8),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.1)
    )
    axC.text(0.03, 0.93, f"Null: ${null_dist.mean():+.3f} \\pm {null_dist.std():.3f}$",
             transform=axC.transAxes, fontsize=7.4, color=NAVY, va="top")

    axC.set_xlabel("Mean Raw 30D Cosine Across All 5 Perturbations")
    axC.set_ylabel("Density")
    axC.set_xlim(-0.36, 0.68); axC.set_ylim(0, 5.2)

    axD = fig.add_subplot(gs[1, 1])
    style_ax(axD, grid_axis="x")
    add_panel_label(axD, "D", x=-0.22, y=1.07)
    axD.set_title("Model-Derived Inverse-PCA Shifts (10/10 Present)", loc="left", pad=8, color=CHARCOAL)

    m_sorted = markers.sort_values("predicted_shift_SD", ascending=True).reset_index(drop=True)
    y_m = np.arange(len(m_sorted))
    cols_m = [TEAL if r == "Healthy_PT" else CORAL for r in m_sorted["role"]]

    axD.axvline(0.0, color=CHARCOAL, lw=0.9, zorder=2)
    axD.barh(y_m, m_sorted["predicted_shift_SD"], height=0.66, color=cols_m, alpha=0.88, zorder=3)
    for i, row in m_sorted.iterrows():
        v = row["predicted_shift_SD"]
        if v >= 0:
            axD.text(v + 0.04, i, f"+{v:.2f}", va="center", ha="left", fontsize=7.3, fontweight="bold", color=TEAL)
        else:
            axD.text(v - 0.04, i, f"{v:.2f}", va="center", ha="right", fontsize=7.3, fontweight="bold", color=CORAL)

    axD.set_yticks(y_m); axD.set_yticklabels([f"$\\mathit{{{g}}}$" for g in m_sorted["gene"]], fontsize=7.8)
    axD.set_xlim(-0.78, 2.25)
    axD.set_xlabel("Model-Predicted Shift (SD Units, 3-TF Control)")
    axD.legend(handles=[mpatches.Patch(color=TEAL, alpha=0.88, label="Healthy PT markers (up)"),
                        mpatches.Patch(color=CORAL, alpha=0.88, label="Failed-repair markers (down)")],
               loc="lower right", fontsize=7.1)

    raw_pdf = os.path.join(TMP, "fig3_v6_raw.pdf")
    final_pdf = os.path.join(OUT, "fig3_v6.pdf")
    fig.savefig(raw_pdf, dpi=300); plt.close(fig)
    composite_svgs_on_pdf(raw_pdf, final_pdf, [
        {"svg": SVG_ORGANOID, "x_frac": 0.054, "y_frac": 0.776, "w_pt": 40, "h_pt": 38},
        {"svg": SVG_CELLS,    "x_frac": 0.052, "y_frac": 0.594, "w_pt": 44, "h_pt": 34},
    ])
    print("Saved", final_pdf)


def build_fig4():
    ot    = pd.read_csv(os.path.join(DATA, "dynamic_2x2_controlled_audit.csv"))
    dd    = pd.read_csv(os.path.join(DATA, "dynamic_distributions.csv"))
    e_inj = np.load(os.path.join(DATA, "gramian_eigenvalues_injured_z.npy"))
    e_wt  = np.load(os.path.join(DATA, "gramian_eigenvalues_wholetissue_z.npy"))
    mah   = pd.read_csv(os.path.join(DATA, "mahalanobis_healthy_distance.csv"))
    loao  = pd.read_csv(os.path.join(DATA, "loao_leakage_free_ot_cv.csv"))

    fig = plt.figure(figsize=(11.4, 7.8), facecolor="white")
    gs = fig.add_gridspec(2, 2, wspace=0.28, hspace=0.38)

    axA = fig.add_subplot(gs[0, 0])
    style_ax(axA, grid_axis="y")
    add_panel_label(axA, "A", x=-0.12, y=1.07)
    axA.set_title("Controlled $2\\times 2$ OT Audit ($z_{t+1} = A_2 z_t + b_2$, 799 Genes)", loc="left", pad=8, color=CHARCOAL)

    x_ot = np.arange(4); w_bar = 0.24
    axA.axhline(1.0, color=CORAL, linestyle="--", lw=1.0, alpha=0.75, zorder=1)
    axA.text(3.45, 1.03, "Gain = 1.0", ha="right", va="bottom", fontsize=6.7, color=CORAL)

    axA.bar(x_ot - w_bar, ot["rho_A"], width=w_bar, color=NAVY, alpha=0.92, label="$\\rho(A_2)$", zorder=3)
    axA.bar(x_ot,         ot["sigma_max_A"], width=w_bar, color=TEAL, alpha=0.90, label="$\\sigma_{\\max}(A_2)$", zorder=3)
    axA.bar(x_ot + w_bar, ot["dir_amp_ratio"], width=w_bar, color=AMBER, alpha=0.90, label="Dir. amp. ratio", zorder=3)

    tags = [
        f"Early > Late\n({ot.loc[0,'pct_early6']:.0f}% vs {ot.loc[0,'pct_late6']:.0f}%)",
        f"Late > Early\n({ot.loc[1,'pct_late6']:.0f}% vs {ot.loc[1,'pct_early6']:.0f}%)",
        f"Late > Early\n($C_{{\\max}}$ {ot.loc[2,'C_max_late6']:.1f} vs {ot.loc[2,'C_max_early6']:.1f})",
        f"Late > Early\n($C_{{\\max}}$ {ot.loc[3,'C_max_late6']:.1f} vs {ot.loc[3,'C_max_early6']:.1f})",
    ]
    tag_cols = [CORAL, TEAL, TEAL, TEAL]
    for i in range(4):
        top_v = max(ot.loc[i, "rho_A"], ot.loc[i, "sigma_max_A"], ot.loc[i, "dir_amp_ratio"])
        axA.text(i, top_v + 0.06, tags[i], ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=tag_cols[i])

    axA.set_xticks(x_ot)
    axA.set_xticklabels(["Whole-Tissue\n$z$-PCA", "Whole-Tissue\n$L_2$-PCA", "Injured-Only\n$z$-PCA", "Injured-Only\n$L_2$-PCA"], fontsize=7.4)
    axA.set_ylim(0, 2.75); axA.set_ylabel("Transition Operator Gain")
    axA.legend(loc="upper left", ncol=3, fontsize=6.8, columnspacing=0.8, handletextpad=0.35)

    ax_in = axA.inset_axes([0.50, 0.56, 0.48, 0.32])
    ax_in.set_facecolor("#F8FAFC")
    for sp in ["top", "right"]: ax_in.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]: ax_in.spines[sp].set_color("#94A3B8"); ax_in.spines[sp].set_linewidth(0.6)
    obs14 = dd["obs_D14_logit"].values
    prd14 = dd["ot_pred_D14_logit"].values
    xs_d = np.linspace(min(obs14.min(), prd14.min()) - 2, max(obs14.max(), prd14.max()) + 2, 160)
    ax_in.fill_between(xs_d, gaussian_kde(obs14)(xs_d), color=CORAL, alpha=0.25)
    ax_in.plot(xs_d, gaussian_kde(obs14)(xs_d), color=CORAL, lw=1.3, label=f"Obs D14 (SD {obs14.std():.1f})")
    ax_in.fill_between(xs_d, gaussian_kde(prd14)(xs_d), color=BLUE, alpha=0.25)
    ax_in.plot(xs_d, gaussian_kde(prd14)(xs_d), color=BLUE, lw=1.3, label=f"OT D14 (SD {prd14.std():.1f})")
    ax_in.set_title("Mean Match, Half SD (Variance Contraction)", fontsize=6.0, fontweight="bold", color=NAVY, pad=2)
    ax_in.set_yticks([]); ax_in.tick_params(axis="x", labelsize=6.0)
    ax_in.legend(loc="upper right", fontsize=5.6, handlelength=1.1, frameon=False)

    axB = fig.add_subplot(gs[0, 1])
    style_ax(axB, grid_axis="both")
    add_panel_label(axB, "B", x=-0.12, y=1.07)
    axB.set_title("Exact 30D Controllability Gramian $W_c$ Spectrum", loc="left", pad=8, color=CHARCOAL)

    ranks = np.arange(1, 31)
    e_wt_s  = np.sort(e_wt)[::-1]
    e_inj_s = np.sort(e_inj)[::-1]
    er_wt, er_inj = ot.loc[0, "eff_rank_Wc"], ot.loc[2, "eff_rank_Wc"]

    axB.semilogy(ranks, np.maximum(e_wt_s, 1e-6), "-o", color=NAVY, lw=1.9, markersize=3.8,
                 label=f"Whole-Tissue $z$-PCA ($\\mathrm{{EffRank}}={er_wt:.2f}/30$)", zorder=4)
    axB.semilogy(ranks, np.maximum(e_inj_s, 1e-6), "-s", color=TEAL, lw=1.9, markersize=3.8,
                 label=f"Injured-Only $z$-PCA ($\\mathrm{{EffRank}}={er_inj:.2f}/30$)", zorder=3)
    axB.fill_between(ranks, 1e-6, np.maximum(e_wt_s, 1e-6), color=NAVY, alpha=0.07, zorder=2)
    axB.fill_between(ranks, 1e-6, np.maximum(e_inj_s, 1e-6), color=TEAL, alpha=0.07, zorder=2)

    axB.text(19.5, 0.25, "Steep low-dimensional\ncontrollable subspace", fontsize=7.5, style="italic", color=SLATE, ha="center")
    axB.set_xlabel("Eigenvalue Rank (1 to 30 Principal Axes)")
    axB.set_ylabel("Gramian Eigenvalue $\\lambda_i(W_c)$ (Log Scale)")
    axB.set_xlim(0.5, 30.5); axB.set_ylim(1e-5, 25)
    axB.legend(loc="lower left", fontsize=7.4)

    axC = fig.add_subplot(gs[1, 0])
    style_ax(axC, grid_axis="y")
    add_panel_label(axC, "C", x=-0.12, y=1.07)
    axC.set_title("Geometric Proximity $D_H(z)$ vs. Boundary Attainment", loc="left", pad=8, color=CHARCOAL)

    bef = mah["mahalanobis_D_H_before"].values
    aft = mah["mahalanobis_D_H_after_3TF"].values
    n_cl = int(np.sum(aft < bef))
    init_p = mah["logit_before"].values > 0
    n_cr = int(np.sum(init_p & (mah["logit_after_3TF"].values <= 0)))

    xs_m = np.linspace(min(aft.min(), bef.min()) - 1.5, max(aft.max(), bef.max()) + 1.5, 240)
    kb, ka = gaussian_kde(bef)(xs_m), gaussian_kde(aft)(xs_m)

    axC.fill_between(xs_m, kb, color=CORAL, alpha=0.22, zorder=2)
    axC.plot(xs_m, kb, color=CORAL, lw=2.0, label=f"Before control (mean ${bef.mean():.2f}$)", zorder=3)
    axC.fill_between(xs_m, ka, color=TEAL, alpha=0.25, zorder=2)
    axC.plot(xs_m, ka, color=TEAL, lw=2.0, label=f"After 3-TF control (mean ${aft.mean():.2f}$)", zorder=4)
    axC.axvline(bef.mean(), color=CORAL, linestyle="--", lw=1.2, zorder=4)
    axC.axvline(aft.mean(), color=TEAL, linestyle="--", lw=1.2, zorder=4)

    y_arr = max(kb.max(), ka.max()) * 0.85
    axC.annotate("", xy=(aft.mean(), y_arr), xytext=(bef.mean(), y_arr),
                 arrowprops=dict(arrowstyle="->,head_width=0.25", color=CHARCOAL, lw=1.5))

    axC.text(0.96, 0.72,
             f"Closer by $D_H$: {n_cl}/{len(bef)} ({100*n_cl/len(bef):.1f}%)\n"
             f"Cross $\\ell \\leq 0$: {n_cr}/{int(init_p.sum())} ({100*n_cr/int(init_p.sum()):.1f}%)\n"
             f"Uniform $\\Delta\\ell = {mah['delta_logit'].mean():.2f}$",
             transform=axC.transAxes, ha="right", va="top", fontsize=7.3, fontweight="bold", color=NAVY,
             bbox=dict(boxstyle="round,pad=0.35", fc="#F0FDFA", ec="#5EEAD4", lw=0.85))

    axC.set_xlabel("Regularized Mahalanobis Distance $D_H(z)$ to Healthy PT")
    axC.set_ylabel("Cell Density")
    axC.set_ylim(0, max(kb.max(), ka.max()) * 1.18)
    axC.legend(loc="upper right", fontsize=7.3)

    axD = fig.add_subplot(gs[1, 1])
    style_ax(axD, grid_axis="x")
    add_panel_label(axD, "D", x=-0.12, y=1.07)
    axD.set_title("Leakage-Free Leave-One-Animal-Out OT (n=3 Mice)", loc="left", pad=8, color=CHARCOAL)

    grp_w1 = loao.groupby("model")["W1_model_vs_obs_D14"].agg(["mean", "std"])
    w1_id_mu = loao.groupby("held_out_animal")["W1_identity_baseline"].first().mean()
    w1_id_sd = loao.groupby("held_out_animal")["W1_identity_baseline"].first().std()
    w1_ms_mu = loao.groupby("held_out_animal")["W1_meanshift_baseline"].first().mean()
    w1_ms_sd = loao.groupby("held_out_animal")["W1_meanshift_baseline"].first().std()

    rows_w1 = [
        ("MLP (Early Stop)",  grp_w1.loc["MLP_2Layer_EarlyStop", "mean"], grp_w1.loc["MLP_2Layer_EarlyStop", "std"], BLUE),
        ("Linear Ridge",      grp_w1.loc["Linear_Ridge", "mean"],         grp_w1.loc["Linear_Ridge", "std"],         TEAL),
        ("Mean-Shift Base.",  w1_ms_mu,                                   w1_ms_sd,                                  SLATE),
        ("Identity Base.",    w1_id_mu,                                   w1_id_sd,                                  AMBER),
        ("RBF Kernel Ridge",  grp_w1.loc["RBF_KernelRidge", "mean"],      grp_w1.loc["RBF_KernelRidge", "std"],      CORAL),
    ][::-1]

    y_w = np.arange(len(rows_w1))
    for yi, (lbl, mu, sd, col) in zip(y_w, rows_w1):
        axD.barh(yi, mu, height=0.60, color=col, alpha=0.88, zorder=3)
        axD.errorbar(mu, yi, xerr=sd, fmt="none", ecolor=CHARCOAL, elinewidth=1.0, capsize=2.8, zorder=4)
        axD.text(mu + sd + 0.16, yi, f"{mu:.2f}", va="center", ha="left", fontsize=7.5, fontweight="bold", color=CHARCOAL)

    axD.set_yticks(y_w); axD.set_yticklabels([r[0] for r in rows_w1], fontsize=7.5)
    axD.set_xlim(0, 10.6)
    axD.set_xlabel("Held-Out Animal Wasserstein-1 Distance $W_1$ (Lower is Better)")
    axD.text(0.97, 0.93, "Scaling, PCA & OT fitted\nstrictly inside training mice",
             transform=axD.transAxes, ha="right", va="bottom", fontsize=6.8, style="italic", color=SLATE,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#E2E8F0", alpha=0.92))

    out_pdf = os.path.join(OUT, "fig4_v6.pdf")
    fig.savefig(out_pdf, dpi=300); plt.close(fig)
    print("Saved", out_pdf)


def build_fig5():
    inst  = pd.read_csv(os.path.join(DATA, "target_ranking_instability.csv"))
    m123  = pd.read_csv(os.path.join(DATA, "donor_composition_m1_m2_m3.csv")).set_index("comparison")
    dstat = pd.read_csv(os.path.join(DATA, "donor_stats_verified.csv")).set_index("comparison")
    stab  = pd.read_csv(os.path.join(DATA, "inter_animal_g_stability.csv")).set_index("population")

    fig = plt.figure(figsize=(11.4, 7.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, wspace=0.28, hspace=0.38)

    axA = fig.add_subplot(gs[0, 0])
    style_ax(axA, grid_axis="both")
    add_panel_label(axA, "A", x=-0.12, y=1.07)
    axA.set_title("Composition-Induced Top-3 Target Instability $J(p)$", loc="left", pad=8, color=CHARCOAL)

    for cname, col, lab, ls_a in [
        ("Mouse_GSE139107_L2",       TEAL,  "Mouse GSE139107 (min $J=0.10$)", "--"),
        ("Human_KPMP_aPT_vs_diff_PT", CORAL, "Human aPT vs. Diff. PT (min $J=0.50$)", ":"),
        ("Human_KPMP_aPT_vs_non_aPT", BLUE,  "Human aPT vs. Non-aPT (min $J=0.50$)", "-."),
    ]:
        sub = inst[inst["cohort"] == cname].sort_values("injured_fraction_p")
        px = sub["injured_fraction_p"].values * 100.0
        em, sd = sub["jaccard_top3_empirical_mean"].values, sub["jaccard_top3_empirical_sd"].values
        an = sub["jaccard_top3_analytical"].values
        axA.fill_between(px, np.clip(em - sd, 0, 1), np.clip(em + sd, 0, 1), color=col, alpha=0.13, zorder=2)
        axA.plot(px, em, "-o", color=col, lw=1.9, markersize=4.8, markeredgecolor="white", markeredgewidth=0.5, label=lab, zorder=3)
        axA.plot(px, an, ls_a, color=col, lw=1.4, alpha=0.85, zorder=4)

    axA.annotate("Pooled top-3 shifts to\nCREB5/NFAT5/STAT3\n(vs. PPARA/ESRRG/NFAT5)",
                 xy=(10, 0.10), xytext=(48, 0.07), fontsize=6.8, color=TEAL, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.28", fc="#F0FDFA", ec="#5EEAD4", lw=0.75),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9))

    axA.set_xlabel("Injured-Cell Fraction $p$ in Pooled Regression (%)")
    axA.set_ylabel("Top-3 TF Jaccard Similarity $J(p)$ vs. Local ($p=1$)")
    axA.set_xlim(-2, 105); axA.set_ylim(-0.02, 1.12)
    axA.legend(loc="upper left", fontsize=7.0)

    axB = fig.add_subplot(gs[0, 1])
    style_ax(axB, grid_axis="y")
    add_panel_label(axB, "B", x=-0.12, y=1.07)
    axB.set_title("TF Sign Reversals ($g_j(p)\\cdot g_j(1) < 0$) Across $p$", loc="left", pad=8, color=CHARCOAL)

    m_i = inst[inst["cohort"] == "Mouse_GSE139107_L2"].sort_values("injured_fraction_p")
    h2_i = inst[inst["cohort"] == "Human_KPMP_aPT_vs_diff_PT"].sort_values("injured_fraction_p")
    x_p = np.arange(len(m_i)); w_b = 0.34

    axB.bar(x_p - w_b/2, m_i["n_sign_flips_analytical"], width=w_b, color=TEAL, alpha=0.88, label="Mouse (analytical)", zorder=3)
    axB.scatter(x_p - w_b/2, m_i["n_sign_flips_empirical_mean"], s=34, color=NAVY, edgecolor="white", lw=0.6, zorder=4, label="Mouse empirical mean")
    axB.bar(x_p + w_b/2, h2_i["n_sign_flips_analytical"], width=w_b, color=CORAL, alpha=0.85, label="Human Diff. PT (analytical)", zorder=3)
    axB.scatter(x_p + w_b/2, h2_i["n_sign_flips_empirical_mean"], s=34, marker="s", color=AMBER, edgecolor="white", lw=0.6, zorder=4, label="Human empirical mean")

    axB.text(0.97, 0.72, "Mouse flipped TFs:\n$\\mathit{GATA3, FOS, EGR1, RREB1}$\nHuman Diff. PT ($2.5\\%$):\n$\\mathit{ESRRG, FOS}$",
             transform=axB.transAxes, ha="right", va="top", fontsize=6.8, color=CHARCOAL,
             bbox=dict(boxstyle="round,pad=0.32", fc="#FEF2F2", ec="#FCA5A5", lw=0.75))

    axB.set_xticks(x_p)
    axB.set_xticklabels([f"{p*100:.1f}%" if p < 0.1 else f"{int(p*100)}%" for p in m_i["injured_fraction_p"]], fontsize=7.5)
    axB.set_xlabel("Injured-Cell Fraction $p$ in Pooled Regression")
    axB.set_ylabel("Number of Sign-Flipped TFs (out of 18)")
    axB.set_ylim(0, 5.6)
    axB.legend(loc="upper right", fontsize=6.7)

    axC = fig.add_subplot(gs[1, 0])
    style_ax(axC, grid_axis="y")
    add_panel_label(axC, "C", x=-0.12, y=1.07)
    axC.set_title("Clinical Models: $f_{\\mathrm{aPT}}$ ($M_1$) vs. $S_{\\mathrm{FR}}$ ($M_2$) vs. Combined ($M_3$)", loc="left", pad=8, color=CHARCOAL)

    comps_c = [
        ("AKI_vs_StrictHealthy_n11", "AKI vs.\nStrict Ref."),
        ("CKD_vs_StrictHealthy_n11", "CKD vs.\nStrict Ref."),
        ("AKI_vs_AllReference_n24",  "AKI vs.\nAll Ref."),
        ("CKD_vs_AllReference_n24",  "CKD vs.\nAll Ref."),
    ]
    xc = np.arange(len(comps_c)); wb = 0.25
    m1_v = [m123.loc[k, "M1_f_aPT_cv_auc_mean"] for k, _ in comps_c]
    m2_v = [m123.loc[k, "M2_S_FR_P90_cv_auc_mean"] for k, _ in comps_c]
    m3_v = [m123.loc[k, "M3_f_aPT_plus_S_FR_P90_cv_auc_mean"] for k, _ in comps_c]

    axC.axhline(0.5, color=SLATE_L, linestyle=":", lw=0.9)
    axC.bar(xc - wb, m1_v, width=wb, color=NAVY, alpha=0.90, label="$M_1: f_{\\mathrm{aPT}}$ alone", zorder=3)
    axC.bar(xc,      m2_v, width=wb, color=TEAL, alpha=0.88, label="$M_2: S_{\\mathrm{FR}}$ (P90) alone", zorder=3)
    axC.bar(xc + wb, m3_v, width=wb, color=AMBER, alpha=0.88, label="$M_3: f_{\\mathrm{aPT}} + S_{\\mathrm{FR}}$", zorder=3)

    for i in range(len(comps_c)):
        axC.text(i - wb, m1_v[i] + 0.012, f"{m1_v[i]:.2f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=NAVY)
        axC.text(i,      m2_v[i] + 0.012, f"{m2_v[i]:.2f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=TEAL)
        axC.text(i + wb, m3_v[i] + 0.012, f"{m3_v[i]:.2f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=AMBER)

    axC.set_xticks(xc); axC.set_xticklabels([lbl for _, lbl in comps_c], fontsize=7.4)
    axC.set_ylim(0.45, 1.14); axC.set_ylabel("Repeated 5-Fold CV ROC-AUC")
    axC.legend(loc="upper right", ncol=3, fontsize=6.5, columnspacing=0.7, handletextpad=0.3)

    axD = fig.add_subplot(gs[1, 1])
    style_ax(axD, grid_axis="x")
    add_panel_label(axD, "D", x=-0.12, y=1.07)
    axD.set_title("Within-aPT Progression & Inter-Animal $g = B^\\top w$ Stability", loc="left", pad=8, color=CHARCOAL)

    aki_in = dstat.loc["AKI_vs_StrictHealthy_n11_mean_fr_within_apt"]
    ckd_in = dstat.loc["CKD_vs_StrictHealthy_n11_mean_fr_within_apt"]

    items_d = [
        ("AKI within-aPT AUC\n($p=0.98$, abundance)",      aki_in["ROC_AUC"], aki_in["boot_ci_low_95"], aki_in["boot_ci_high_95"], SLATE),
        ("CKD within-aPT AUC\n($p=0.010$, intrinsic)",      ckd_in["ROC_AUC"], ckd_in["boot_ci_low_95"], ckd_in["boot_ci_high_95"], CORAL),
        ("Day 14 NewPT2 $g$ cos\n(3 mice; HNF4A/NFAT5)",    stab.loc["Day14_NewPT2", "pairwise_cosine_g_mean"],
                                                            stab.loc["Day14_NewPT2", "pairwise_cosine_g_mean"] - stab.loc["Day14_NewPT2", "pairwise_cosine_g_sd"],
                                                            stab.loc["Day14_NewPT2", "pairwise_cosine_g_mean"] + stab.loc["Day14_NewPT2", "pairwise_cosine_g_sd"], TEAL),
        ("All Mouse PT $g$ cos\n(3 mice; 100% sign)",       stab.loc["All_Mouse_PT", "pairwise_cosine_g_mean"],
                                                            stab.loc["All_Mouse_PT", "pairwise_cosine_g_mean"] - stab.loc["All_Mouse_PT", "pairwise_cosine_g_sd"],
                                                            min(1.0, stab.loc["All_Mouse_PT", "pairwise_cosine_g_mean"] + stab.loc["All_Mouse_PT", "pairwise_cosine_g_sd"]), NAVY),
    ]
    yd = np.array([0, 1, 2.3, 3.3])
    axD.axhline(1.65, color="#CBD5E1", linestyle="--", lw=0.9)
    axD.axvline(0.5, color=SLATE_L, linestyle=":", lw=0.9)

    for yi, (lbl, val, lo, hi, col) in zip(yd, items_d):
        axD.hlines(yi, 0.0, val, color=col, lw=3.0, alpha=0.82, zorder=2)
        axD.errorbar(val, yi, xerr=[[max(0, val - lo)], [max(0, hi - val)]], fmt="none", ecolor=CHARCOAL, elinewidth=1.0, capsize=3.0, zorder=4)
        axD.scatter(val, yi, s=62, color=col, edgecolor="white", lw=0.9, zorder=5)
        axD.text(max(val, hi) + 0.02, yi, f"{val:.3f}", va="center", ha="left", fontsize=7.6, fontweight="bold", color=CHARCOAL)

    axD.set_yticks(yd); axD.set_yticklabels([r[0] for r in items_d], fontsize=7.1)
    axD.set_xlim(0.0, 1.15); axD.set_ylim(-0.55, 3.9)
    axD.set_xlabel("ROC-AUC (Bottom) / Pairwise Cosine Stability (Top)")

    out_pdf = os.path.join(OUT, "fig5_v6.pdf")
    fig.savefig(out_pdf, dpi=300); plt.close(fig)
    print("Saved", out_pdf)


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    print("ALL 5 V6 FIGURES GENERATED FROM SINGLE CLEAN RUN.")
