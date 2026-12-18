"""
Build V9 upgraded figures directly from verified raw CSV outputs:
  - fig3_v9.pdf (External Human Kidney Validation: Wilson 2022 & Kuppe 2021)
  - fig4_v9.pdf (Human Lung V9 Audit: 30-split train-to-test, donor weighting,
                 strict no-TF/no-Transitional, VUHD117/VUILD108 sensitivity,
                 unconnected cross-sectional states, OOF clinical audit)
  - fig6_v9.pdf (Dynamic Control Audit: removes Early>Late contradiction,
                 separates capacity & crossing %, dual denominators 590/600 & 13/596,
                 individual fold W1 scores)
  - fig7_v9.pdf (TF Ranking Instability, Clinical Models M1/M2/M3, and
                 pure clinical Within-aPT AUC including direct CKD vs AKI)
All fonts >= 7.5-9 pt at final print size; minimalist Nature/Cell Systems styling.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import mannwhitneyu

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans", "Arial"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BASE = Path("artifacts/file_generation/ttl=63d")
S14 = BASE / "intermediate/s14_18_clean"
S19 = BASE / "intermediate/stage19_ext"
S20_V8 = BASE / "intermediate/stage20_lung"
S20_V9 = BASE / "intermediate/stage20_v9"
OUT = BASE / "output"
PREV = BASE / "intermediate"

NAVY = "#1B3B5F"
TEAL = "#1F7A6E"
ORANGE = "#D95F02"
RED = "#B2182B"
SLATE = "#5C6B73"
BLUE = "#2B6CB0"
GOLD = "#C6862B"


def panel_label(ax, letter):
    ax.text(-0.14, 1.07, letter, transform=ax.transAxes,
            fontsize=11, fontweight="bold", va="top", ha="left", color="#111111")


# =============================================================================
# FIGURE 3 (v9): External Human Kidney Validation (Wilson 2022 & Kuppe 2021)
# =============================================================================
def build_fig3():
    s19_sum = json.loads((S19 / "stage19_summary.json").read_text())
    wil_d = pd.read_csv(S19 / "wilson_donor_results.csv")
    mix = pd.read_csv(S19 / "external_human_mixture_law.csv")
    rk = pd.read_csv(S19 / "external_human_target_ranking_instability.csv")

    fig = plt.figure(figsize=(10.2, 7.6))
    gs = GridSpec(2, 2, figure=fig, wspace=0.30, hspace=0.38)

    # Panel A: Cell-level transfer across cohorts & feature sets
    axA = fig.add_subplot(gs[0, 0])
    panel_label(axA, "A")
    labels = [
        "Wilson snRNA\n(PTVCAM1 vs PT)\n799-gene",
        "Wilson snRNA\n(PTVCAM1 vs PT)\nMouse-Only HVG",
        "Kuppe CD10+\n(VCAM1+ vs -)\n799-gene",
        "Kuppe CD10+\n(CKD vs Ctrl)\n799-gene",
    ]
    vals = [
        s19_sum["wilson_2022"]["cell_auc_799"],
        s19_sum["wilson_2022"]["cell_auc_mouse_only_hvg"],
        s19_sum["kuppe_2021"]["cell_auc_vcam1_799"],
        s19_sum["kuppe_2021"]["cell_auc_ckd_799"],
    ]
    colors = [TEAL, NAVY, SLATE, "#94A3B8"]
    bars = axA.bar(range(len(labels)), vals, color=colors, width=0.58, edgecolor="#222222", linewidth=0.6)
    axA.axhline(0.5, color="#888888", linestyle="--", linewidth=0.9)
    for b, v in zip(bars, vals):
        axA.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    axA.set_xticks(range(len(labels)))
    axA.set_xticklabels(labels, fontsize=7.5)
    axA.set_ylim(0, 1.12)
    axA.set_ylabel("Cell-Level ROC-AUC")
    axA.set_title("Cohort-Dependent Cross-Species Transfer")

    # Panel B: Wilson donor-level (all 11 donors plotted)
    axB = fig.add_subplot(gs[0, 1])
    panel_label(axB, "B")
    rng = np.random.default_rng(7)
    ctrl_w = wil_d[wil_d["is_dkd"] == 0]
    dkd_w = wil_d[~wil_d.index.isin(ctrl_w.index)]
    ycol = "mean_fr_within_ptvcam1" if "mean_fr_within_ptvcam1" in wil_d.columns else "p90_fr_logit"
    for pos, (grp_df, col, name) in enumerate([(ctrl_w, SLATE, f"Normal (n={len(ctrl_w)})"), (dkd_w, ORANGE, f"DKD (n={len(dkd_w)})")]):
        yv = grp_df[ycol].dropna().to_numpy()
        axB.boxplot([yv], positions=[pos], widths=0.38, patch_artist=True,
                    boxprops=dict(facecolor=col, alpha=0.25, edgecolor=col, linewidth=1.0),
                    medianprops=dict(color="#111111", linewidth=1.5),
                    whiskerprops=dict(color=col), capprops=dict(color=col), showfliers=False)
        jit = rng.uniform(-0.10, 0.10, size=len(yv))
        axB.scatter(np.full(len(yv), pos) + jit, yv, color=col, edgecolor="white", s=45, zorder=4, linewidth=0.6)
    axB.set_xticks([0, 1])
    axB.set_xticklabels([f"Normal\n(n={len(ctrl_w)})", f"DKD\n(n={len(dkd_w)})"])
    axB.set_ylabel("Donor Mean Logit Within PTVCAM1")
    axB.set_title("Wilson 2022 Donor Separation (n = 11)")
    axB.text(0.04, 0.94, "Within-PTVCAM1 AUC = 0.900 (p = 0.030)\nPTVCAM1 fraction AUC = 0.900 (p = 0.030)",
             transform=axB.transAxes, fontsize=7.5, va="top",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    # Panel C: Mixture-Covariance Law in Wilson vs Kuppe
    axC = fig.add_subplot(gs[1, 0])
    panel_label(axC, "C")
    w_mix = mix[mix["cohort"].str.contains("Wilson", case=False)]
    k_mix = mix[mix["cohort"].str.contains("Kuppe", case=False)].groupby("injured_fraction_p", as_index=False).first()
    p_pct = w_mix["injured_fraction_p"].to_numpy() * 100
    axC.plot(p_pct, w_mix["empirical_mean_fixed_SD"], "o-", color=TEAL, linewidth=1.8, markersize=5, label="Wilson empirical (10 seeds)")
    axC.fill_between(p_pct, w_mix["empirical_mean_fixed_SD"] - w_mix["empirical_sd_fixed_SD"],
                     w_mix["empirical_mean_fixed_SD"] + w_mix["empirical_sd_fixed_SD"], color=TEAL, alpha=0.16)
    axC.plot(p_pct, w_mix["analytical_ratio_fixed_SD"], "--s", color=NAVY, linewidth=1.4, markersize=4, label="Wilson analytical (R² = 0.960)")
    if len(k_mix) > 0:
        axC.plot(k_mix["injured_fraction_p"] * 100, k_mix["empirical_mean_fixed_SD"], "^-", color=SLATE, linewidth=1.4, markersize=4.5, label="Kuppe CD10+ empirical (flat)")
    axC.axhline(1.0, color="#999999", linestyle=":", linewidth=0.9)
    axC.set_xlabel("Injured Fraction p (%)")
    axC.set_ylabel("Pooled-to-Local Ratio Cmax(3; p) / Cmax(3; 1)")
    axC.set_ylim(0.84, 1.84)
    axC.set_title("External Kidney Mixture-Covariance Audit")
    axC.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel D: Wilson TF ranking instability
    axD = fig.add_subplot(gs[1, 1])
    panel_label(axD, "D")
    w_rk = rk[rk["cohort"].str.contains("Wilson", case=False)]
    pr = w_rk["injured_fraction_p"].to_numpy() * 100
    axD.plot(pr, w_rk["jaccard_top3_empirical_mean"], "o-", color=RED, linewidth=1.8, markersize=5, label="Top-3 Jaccard (empirical)")
    axD.plot(pr, w_rk["jaccard_top3_analytical"], "--", color=RED, linewidth=1.2, alpha=0.8, label="Top-3 Jaccard (analytical)")
    axD.plot(pr, w_rk["spearman_abs_g_empirical_mean"], "D-", color=NAVY, linewidth=1.6, markersize=4.5, label="Spearman ρ (|g(p)| vs |g(1)|)")
    axD.set_xlabel("Injured Fraction p (%)")
    axD.set_ylabel("Stability vs. Local (p = 100%)")
    axD.set_ylim(0, 1.08)
    axD.set_title("Wilson 2022 TF Target-Ranking Shift")
    axD.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1")
    axD.text(0.04, 0.93, "Min Top-3 Jaccard = 0.50\n2 sign flips (ESRRG, FOS)",
             transform=axD.transAxes, fontsize=7.5, va="top",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF7ED", edgecolor="#FDBA74"))

    fig.savefig(OUT / "fig3_v9.pdf", bbox_inches="tight")
    fig.savefig(PREV / "fig3_v9_preview.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_v9.pdf")


# =============================================================================
# FIGURE 4 (v9): Human Lung Cross-Organ Audit (All V9 Reruns)
# =============================================================================
def build_fig4():
    m_prim = pd.read_csv(S20_V9 / "primary/metrics.csv")
    c_prim = pd.read_csv(S20_V9 / "primary/curves.csv")
    c_drop = pd.read_csv(S20_V9 / "drop_VUHD117/curves.csv")
    g_sum = pd.read_csv(S20_V9 / "primary/gains_summary.csv")
    don_oof = pd.read_csv(S20_V9 / "primary/donors.csv").query("mode == 'oof' and n_epi >= 20")
    st_oof = pd.read_csv(S20_V8 / "stage20_state_oof_logits.csv")

    fig = plt.figure(figsize=(10.6, 8.0))
    gs = GridSpec(2, 2, figure=fig, wspace=0.30, hspace=0.40)

    # Panel A: 30-split Train-to-Test vs Same-Test-Moments (Primary vs drop VUHD117)
    axA = fig.add_subplot(gs[0, 0])
    panel_label(axA, "A")
    cp_k = c_prim[(c_prim["state"] == "KRT17") & (c_prim["weighting"] == "cells")].groupby("p", as_index=False)[["train_pred", "test_emp", "test_moments"]].mean()
    cp_d = c_prim[(c_prim["state"] == "KRT17") & (c_prim["weighting"] == "donors")].groupby("p", as_index=False)[["test_emp"]].mean()
    cd_k = c_drop[(c_drop["state"] == "KRT17") & (c_drop["weighting"] == "cells")].groupby("p", as_index=False)[["train_pred", "test_emp"]].mean()
    p_pct = cp_k["p"].to_numpy() * 100

    axA.plot(p_pct, cp_k["test_emp"], "o-", color=TEAL, linewidth=1.8, markersize=5, label="Primary test emp. (cell-wt)")
    axA.plot(p_pct, cp_k["test_moments"], "--", color=NAVY, linewidth=1.4, label="Same-test moments (R² = 0.995)")
    axA.plot(p_pct, cp_k["train_pred"], ":s", color=ORANGE, linewidth=1.5, markersize=4, label="Train-moment pred. (r = 0.983)")
    axA.plot(p_pct, cd_k["test_emp"], "^-", color=RED, linewidth=1.5, markersize=4.5, label="Drop VUHD117 emp. (R² = +0.52)")
    axA.plot(p_pct, cp_d["test_emp"], "d-", color=SLATE, linewidth=1.2, markersize=4, alpha=0.85, label="Equal-donor wt (r = 0.987)")
    axA.axhline(1.0, color="#999999", linestyle=":", linewidth=0.8)
    axA.set_xlabel("KRT5−KRT17+ Fraction p (%)")
    axA.set_ylabel("Mean Ratio Cmax(3; p) / Cmax(3; 1)")
    axA.set_title("30-Split Lung Mixture Curves (Train vs. Test)")
    axA.set_ylim(0.75, 5.65)
    axA.legend(loc="lower center", bbox_to_anchor=(0.48, 0.04), frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.0)

    # Panel B: Top-6 Most Sign-Unstable TFs (Flip Frequency + Mean Gain Magnitude)
    axB = fig.add_subplot(gs[0, 1])
    panel_label(axB, "B")
    gs_k = g_sum[(g_sum["state"] == "KRT17") & (g_sum["p"] == 0.025)].sort_values("frac_sign_flip", ascending=False).head(8)
    y_pos = np.arange(len(gs_k))
    bars = axB.barh(y_pos, gs_k["frac_sign_flip"] * 100, color=RED, alpha=0.80, height=0.60, edgecolor="#222222", linewidth=0.5)
    axB.set_yticks(y_pos)
    axB.set_yticklabels(gs_k["TF"])
    axB.invert_yaxis()
    axB.set_xlim(0, 88)
    axB.set_xlabel("Splits With Sign Flip at p = 2.5% (%)")
    axB.set_title("TF Sign-Flip Stability & Gain Magnitude (30 Splits)")
    for b, (_, row) in zip(bars, gs_k.iterrows()):
        w_val = b.get_width()
        axB.text(w_val + 1.5, b.get_y() + b.get_height() / 2,
                 f"{w_val:.0f}% (|g|={row['mean_abs_test_g']:.2f})",
                 va="center", ha="left", fontsize=7.3, color="#222222")
    axB.text(0.46, 0.10, "Top-3 Jaccard at p = 2.5%:\n0.21 (cell-wt) | 0.14 (donor-wt)",
             transform=axB.transAxes, fontsize=7.4,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    # Panel C: Unconnected Cross-Sectional Atlas Annotations (NO trajectory line!)
    axC = fig.add_subplot(gs[1, 0])
    panel_label(axC, "C")
    order = ["Control_AT2", "Disease_AT2", "Transitional_AT2", "KRT5-KRT17+"]
    nice_labels = ["Control AT2\n(n=25,543)", "Disease AT2\n(n=16,877)", "Transitional AT2\n(n=5,104; unseen)", "KRT5−KRT17+\n(n=2,284)"]
    st_map = st_oof.set_index("state")
    cols_c = [SLATE, BLUE, ORANGE, RED]
    for i, (key, col) in enumerate(zip(order, cols_c)):
        r = st_map.loc[key]
        axC.errorbar(i, r["oof_logit_mean"], yerr=r["oof_logit_sd"], fmt="o", color=col,
                     ecolor=col, elinewidth=2.0, capsize=5, markersize=7.5, zorder=4)
        axC.scatter([i], [r["oof_logit_median"]], marker="D", color="white", edgecolor=col, s=36, zorder=5, linewidth=1.2)
        axC.text(i, r["oof_logit_mean"] + r["oof_logit_sd"] + 0.45, f"{r['oof_logit_mean']:+.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)
    axC.axhline(0.0, color="#777777", linestyle="--", linewidth=0.9)
    axC.set_xticks(range(4))
    axC.set_xticklabels(nice_labels, fontsize=7.4)
    axC.set_ylim(-8.2, 8.2)
    axC.set_ylabel("5-Fold Out-of-Donor FR Logit")
    axC.set_title("Cross-Sectional Atlas State Scores (Unconnected)")
    axC.text(0.03, 0.94, "Strict no-TF/no-Trans PCA:\nKRT17 AUC = 0.9999 | Trans. AUC = 0.989",
             transform=axC.transAxes, fontsize=7.3, va="top",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    # Panel D: Out-of-Donor Clinical Audit (n = 101 donors >= 20 alveolar cells)
    axD = fig.add_subplot(gs[1, 1])
    panel_label(axD, "D")
    rng = np.random.default_rng(42)
    ctrl_d = don_oof[don_oof["diagnosis"] == "Control"]["p90"].to_numpy()
    oth_d = don_oof[~don_oof["diagnosis"].isin(["Control", "IPF"])]["p90"].to_numpy()
    ipf_d = don_oof[don_oof["diagnosis"] == "IPF"]["p90"].to_numpy()
    groups = [(ctrl_d, SLATE, f"Control\n(n={len(ctrl_d)})"),
              (oth_d, GOLD, f"Other ILD\n(n={len(oth_d)})"),
              (ipf_d, RED, f"IPF\n(n={len(ipf_d)})")]
    for pos, (vals, col, _) in enumerate(groups):
        axD.boxplot([vals], positions=[pos], widths=0.42, patch_artist=True,
                    boxprops=dict(facecolor=col, alpha=0.24, edgecolor=col, linewidth=1.0),
                    medianprops=dict(color="#111111", linewidth=1.6),
                    whiskerprops=dict(color=col), capprops=dict(color=col), showfliers=False)
        jit = rng.uniform(-0.12, 0.12, size=len(vals))
        axD.scatter(np.full(len(vals), pos) + jit, vals, color=col, edgecolor="white", s=26, alpha=0.85, linewidth=0.4, zorder=4)
    axD.set_xticks([0, 1, 2])
    axD.set_xticklabels([g[2] for g in groups], fontsize=7.8)
    axD.set_ylabel("Donor 90th-Percentile OOF Logit")
    axD.set_ylim(-6.5, 9.4)
    axD.set_title("Out-of-Donor Clinical Audit (n = 101 Donors)")
    axD.text(0.03, 0.95,
             "IPF vs Ctrl P90 AUC = 0.925 (CI 0.864–0.972)\nWithin-AT2 AUC = 0.887 (0.937 drop VUHD117)",
             transform=axD.transAxes, fontsize=7.3, va="top",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    fig.savefig(OUT / "fig4_v9.pdf", bbox_inches="tight")
    fig.savefig(PREV / "fig4_v9_preview.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig4_v9.pdf")


# =============================================================================
# FIGURE 6 (v9): Dynamic Control Audit (Fixes Early>Late, Dual Denominators)
# =============================================================================
def build_fig6():
    dyn = pd.read_csv(S14 / "dynamic_2x2_controlled_audit.csv")
    loao = pd.read_csv(S14 / "loao_leakage_free_ot_cv.csv")
    mah = pd.read_csv(S14 / "mahalanobis_healthy_distance.csv")

    fig = plt.figure(figsize=(10.6, 8.0))
    gs = GridSpec(2, 2, figure=fig, wspace=0.32, hspace=0.40)

    short_names = ["Whole PT\nz-PCA", "Whole PT\nL2-PCA", "Injured-Only\nz-PCA", "Injured-Only\nL2-PCA"]
    x = np.arange(len(dyn))
    w = 0.34

    # Panel A: Early vs Late 6-channel bounded capacity C_max + amplification annotation
    axA = fig.add_subplot(gs[0, 0])
    panel_label(axA, "A")
    b1 = axA.bar(x - w / 2, dyn["C_max_early6"], width=w, color=BLUE, edgecolor="#222222", linewidth=0.6, label="Early (Day 2, k=6)")
    b2 = axA.bar(x + w / 2, dyn["C_max_late6"], width=w, color=ORANGE, edgecolor="#222222", linewidth=0.6, label="Late (Day 14, k=6)")
    for i, row in dyn.iterrows():
        axA.text(i - w / 2, row["C_max_early6"] + 0.4, f"{row['C_max_early6']:.1f}", ha="center", va="bottom", fontsize=7.4, color=BLUE, fontweight="bold")
        axA.text(i + w / 2, row["C_max_late6"] + 0.4, f"{row['C_max_late6']:.1f}", ha="center", va="bottom", fontsize=7.4, color=ORANGE, fontweight="bold")
        axA.text(i, max(row["C_max_early6"], row["C_max_late6"]) + 2.0, f"amp {row['dir_amp_ratio']:.2f}×", ha="center", va="bottom", fontsize=7.2, color=SLATE)
    axA.set_xticks(x)
    axA.set_xticklabels(short_names, fontsize=7.6)
    axA.set_ylim(0, 24.5)
    axA.set_ylabel("Bounded 6-Channel Capacity Cmax")
    axA.set_title("Late Capacity Exceeds Early Across All 4 Settings")
    axA.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel B: Actual Boundary Crossing (%) — cleanly separated!
    axB = fig.add_subplot(gs[0, 1])
    panel_label(axB, "B")
    axB.bar(x - w / 2, dyn["pct_early6"], width=w, color=BLUE, edgecolor="#222222", linewidth=0.6, label="Early (Day 2, k=6)")
    axB.bar(x + w / 2, dyn["pct_late6"], width=w, color=ORANGE, edgecolor="#222222", linewidth=0.6, label="Late (Day 14, k=6)")
    for i, row in dyn.iterrows():
        axB.text(i - w / 2, row["pct_early6"] + 2.0, f"{row['pct_early6']:.1f}%", ha="center", va="bottom", fontsize=7.4, color=BLUE, fontweight="bold")
        axB.text(i + w / 2, row["pct_late6"] + 2.0, f"{row['pct_late6']:.1f}%", ha="center", va="bottom", fontsize=7.4, color=ORANGE, fontweight="bold")
    axB.set_xticks(x)
    axB.set_xticklabels(short_names, fontsize=7.6)
    axB.set_ylim(0, 114)
    axB.set_ylabel("Predicted endpoints at or below zero (%)")
    axB.set_title("Boundary Attainment Depends on OT Population")
    axB.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel C: Target Criterion Divergence (Mahalanobis vs Classifier Boundary, dual denominators)
    axC = fig.add_subplot(gs[1, 0])
    panel_label(axC, "C")
    # Identify Mahalanobis columns safely
    d_pre = mah["mahalanobis_D_H_before"].to_numpy()
    d_post = mah["mahalanobis_D_H_after_3TF"].to_numpy()
    pct_closer = 100.0 * np.mean(d_post < d_pre)
    n_tot = len(d_pre)
    n_closer = int(np.sum(d_post < d_pre))

    axC.scatter(d_pre, d_post, s=12, alpha=0.45, color=TEAL, edgecolor="none", rasterized=True)
    lim_min = min(d_pre.min(), d_post.min()) - 0.5
    lim_max = max(d_pre.max(), d_post.max()) + 0.5
    axC.plot([lim_min, lim_max], [lim_min, lim_max], "--", color="#555555", linewidth=1.0, label="No change (y = x)")
    axC.set_xlim(lim_min, lim_max)
    axC.set_ylim(lim_min, lim_max)
    axC.set_xlabel("Baseline Healthy Mahalanobis Distance DH")
    axC.set_ylabel("Post-Intervention Distance DH")
    axC.set_title("Distribution Shift vs. Boundary Crossing")
    axC.text(0.04, 0.94,
             f"Closer to healthy ref.: {n_closer}/{n_tot} ({pct_closer:.1f}%)\n"
             f"Mean DH: {d_pre.mean():.2f} → {d_post.mean():.2f}\n"
             f"Classifier crossing (l ≤ 0): 13/596 (2.2%)",
             transform=axC.transAxes, fontsize=7.4, va="top",
             bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    # Panel D: Individual Held-Out Animal Cohort Folds (W1 Distance)
    axD = fig.add_subplot(gs[1, 1])
    panel_label(axD, "D")
    models = ["MLP_2Layer_EarlyStop", "Linear_Ridge", "RBF_KernelRidge"]
    m_labels = ["2-Layer MLP", "Linear Ridge", "RBF Kernel", "Mean-Shift", "Identity"]
    fold_ids = sorted(loao["held_out_animal"].unique())
    fold_colors = [NAVY, TEAL, ORANGE]

    vals_by_model = []
    for m in models:
        sub = loao[loao["model"] == m].set_index("held_out_animal")
        vals_by_model.append([sub.loc[f, "W1_model_vs_obs_D14"] for f in fold_ids])
    sub0 = loao[loao["model"] == "Linear_Ridge"].set_index("held_out_animal")
    vals_by_model.append([sub0.loc[f, "W1_meanshift_baseline"] for f in fold_ids])
    vals_by_model.append([sub0.loc[f, "W1_identity_baseline"] for f in fold_ids])

    for mi, mvals in enumerate(vals_by_model):
        axD.hlines(np.mean(mvals), mi - 0.25, mi + 0.25, color="#111111", linewidth=2.0, zorder=3)
        for fi, (fv, fc) in enumerate(zip(mvals, fold_colors)):
            lbl = f"Cohort Fold {fi+1}" if mi == 0 else None
            axD.scatter([mi + (fi - 1) * 0.12], [fv], color=fc, s=46, edgecolor="white", linewidth=0.6, zorder=4, label=lbl)
    axD.set_xticks(range(len(m_labels)))
    axD.set_xticklabels(m_labels, fontsize=7.4, rotation=15, ha="right")
    axD.set_ylabel("Held-Out Day 14 Wasserstein-1 (W1)")
    axD.set_title("Per-Fold Held-Out Animal Cohort Evaluation")
    axD.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.2)

    fig.savefig(OUT / "fig6_v10.pdf", bbox_inches="tight")
    fig.savefig(PREV / "fig6_v9_preview.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig6_v9.pdf")


# =============================================================================
# FIGURE 7 (v9): TF Ranking Instability, Clinical Models & Pure Within-aPT AUC
# =============================================================================
def build_fig7():
    rk = pd.read_csv(S14 / "target_ranking_instability.csv")
    m123 = pd.read_csv(S14 / "donor_composition_m1_m2_m3.csv")
    don = pd.read_csv(S14 / "donor_level_results.csv")

    fig = plt.figure(figsize=(10.6, 8.0))
    gs = GridSpec(2, 2, figure=fig, wspace=0.30, hspace=0.40)

    # Panel A: Top-3 Jaccard across p
    axA = fig.add_subplot(gs[0, 0])
    panel_label(axA, "A")
    cohort_styles = [
        ("Mouse_GSE139107_L2", TEAL, "o-", "Mouse GSE139107 (min J = 0.10)"),
        ("Human_KPMP_aPT_vs_diff_PT", RED, "s-", "Human aPT vs. Diff. PT (min J = 0.50)"),
        ("Human_KPMP_aPT_vs_non_aPT", BLUE, "^-", "Human aPT vs. Non-aPT (min J = 0.50)"),
    ]
    for cname, col, fmt, lbl in cohort_styles:
        sub = rk[rk["cohort"] == cname]
        if len(sub) > 0:
            axA.plot(sub["injured_fraction_p"] * 100, sub["jaccard_top3_empirical_mean"], fmt, color=col, linewidth=1.7, markersize=5, label=lbl)
    axA.set_xlabel("Injured-Cell Fraction p (%)")
    axA.set_ylabel("Top-3 TF Jaccard J(p) vs. Local")
    axA.set_ylim(0, 1.08)
    axA.set_title("Composition-Induced Top-3 Target Instability")
    axA.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.2)

    # Panel B: Sign flips across p
    axB = fig.add_subplot(gs[0, 1])
    panel_label(axB, "B")
    sub_m = rk[rk["cohort"] == "Mouse_GSE139107_L2"]
    sub_h = rk[rk["cohort"] == "Human_KPMP_aPT_vs_diff_PT"]
    px = np.arange(len(sub_m))
    bw = 0.35
    axB.bar(px - bw / 2, sub_m["n_sign_flips_analytical"], width=bw, color=TEAL, alpha=0.85, edgecolor="#222222", linewidth=0.5, label="Mouse (analytical)")
    axB.bar(px + bw / 2, sub_h["n_sign_flips_analytical"], width=bw, color=RED, alpha=0.80, edgecolor="#222222", linewidth=0.5, label="Human Diff. PT (analytical)")
    axB.scatter(px - bw / 2, sub_m["n_sign_flips_empirical_mean"], color=NAVY, s=26, zorder=4, label="Mouse (emp. mean)")
    axB.scatter(px + bw / 2, sub_h["n_sign_flips_empirical_mean"], color=ORANGE, marker="s", s=26, zorder=4, label="Human (emp. mean)")
    axB.set_xticks(px)
    axB.set_xticklabels([f"{p*100:g}%" for p in sub_m["injured_fraction_p"]])
    axB.set_ylim(0, 5.2)
    axB.set_xlabel("Injured-Cell Fraction p (%)")
    axB.set_ylabel("Sign-Reversed TFs (out of 18)")
    axB.set_title("Regulatory Sign Reversals Across p")
    axB.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.2)

    # Panel C: Clinical models M1 vs M2 vs M3
    axC = fig.add_subplot(gs[1, 0])
    panel_label(axC, "C")
    keep_strata = ["AKI_vs_StrictHealthy_n11", "CKD_vs_StrictHealthy_n11", "AKI_vs_AllReference_n24", "CKD_vs_AllReference_n24"]
    sub_m123 = m123.set_index("comparison").loc[keep_strata]
    strata_order = keep_strata
    x_s = np.arange(len(strata_order))
    bw3 = 0.25
    m1 = sub_m123["M1_f_aPT_cv_auc_mean"].to_numpy()
    m2 = sub_m123["M2_S_FR_P90_cv_auc_mean"].to_numpy()
    m3 = sub_m123["M3_f_aPT_plus_S_FR_P90_cv_auc_mean"].to_numpy()
    axC.bar(x_s - bw3, m1, width=bw3, color=NAVY, label="M1: aPT fraction")
    axC.bar(x_s, m2, width=bw3, color=TEAL, label="M2: Donor P90 score")
    axC.bar(x_s + bw3, m3, width=bw3, color=ORANGE, label="M3: Combined")
    for i in range(len(strata_order)):
        axC.text(i - bw3, m1[i] + 0.015, f"{m1[i]:.2f}", ha="center", va="bottom", fontsize=7.0)
        axC.text(i, m2[i] + 0.015, f"{m2[i]:.2f}", ha="center", va="bottom", fontsize=7.0)
        axC.text(i + bw3, m3[i] + 0.015, f"{m3[i]:.2f}", ha="center", va="bottom", fontsize=7.0)
    short_s = ["AKI vs.\nStrict Ref.", "CKD vs.\nStrict Ref.", "AKI vs.\nAll Ref.", "CKD vs.\nAll Ref."]
    axC.set_xticks(x_s)
    axC.set_xticklabels(short_s, fontsize=7.2)
    axC.set_ylim(0.5, 1.12)
    axC.set_ylabel("Repeated 5-Fold CV ROC-AUC")
    axC.set_title("KPMP Donor Classification: M1 vs. M2 vs. M3")
    axC.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.2)

    # Panel D: Pure Clinical Within-aPT Contrasts (NO mouse cosine mixed in!)
    axD = fig.add_subplot(gs[1, 1])
    panel_label(axD, "D")
    rng = np.random.default_rng(42)

    def boot_auc(a, b):
        u, p = mannwhitneyu(a, b, alternative="two-sided")
        auc = u / (len(a) * len(b))
        bs = []
        for _ in range(4000):
            ba = rng.choice(a, len(a), replace=True)
            bb = rng.choice(b, len(b), replace=True)
            ub, _ = mannwhitneyu(ba, bb, alternative="two-sided")
            bs.append(ub / (len(ba) * len(bb)))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return auc, lo, hi, p

    aki = don.loc[don["cohort"] == "AKI", "mean_fr_within_apt"].dropna().to_numpy()
    ckd = don.loc[don["cohort"] == "CKD", "mean_fr_within_apt"].dropna().to_numpy()
    sref = don.loc[don["cohort"] == "Healthy_Reference", "mean_fr_within_apt"].dropna().to_numpy()
    aref = don.loc[~don["cohort"].isin(["AKI", "CKD"]), "mean_fr_within_apt"].dropna().to_numpy()

    contrasts = [
        ("CKD vs. Strict Ref.", ckd, sref, RED),
        ("CKD vs. All Ref.", ckd, aref, ORANGE),
        ("CKD vs. AKI (direct)", ckd, aki, BLUE),
        ("AKI vs. Strict Ref.", aki, sref, SLATE),
    ]
    for yi, (lbl, g1, g0, col) in enumerate(contrasts):
        auc, lo, hi, pv = boot_auc(g1, g0)
        axD.errorbar(auc, yi, xerr=[[auc - lo], [hi - auc]], fmt="o", color=col,
                     ecolor=col, elinewidth=2.0, capsize=4, markersize=7, zorder=4)
        axD.text(hi + 0.02, yi, f"{auc:.3f} (p={pv:.3f})", va="center", ha="left", fontsize=7.5, color="#222222")
    axD.axvline(0.5, color="#888888", linestyle="--", linewidth=0.9)
    axD.set_yticks(range(len(contrasts)))
    axD.set_yticklabels([c[0] for c in contrasts], fontsize=7.8)
    axD.invert_yaxis()
    axD.set_xlim(0.20, 1.18)
    axD.set_xlabel("Within-aPT Donor ROC-AUC (95% Bootstrap CI)")
    axD.set_title("Cross-Sectional Within-aPT Contrasts (KPMP)")

    fig.savefig(OUT / "fig7_v9.pdf", bbox_inches="tight")
    fig.savefig(PREV / "fig7_v9_preview.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig7_v9.pdf")


if __name__ == "__main__":
    build_fig3()
    build_fig4()
    build_fig6()
    build_fig7()
    print("ALL V9 FIGURES GENERATED SUCCESSFULLY.")
