#!/usr/bin/env python3
"""
Stage 24 — Unified, Strictly Leakage-Free Definitive Audit (Fixes ALL V15 Tier-1 Blockers)
==========================================================================================
Run on Kaggle in the SAME notebook where `stage14-18` and `stage23` ran
(inputs: `kpmp_pt_stage0_clean.h5ad` and `mouse_iri_pt_stage1_clean.h5ad`).

Produces ONE archive: `/kaggle/working/stage24_clean_outputs.zip` containing:
  1. `auditB_dual_pipeline_decomposition.csv` & `auditB_dual_pipeline_summary.csv`
     -> Runs BOTH TF specifications under identical conditions:
          * Primary (`pre_l2`):  TF expression X extracted BEFORE row-wise L2 norm (matches Stage 14-18 & Figs. 2-3).
          * Sensitivity (`post_l2`): TF expression X extracted AFTER row-wise L2 norm.
        Asserts exact Sherman-Morrison Eq. (4) agreement (< 1e-10) on every cohort/fraction,
        exports g(1), g_bar(p), g_pred(p), delta(p), lam_1, lam_p, analytical capacity ratio,
        and exact W / U / Cancelled / Final / Uniquely-Rank1 sign-flip counts (tol = 1e-12).
  2. `auditA_leakfree_donor_ranking_raw.csv`, `auditA_leakfree_donor_ranking_summary.csv`,
     `auditA_reference_stability.csv`, & `auditA_split_manifest.csv`
     -> Strictly leakage-free 30-split 50/50 KPMP donor benchmark (39 Reference vs 40 Estimation donors).
        TF standard deviations are fitted EXCLUSIVELY on Estimation Donors (zero Reference Donor
        information enters scaling) and applied identically to both halves.
        Evaluates all 40 settings (n_I x n_H x 2 strata) for BOTH `pre_l2` and `post_l2`, including:
          * Focal-only (stratified), Pooled (n_I + n_H), and H-only (reference-only baseline)
          * Exact wins / ties / losses, median paired delta_J, nominal & Holm-adjusted Wilcoxon p
          * Full-18-TF Spearman rho and mean sign disagreements
          * Split-half aPT reference-vs-reference agreement (target stability benchmark)
  3. `auditC_leakfree_log_mse_raw.csv` & `auditC_leakfree_log_mse_summary.csv`
     -> Strictly leakage-free 30-split 50/50 KPMP out-of-donor log-ratio MSE decomposition
        (TF SDs fitted EXCLUSIVELY on Training Donors).
        Exports ALL 150 per-split rows AND summaries for BOTH:
          * Analytical train-moment vs analytical test-moment log-ratio MSE
          * Direct Fig. 2D empirical test-curve log-ratio MSE (5-seed N=1000 mixtures on test donors)
        Reports MSE_num, MSE_den, cross_term, MSE_total, D/(N+D), D/Total, centered variances,
        squared log-biases, error correlation r, AND raw-scale Fig. 2D R^2 with vs without
        oracle test-denominator substitution.
"""

from __future__ import annotations

import glob
import os
import shutil
import tempfile
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr, wilcoxon
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

try:
    import anndata as ad
except ImportError as exc:
    raise ImportError("Run `!pip install -q anndata` first, then run this script.") from exc

# =============================================================================
# CONFIGURATION
# =============================================================================
SEED = 42
N_PCS = 30
U_MAX = 2.0
ALPHA_RATIO = 0.05
N_SPLITS = 30
N_MIX_CELLS = 1000
N_EMP_SEEDS = 5
SIGN_TOL = 1e-12
N_I_GRID = [25, 50, 100, 250, 500]
N_H_GRID = [250, 500, 1000, 2000]
P_GRID = [0.025, 0.10, 0.25, 0.50, 0.75, 1.00]

CANDIDATE_TFS = [
    "HNF4A", "HNF4G", "PPARA", "ESRRG", "ESRRA", "PPARGC1A", "NR1H4", "MAF",
    "GATA3", "KLF15", "NFAT5", "CREB5", "NFKB1", "NFKB2", "RELB", "RELA",
    "KLF6", "GLIS3", "HIVEP2", "RREB1", "SOX9", "SOX4", "JUN", "JUNB",
    "FOS", "FOSL1", "FOSL2", "ATF3", "STAT3", "BACH1", "TEAD1", "WWTR1",
    "SMAD3", "EGR1",
]


def find_input_file(pattern: str) -> str:
    for root in ["/kaggle/input", "/kaggle/working", "."]:
        hits = glob.glob(f"{root}/**/{pattern}", recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(f"Could not locate {pattern}")


def to_dense_float(X) -> np.ndarray:
    return X.toarray().astype(np.float64) if sp.issparse(X) else np.asarray(X, dtype=np.float64)


def l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def standardize_from_fit(X_fit: np.ndarray, X_apply: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X_fit.mean(axis=0, keepdims=True)
    sd = X_fit.std(axis=0, keepdims=True) + 1e-8
    return (X_apply - mu) / sd, sd.ravel()


def fit_ridge_gain(X_tf: np.ndarray, Z_state: np.ndarray, w: np.ndarray, alpha_ratio: float = ALPHA_RATIO) -> np.ndarray:
    Xc = X_tf - X_tf.mean(axis=0, keepdims=True)
    Zc = Z_state - Z_state.mean(axis=0, keepdims=True)
    XtX = Xc.T @ Xc
    alpha_eff = alpha_ratio * float(np.mean(np.diag(XtX)))
    B = np.linalg.solve(XtX + alpha_eff * np.eye(Xc.shape[1]), Xc.T @ Zc).T
    return B.T @ w


def topk_set(g_vec: np.ndarray, k: int = 3) -> set[int]:
    return set(np.argsort(np.abs(g_vec))[::-1][:k].tolist())


def jaccard_sim(s1: set[int], s2: set[int]) -> float:
    return float(len(s1 & s2) / len(s1 | s2)) if (s1 | s2) else 1.0


def cmax_from_g(g_vec: np.ndarray, k: int = 3, u_max: float = U_MAX) -> float:
    return float(u_max * np.sum(np.sort(np.abs(g_vec))[::-1][:k]))


def analytical_moments(X_tf: np.ndarray, Z_state: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mu_x = X_tf.mean(axis=0)
    mu_z = Z_state.mean(axis=0)
    Xc = X_tf - mu_x
    Zc = Z_state - mu_z
    n = X_tf.shape[0]
    Sxx = (Xc.T @ Xc) / n
    Szx = (Zc.T @ Xc) / n
    return mu_x, mu_z, Sxx, Szx


def proposition2_gains(
    X_H: np.ndarray, Z_H: np.ndarray,
    X_I: np.ndarray, Z_I: np.ndarray,
    w: np.ndarray, p: float, alpha_ratio: float = ALPHA_RATIO,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return (g_1, g_bar, g_pred, delta, lam_1, lam_p) and assert exact Eq. (4) Sherman-Morrison identity."""
    mu_xh, mu_zh, Sxx_h, Szx_h = analytical_moments(X_H, Z_H)
    mu_xi, mu_zi, Sxx_i, Szx_i = analytical_moments(X_I, Z_I)
    q = X_H.shape[1]

    lam_1 = alpha_ratio * float(np.mean(np.diag(Sxx_i)))
    g_1 = (Szx_i @ np.linalg.inv(Sxx_i + lam_1 * np.eye(q))).T @ w

    Sxx_bar = (1.0 - p) * Sxx_h + p * Sxx_i
    Szx_bar = (1.0 - p) * Szx_h + p * Szx_i

    dx = mu_xi - mu_xh
    dz = mu_zi - mu_zh
    gamma = p * (1.0 - p)
    Sxx_p = Sxx_bar + gamma * np.outer(dx, dx)
    Szx_p = Szx_bar + gamma * np.outer(dz, dx)

    lam_p = alpha_ratio * float(np.mean(np.diag(Sxx_p)))
    A_inv = np.linalg.inv(Sxx_bar + lam_p * np.eye(q))
    g_bar = (Szx_bar @ A_inv).T @ w
    g_pred = (Szx_p @ np.linalg.inv(Sxx_p + lam_p * np.eye(q))).T @ w

    # Exact Proposition 2 / Eq. (4) Sherman-Morrison verification
    d_l = float(w @ dz)
    A_inv_dx = A_inv @ dx
    delta_sm = (gamma * (d_l - float(dx @ g_bar)) / (1.0 + gamma * float(dx @ A_inv_dx))) * A_inv_dx
    g_sm = g_bar + delta_sm
    max_err = float(np.max(np.abs(g_pred - g_sm)))
    assert max_err < 1e-10, f"Eq. (4) Sherman-Morrison discrepancy: {max_err:.3e}"

    return g_1, g_bar, g_pred, delta_sm, lam_1, lam_p


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def safe_wilcoxon_p(diffs: np.ndarray) -> float:
    nz = diffs[np.abs(diffs) > 1e-12]
    if len(nz) == 0:
        return 1.0
    return float(wilcoxon(nz, alternative="two-sided").pvalue)


def main() -> None:
    WORK_ROOT = "/kaggle/working" if os.path.exists("/kaggle/working") else "."
    OUT_DIR = tempfile.mkdtemp(prefix="stage24_", dir=WORK_ROOT)
    print(f"[INIT] Output directory: {OUT_DIR}")

    # =========================================================================
    # 1. LOAD DATASETS & FROZEN MOUSE L2-PCA MODEL
    # =========================================================================
    print("[1/4] Loading Mouse IRI and Human KPMP H5AD datasets...")
    kpmp_path = find_input_file("kpmp_pt_stage0_clean.h5ad")
    mouse_path = find_input_file("mouse_iri_pt_stage1_clean.h5ad")
    adata_h = ad.read_h5ad(kpmp_path)
    adata_m = ad.read_h5ad(mouse_path)

    h_var_upper = {g.upper(): g for g in adata_h.var_names}
    m_var_upper = {g.upper(): g for g in adata_m.var_names}
    shared_upper = sorted(set(h_var_upper.keys()) & set(m_var_upper.keys()))
    shared_tfs = [tf for tf in CANDIDATE_TFS if tf in shared_upper]
    tf_idx = [shared_upper.index(tf) for tf in shared_tfs]

    Xm_raw = to_dense_float(adata_m[:, [m_var_upper[g] for g in shared_upper]].X)
    Xh_raw = to_dense_float(adata_h[:, [h_var_upper[g] for g in shared_upper]].X)

    Xm_l2 = l2_normalize_rows(Xm_raw)
    Xh_l2 = l2_normalize_rows(Xh_raw)
    mu_m_l2 = Xm_l2.mean(axis=0, keepdims=True)
    pca_l2 = PCA(n_components=N_PCS, random_state=SEED)
    Zm_l2 = pca_l2.fit_transform(Xm_l2 - mu_m_l2)
    Zh_l2 = pca_l2.transform(Xh_l2 - mu_m_l2)

    m_ct = adata_m.obs["celltype"].astype(str).values
    m_grp = adata_m.obs["Group"].astype(str).values
    m_train_h = np.isin(m_ct, ["PTS1", "PTS2", "PTS3"]) & (m_grp == "Control")
    m_train_fr = m_ct == "NewPT2"
    m_train_mask = m_train_h | m_train_fr

    clf_l2 = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED)
    clf_l2.fit(Zm_l2[m_train_mask], m_train_fr[m_train_mask].astype(int))
    w_l2 = clf_l2.coef_[0]

    h_sub = adata_h.obs["subclass.l2"].astype(str).values
    h_donors = adata_h.obs["donor_id"].astype(str).values
    unique_donors = np.array(sorted(np.unique(h_donors)))
    is_apt = h_sub == "aPT"
    is_diff_pt = np.isin(h_sub, ["PT-S1", "PT-S2", "PT-S3"])
    is_non_apt = ~is_apt

    # Two explicit TF specifications (unstandardized raw values before cohort/split scaling)
    TF_SPECS = {
        "pre_l2":  (Xm_raw[:, tf_idx], Xh_raw[:, tf_idx]),   # PRIMARY: matches Stage 14-18 & Figs. 2-3
        "post_l2": (Xm_l2[:, tf_idx],  Xh_l2[:, tf_idx]),    # SENSITIVITY: post row-wise L2 norm
    }
    print(f"  Loaded KPMP ({adata_h.n_obs:,} cells, {len(unique_donors)} donors) & Mouse ({adata_m.n_obs:,} cells) | {len(shared_tfs)} TFs")

    # =========================================================================
    # 2. AUDIT B — DUAL-PIPELINE SIGN-FLIP & CAPACITY RECONCILIATION (TIER-1 #1)
    # =========================================================================
    print("\n[2/4] Running Audit B: Dual-pipeline Proposition 2 decomposition (pre_l2 vs post_l2)...")
    rows_b = []
    summary_b = []

    for spec_name, (Xm_unscaled, Xh_unscaled) in TF_SPECS.items():
        Xm_std, _ = standardize_from_fit(Xm_unscaled, Xm_unscaled)
        Xh_std, _ = standardize_from_fit(Xh_unscaled, Xh_unscaled)

        cohorts_b = [
            ("Mouse_GSE139107", Xm_std[m_train_h], Zm_l2[m_train_h], Xm_std[m_train_fr], Zm_l2[m_train_fr]),
            ("KPMP_aPT_vs_diff_PT", Xh_std[is_diff_pt], Zh_l2[is_diff_pt], Xh_std[is_apt], Zh_l2[is_apt]),
            ("KPMP_aPT_vs_non_aPT", Xh_std[is_non_apt], Zh_l2[is_non_apt], Xh_std[is_apt], Zh_l2[is_apt]),
        ]

        for cohort_name, XH, ZH, XI, ZI in cohorts_b:
            for p in P_GRID:
                g_1, g_bar, g_pred, delta, lam_1, lam_p = proposition2_gains(XH, ZH, XI, ZI, w_l2, p)
                c_local = cmax_from_g(g_1)
                c_bar = cmax_from_g(g_bar)
                c_pred = cmax_from_g(g_pred)
                ratio_pred = c_pred / c_local
                ratio_bar = c_bar / c_local
                s3_local = topk_set(g_1, 3)
                s3_pred = topk_set(g_pred, 3)
                j_top3 = jaccard_sim(s3_local, s3_pred)

                w_flips, u_flips, cancelled, final_flips, uniq_r1 = [], [], [], [], []
                for j, tf in enumerate(shared_tfs):
                    W = bool((g_bar[j] * g_1[j]) < -SIGN_TOL)
                    U = bool((g_pred[j] * g_bar[j]) < -SIGN_TOL)
                    F = bool((g_pred[j] * g_1[j]) < -SIGN_TOL)
                    strict_within_agree = bool((g_bar[j] * g_1[j]) > SIGN_TOL)
                    C = bool(W and U and (not F))
                    UR1 = bool(strict_within_agree and F)
                    if W: w_flips.append(tf)
                    if U: u_flips.append(tf)
                    if C: cancelled.append(tf)
                    if F: final_flips.append(tf)
                    if UR1: uniq_r1.append(tf)
                    rows_b.append({
                        "tf_spec": spec_name,
                        "cohort": cohort_name,
                        "p": p,
                        "tf": tf,
                        "g_local": float(g_1[j]),
                        "g_bar_within": float(g_bar[j]),
                        "delta_rank1": float(delta[j]),
                        "g_pooled": float(g_pred[j]),
                        "lam_1": float(lam_1),
                        "lam_p": float(lam_p),
                        "W_within_flip": W,
                        "U_rank1_flip": U,
                        "cancelled_flip": C,
                        "F_final_flip": F,
                        "uniquely_rank1": UR1,
                    })

                summary_b.append({
                    "tf_spec": spec_name,
                    "cohort": cohort_name,
                    "p": p,
                    "c_ratio_pooled": float(ratio_pred),
                    "c_ratio_within": float(ratio_bar),
                    "top3_jaccard": float(j_top3),
                    "top3_local": ",".join(shared_tfs[i] for i in sorted(s3_local)),
                    "top3_pooled": ",".join(shared_tfs[i] for i in sorted(s3_pred)),
                    "n_W_within": len(w_flips),
                    "n_U_update": len(u_flips),
                    "n_cancelled": len(cancelled),
                    "n_F_final": len(final_flips),
                    "n_uniquely_rank1": len(uniq_r1),
                    "tfs_final": ",".join(final_flips),
                    "tfs_within": ",".join(w_flips),
                    "tfs_uniquely_rank1": ",".join(uniq_r1),
                })

    df_b_raw = pd.DataFrame(rows_b)
    df_b_sum = pd.DataFrame(summary_b)
    df_b_raw.to_csv(os.path.join(OUT_DIR, "auditB_dual_pipeline_decomposition.csv"), index=False)
    df_b_sum.to_csv(os.path.join(OUT_DIR, "auditB_dual_pipeline_summary.csv"), index=False)

    print("  Audit B reconciliation (p=0.025 and p=0.50):")
    print(df_b_sum[df_b_sum["p"].isin([0.025, 0.50])][
        ["tf_spec", "cohort", "p", "c_ratio_pooled", "n_F_final", "tfs_final", "tfs_uniquely_rank1"]
    ].to_string(index=False))

    # =========================================================================
    # 3. AUDIT A — STRICTLY LEAKAGE-FREE INDEPENDENT DONOR BENCHMARK
    # =========================================================================
    print("\n[3/4] Running Audit A: Strictly leakage-free 50/50 donor-split benchmark (30 splits)...")
    strata_h = [
        ("KPMP_aPT_vs_diff_PT", is_diff_pt),
        ("KPMP_aPT_vs_non_aPT", is_non_apt),
    ]

    # Pre-generate IDENTICAL 30 donor splits across both TF specs & strata
    rng_splits = np.random.default_rng(SEED)
    split_defs = []
    manifest_rows = []
    for s in range(N_SPLITS):
        perm_d = rng_splits.permutation(unique_donors)
        half = len(unique_donors) // 2
        ref_d = sorted(perm_d[:half].tolist())
        est_d = sorted(perm_d[half:].tolist())
        split_defs.append((set(ref_d), set(est_d)))
        manifest_rows.append({
            "split": s,
            "n_ref_donors": len(ref_d),
            "n_est_donors": len(est_d),
            "ref_donors": ";".join(ref_d),
            "est_donors": ";".join(est_d),
        })
    pd.DataFrame(manifest_rows).to_csv(os.path.join(OUT_DIR, "auditA_split_manifest.csv"), index=False)

    raw_rows_a = []
    ref_stability_rows = []

    for spec_name, (_, Xh_unscaled) in TF_SPECS.items():
        rng = np.random.default_rng(SEED + (0 if spec_name == "pre_l2" else 1000))

        # Split-half aPT reference-vs-reference stability
        for s_idx, (ref_donors, est_donors) in enumerate(split_defs):
            in_ref = np.isin(h_donors, list(ref_donors))
            in_est = np.isin(h_donors, list(est_donors))
            Xh_scaled_all, _ = standardize_from_fit(Xh_unscaled[in_est], Xh_unscaled)

            ref_I_idx = np.where(in_ref & is_apt)[0]
            est_I_idx = np.where(in_est & is_apt)[0]
            g_ref_half = fit_ridge_gain(Xh_scaled_all[ref_I_idx], Zh_l2[ref_I_idx], w_l2)
            g_est_half = fit_ridge_gain(Xh_scaled_all[est_I_idx], Zh_l2[est_I_idx], w_l2)
            ref_stability_rows.append({
                "tf_spec": spec_name,
                "split": s_idx,
                "n_apt_ref": len(ref_I_idx),
                "n_apt_est": len(est_I_idx),
                "J_ref_vs_est_full": jaccard_sim(topk_set(g_ref_half, 3), topk_set(g_est_half, 3)),
                "rho_ref_vs_est_full": float(spearmanr(np.abs(g_ref_half), np.abs(g_est_half)).statistic),
                "flips_ref_vs_est_full": int(np.sum((g_ref_half * g_est_half) < -SIGN_TOL)),
            })

        for stratum_name, healthy_mask in strata_h:
            for s_idx, (ref_donors, est_donors) in enumerate(split_defs):
                in_ref = np.isin(h_donors, list(ref_donors))
                in_est = np.isin(h_donors, list(est_donors))

                # STRICT LEAKAGE-FREE SCALING: fit mean/SD ONLY on Estimation Donors
                Xh_scaled_all, _ = standardize_from_fit(Xh_unscaled[in_est], Xh_unscaled)

                ref_I_idx = np.where(in_ref & is_apt)[0]
                g_ref = fit_ridge_gain(Xh_scaled_all[ref_I_idx], Zh_l2[ref_I_idx], w_l2)
                s3_ref = topk_set(g_ref, 3)

                est_I_pool = np.where(in_est & is_apt)[0]
                est_H_pool = np.where(in_est & healthy_mask)[0]

                for n_I in N_I_GRID:
                    idx_I = rng.choice(est_I_pool, size=n_I, replace=(n_I > len(est_I_pool)))
                    g_strat = fit_ridge_gain(Xh_scaled_all[idx_I], Zh_l2[idx_I], w_l2)
                    j_strat = jaccard_sim(topk_set(g_strat, 3), s3_ref)
                    rho_strat = float(spearmanr(np.abs(g_strat), np.abs(g_ref)).statistic)
                    flips_strat = int(np.sum((g_strat * g_ref) < -SIGN_TOL))

                    for n_H in N_H_GRID:
                        idx_H = rng.choice(est_H_pool, size=n_H, replace=(n_H > len(est_H_pool)))
                        idx_pool = np.concatenate([idx_I, idx_H])

                        g_pool = fit_ridge_gain(Xh_scaled_all[idx_pool], Zh_l2[idx_pool], w_l2)
                        j_pool = jaccard_sim(topk_set(g_pool, 3), s3_ref)
                        rho_pool = float(spearmanr(np.abs(g_pool), np.abs(g_ref)).statistic)
                        flips_pool = int(np.sum((g_pool * g_ref) < -SIGN_TOL))

                        # H-only comparator baseline
                        g_honly = fit_ridge_gain(Xh_scaled_all[idx_H], Zh_l2[idx_H], w_l2)
                        j_honly = jaccard_sim(topk_set(g_honly, 3), s3_ref)
                        rho_honly = float(spearmanr(np.abs(g_honly), np.abs(g_ref)).statistic)
                        flips_honly = int(np.sum((g_honly * g_ref) < -SIGN_TOL))

                        raw_rows_a.append({
                            "tf_spec": spec_name,
                            "stratum": stratum_name,
                            "split": s_idx,
                            "n_I": n_I,
                            "n_H": n_H,
                            "p_frac": n_I / (n_I + n_H),
                            "J_strat": j_strat,
                            "J_pool": j_pool,
                            "J_honly": j_honly,
                            "delta_J": j_strat - j_pool,
                            "rho_strat": rho_strat,
                            "rho_pool": rho_pool,
                            "rho_honly": rho_honly,
                            "delta_rho": rho_strat - rho_pool,
                            "flips_strat": flips_strat,
                            "flips_pool": flips_pool,
                            "flips_honly": flips_honly,
                        })

    df_a_raw = pd.DataFrame(raw_rows_a)
    df_a_ref = pd.DataFrame(ref_stability_rows)
    df_a_raw.to_csv(os.path.join(OUT_DIR, "auditA_leakfree_donor_ranking_raw.csv"), index=False)
    df_a_ref.to_csv(os.path.join(OUT_DIR, "auditA_reference_stability.csv"), index=False)

    summary_a = []
    for (spec_name, stratum_name, n_I, n_H), grp in df_a_raw.groupby(["tf_spec", "stratum", "n_I", "n_H"]):
        dj = grp["delta_J"].values
        dr = grp["delta_rho"].values
        summary_a.append({
            "tf_spec": spec_name,
            "stratum": stratum_name,
            "n_I": int(n_I),
            "n_H": int(n_H),
            "p_frac": round(n_I / (n_I + n_H), 4),
            "J_strat_mean": float(grp["J_strat"].mean()),
            "J_pool_mean": float(grp["J_pool"].mean()),
            "J_honly_mean": float(grp["J_honly"].mean()),
            "delta_J_mean": float(dj.mean()),
            "delta_J_median": float(np.median(dj)),
            "wins_strat": int(np.sum(dj > 1e-12)),
            "ties": int(np.sum(np.abs(dj) <= 1e-12)),
            "losses_strat": int(np.sum(dj < -1e-12)),
            "wilcoxon_p_J": safe_wilcoxon_p(dj),
            "rho_strat_mean": float(grp["rho_strat"].mean()),
            "rho_pool_mean": float(grp["rho_pool"].mean()),
            "rho_honly_mean": float(grp["rho_honly"].mean()),
            "delta_rho_mean": float(dr.mean()),
            "wilcoxon_p_rho": safe_wilcoxon_p(dr),
            "flips_strat_mean": float(grp["flips_strat"].mean()),
            "flips_pool_mean": float(grp["flips_pool"].mean()),
            "flips_honly_mean": float(grp["flips_honly"].mean()),
        })

    df_a_sum = pd.DataFrame(summary_a)
    df_a_sum["holm_p_J"] = np.nan
    for spec_name, idx in df_a_sum.groupby("tf_spec").groups.items():
        df_a_sum.loc[idx, "holm_p_J"] = holm_adjust(df_a_sum.loc[idx, "wilcoxon_p_J"].values)

    df_a_sum.to_csv(os.path.join(OUT_DIR, "auditA_leakfree_donor_ranking_summary.csv"), index=False)

    print("  Reference-vs-Reference stability (split-half aPT):")
    print(df_a_ref.groupby("tf_spec")[["J_ref_vs_est_full", "rho_ref_vs_est_full", "flips_ref_vs_est_full"]].mean().to_string())
    print("\n  Audit A Primary (pre_l2) key grid (n_H=1000):")
    print(df_a_sum[(df_a_sum["tf_spec"] == "pre_l2") & (df_a_sum["n_H"] == 1000)][
        ["stratum", "n_I", "J_strat_mean", "J_pool_mean", "J_honly_mean", "delta_J_mean", "wins_strat", "ties", "losses_strat", "wilcoxon_p_J", "holm_p_J"]
    ].to_string(index=False))

    # =========================================================================
    # 4. AUDIT C — STRICTLY LEAKAGE-FREE LOG-RATIO MSE & ORACLE FIG. 2D AUDIT
    # =========================================================================
    print("\n[4/4] Running Audit C: Strictly leakage-free log-ratio MSE (Analytical + Empirical Fig. 2D)...")
    raw_rows_c = []
    summary_c = []

    for spec_name, (_, Xh_unscaled) in TF_SPECS.items():
        rng_c = np.random.default_rng(SEED + (500 if spec_name == "pre_l2" else 1500))

        for stratum_name, healthy_mask in strata_h:
            for s_idx, (tr_donors, te_donors) in enumerate(split_defs):
                in_tr = np.isin(h_donors, list(tr_donors))
                in_te = np.isin(h_donors, list(te_donors))

                # STRICT LEAKAGE-FREE SCALING: fit mean/SD ONLY on Training Donors
                Xh_scaled_all, _ = standardize_from_fit(Xh_unscaled[in_tr], Xh_unscaled)

                XH_tr, ZH_tr = Xh_scaled_all[in_tr & healthy_mask], Zh_l2[in_tr & healthy_mask]
                XI_tr, ZI_tr = Xh_scaled_all[in_tr & is_apt], Zh_l2[in_tr & is_apt]
                XH_te, ZH_te = Xh_scaled_all[in_te & healthy_mask], Zh_l2[in_te & healthy_mask]
                XI_te, ZI_te = Xh_scaled_all[in_te & is_apt], Zh_l2[in_te & is_apt]

                g1_tr, _, _, _, _, _ = proposition2_gains(XH_tr, ZH_tr, XI_tr, ZI_tr, w_l2, 1.0)
                g1_te, _, _, _, _, _ = proposition2_gains(XH_te, ZH_te, XI_te, ZI_te, w_l2, 1.0)
                c_den_tr = cmax_from_g(g1_tr)
                c_den_te = cmax_from_g(g1_te)
                e_den = float(np.log(c_den_tr / c_den_te))

                for p in P_GRID[:-1]:
                    _, _, gp_tr, _, _, _ = proposition2_gains(XH_tr, ZH_tr, XI_tr, ZI_tr, w_l2, p)
                    _, _, gp_te, _, _, _ = proposition2_gains(XH_te, ZH_te, XI_te, ZI_te, w_l2, p)
                    c_num_tr = cmax_from_g(gp_tr)
                    c_num_te_anal = cmax_from_g(gp_te)

                    # Direct Fig. 2D empirical test mixture numerator (5-seed N=1000)
                    n_i_draw = max(1, int(round(p * N_MIX_CELLS)))
                    n_h_draw = N_MIX_CELLS - n_i_draw
                    emp_c_vals = []
                    for _ in range(N_EMP_SEEDS):
                        i_idx = rng_c.choice(len(XI_te), size=n_i_draw, replace=(n_i_draw > len(XI_te)))
                        h_idx = rng_c.choice(len(XH_te), size=n_h_draw, replace=(n_h_draw > len(XH_te)))
                        X_mix = np.vstack([XI_te[i_idx], XH_te[h_idx]])
                        Z_mix = np.vstack([ZI_te[i_idx], ZH_te[h_idx]])
                        emp_c_vals.append(cmax_from_g(fit_ridge_gain(X_mix, Z_mix, w_l2)))
                    c_num_te_emp = float(np.mean(emp_c_vals))

                    e_num_anal = float(np.log(c_num_tr / c_num_te_anal))
                    e_num_emp = float(np.log(c_num_tr / c_num_te_emp))

                    raw_rows_c.append({
                        "tf_spec": spec_name,
                        "stratum": stratum_name,
                        "split": s_idx,
                        "p": p,
                        "c_num_tr": c_num_tr,
                        "c_num_te_anal": c_num_te_anal,
                        "c_num_te_emp": c_num_te_emp,
                        "c_den_tr": c_den_tr,
                        "c_den_te": c_den_te,
                        "R_pred_train_den": c_num_tr / c_den_tr,
                        "R_pred_oracle_test_den": c_num_tr / c_den_te,
                        "R_obs_anal": c_num_te_anal / c_den_te,
                        "R_obs_emp": c_num_te_emp / c_den_te,
                        "e_num_anal": e_num_anal,
                        "e_num_emp": e_num_emp,
                        "e_den": e_den,
                        "e_ratio_anal": e_num_anal - e_den,
                        "e_ratio_emp": e_num_emp - e_den,
                    })

    df_c_raw = pd.DataFrame(raw_rows_c)
    df_c_raw.to_csv(os.path.join(OUT_DIR, "auditC_leakfree_log_mse_raw.csv"), index=False)

    for (spec_name, stratum_name), grp in df_c_raw.groupby(["tf_spec", "stratum"]):
        for mode, col_num, col_rat, col_obs in [
            ("analytical_vs_analytical", "e_num_anal", "e_ratio_anal", "R_obs_anal"),
            ("analytical_vs_empirical_fig2d", "e_num_emp", "e_ratio_emp", "R_obs_emp"),
        ]:
            a = grp[col_num].values
            b = grp["e_den"].values
            r_err = grp[col_rat].values
            mse_num = float(np.mean(a ** 2))
            mse_den = float(np.mean(b ** 2))
            cross = float(-2.0 * np.mean(a * b))
            mse_tot = float(np.mean(r_err ** 2))
            assert abs(mse_tot - (mse_num + mse_den + cross)) < 1e-12

            # Per-split raw-scale R^2 with train denominator vs oracle test denominator
            r2_train_list, r2_oracle_list = [], []
            for _, sgrp in grp.groupby("split"):
                y_obs = sgrp[col_obs].values
                ss_tot = float(np.sum((y_obs - y_obs.mean()) ** 2))
                if ss_tot > 1e-12:
                    r2_train_list.append(1.0 - float(np.sum((y_obs - sgrp["R_pred_train_den"].values) ** 2)) / ss_tot)
                    r2_oracle_list.append(1.0 - float(np.sum((y_obs - sgrp["R_pred_oracle_test_den"].values) ** 2)) / ss_tot)

            summary_c.append({
                "tf_spec": spec_name,
                "stratum": stratum_name,
                "mode": mode,
                "n_evals": len(grp),
                "MSE_log_num": mse_num,
                "MSE_log_den": mse_den,
                "cross_term_minus2_Eab": cross,
                "MSE_log_ratio_total": mse_tot,
                "den_share_over_N_plus_D": mse_den / (mse_num + mse_den),
                "den_share_over_total": mse_den / mse_tot,
                "var_log_num": float(np.var(a)),
                "var_log_den": float(np.var(b)),
                "bias2_log_num": float(np.mean(a) ** 2),
                "bias2_log_den": float(np.mean(b) ** 2),
                "corr_num_den": float(np.corrcoef(a, b)[0, 1]),
                "mean_raw_R2_train_den": float(np.mean(r2_train_list)),
                "mean_raw_R2_oracle_test_den": float(np.mean(r2_oracle_list)),
            })

    df_c_sum = pd.DataFrame(summary_c)
    df_c_sum.to_csv(os.path.join(OUT_DIR, "auditC_leakfree_log_mse_summary.csv"), index=False)
    print("\n  Audit C Leakage-Free Summary (Primary pre_l2):")
    print(df_c_sum[df_c_sum["tf_spec"] == "pre_l2"][
        ["stratum", "mode", "MSE_log_num", "MSE_log_den", "den_share_over_N_plus_D", "den_share_over_total", "mean_raw_R2_train_den", "mean_raw_R2_oracle_test_den"]
    ].to_string(index=False))

    # =========================================================================
    # 5. PACKAGE OUTPUTS
    # =========================================================================
    zip_base = os.path.join(WORK_ROOT, "stage24_clean_outputs")
    zip_path = shutil.make_archive(zip_base, "zip", OUT_DIR)
    print(f"\n[DONE] Saved complete Stage 24 clean archive to: {zip_path}")


if __name__ == "__main__":
    main()