#!/usr/bin/env python3
"""
Stage 21: Kidney & Perturbation Reviewer-Defense Ablations (Royal Society Interface)
====================================================================================
Drop-in Kaggle script answering all 6 reviewer questions on Mouse GSE139107,
Human KPMP (79 donors), and the 5 human bulk TF perturbation contrasts:

  Q1. Exact mechanism decomposition (fixed TF scaling & fixed local ridge lambda):
      (a) Full pooled mixture (mean shift + cov reweighting + varying lambda(p))
      (b) Fixed-lambda pooled mixture (mean shift + cov reweighting, fixed lambda)
      (c) State-centered mixture (pure within-state cov reweighting, Delta_mu = 0, fixed lambda)
  Q2. Sample-size-matched focal-only control (n_I = 25, 100, 250, 500, 750, 1000)
      + 500-iteration KPMP donor-level bootstrap 95% CIs on TF gains g_j(p) vs g_j(1)
  Q3. KPMP 30-split out-of-donor generalization WITH and WITHOUT p=1 endpoint,
      benchmarked against deployable training-only baselines (flat ratio=1 & train curve)
  Q4. Kidney strict No-TF PCA sensitivity check (excluding all 18 TFs from PCA features)
  Q5. Strict Leave-One-Out (LOO) Systema mean-shift centering across the 5 perturbations
  Q6. Controlled 2x2 dynamic OT audit: newly crossing initially positive nuclei (l0 > 0 -> l1 <= 0)
      + late-vs-early capacity ordering across alternative control budgets (k=2,3,6; u_max=1,2 SD)

Runtime: ~2-3 minutes on Kaggle CPU.
"""

import glob
import gzip
import os
import tempfile
import urllib.request
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import issparse
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score

SEED = 42
N_PCS = 30
U_MAX = 2.0
COMP_FRACS = [0.025, 0.10, 0.25, 0.50, 0.75, 1.00]
COMP_N = 1000
COMP_SEEDS = list(range(10))
SINKHORN_ITER = 80
SINKHORN_EPS_SCALE = 0.15

CANDIDATE_TFS = [
    "HNF4A", "PPARA", "ESRRG", "GATA3", "NFAT5", "CREB5",
    "NFKB1", "RELB", "KLF6", "GLIS3", "HIVEP2", "RREB1",
    "SOX9", "SOX4", "FOS", "STAT3", "SMAD3", "EGR1",
]

WORK_ROOT = "/kaggle/working" if os.path.exists("/kaggle/working") else "."
OUT_DIR = Path(tempfile.mkdtemp(prefix="stage21_kidney_", dir=WORK_ROOT))
print(f"[INIT] Output directory: {OUT_DIR}")


# =============================================================================
# HELPERS (exact parity with stage14_18_unified_audit.py)
# =============================================================================
def find_input_file(pattern):
    search_roots = ["/kaggle/input", "/kaggle/working", "."]
    for root in search_roots:
        if os.path.exists(root):
            hits = glob.glob(os.path.join(root, "**", pattern), recursive=True)
            if hits:
                return sorted(hits)[0]
    raise FileNotFoundError(f"Could not locate {pattern} under {search_roots}")


def to_dense_float(X):
    return X.toarray().astype(np.float64) if issparse(X) else np.asarray(X, dtype=np.float64)


def l2_normalize_rows(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def fit_ridge_operator(X_tf, Z_state, alpha_ratio=0.05, fixed_lam=None):
    Xc = X_tf - X_tf.mean(axis=0, keepdims=True)
    Zc = Z_state - Z_state.mean(axis=0, keepdims=True)
    S_XX = (Xc.T @ Xc) / len(X_tf)
    S_ZX = (Zc.T @ Xc) / len(X_tf)
    lam = float(fixed_lam) if fixed_lam is not None else float(alpha_ratio * np.mean(np.diag(S_XX)))
    B = np.linalg.solve(S_XX + lam * np.eye(S_XX.shape[0]), S_ZX.T).T
    return B, lam


def cmax_from_B(B, w, k=3, u_max=U_MAX):
    g = B.T @ w
    return float(u_max * np.sum(np.sort(np.abs(g))[::-1][:k]))


def topk_set(g_vec, k=3):
    return set(np.argsort(np.abs(g_vec))[::-1][:k].tolist())


def jaccard_sim(s1, s2):
    return float(len(s1 & s2) / len(s1 | s2)) if (s1 | s2) else 1.0


def pure_moments(X_H, Z_H, X_I, Z_I):
    mu_XH, mu_XI = X_H.mean(axis=0), X_I.mean(axis=0)
    mu_ZH, mu_ZI = Z_H.mean(axis=0), Z_I.mean(axis=0)
    XHc, ZHc = X_H - mu_XH, Z_H - mu_ZH
    XIc, ZIc = X_I - mu_XI, Z_I - mu_ZI
    S_XXH = (XHc.T @ XHc) / len(X_H)
    S_ZXH = (ZHc.T @ XHc) / len(X_H)
    S_XXI = (XIc.T @ XIc) / len(X_I)
    S_ZXI = (ZIc.T @ XIc) / len(X_I)
    return mu_XH, S_XXH, S_ZXH, mu_XI, S_XXI, S_ZXI, mu_ZH, mu_ZI


def analytical_B_from_moments(
    mu_XH, S_XXH, S_ZXH, mu_XI, S_XXI, S_ZXI, mu_ZH, mu_ZI,
    p, alpha_ratio=0.05, remove_mean_shift=False, fixed_lam=None,
):
    if remove_mean_shift:
        S_XX = (1 - p) * S_XXH + p * S_XXI
        S_ZX = (1 - p) * S_ZXH + p * S_ZXI
    else:
        dX = (mu_XI - mu_XH)[:, None]
        dZ = (mu_ZI - mu_ZH)[:, None]
        S_XX = (1 - p) * S_XXH + p * S_XXI + p * (1 - p) * (dX @ dX.T)
        S_ZX = (1 - p) * S_ZXH + p * S_ZXI + p * (1 - p) * (dZ @ dX.T)
    lam = float(fixed_lam) if fixed_lam is not None else float(alpha_ratio * np.mean(np.diag(S_XX)))
    return np.linalg.solve(S_XX + lam * np.eye(S_XX.shape[0]), S_ZX.T).T


def sinkhorn_barycenter(Z_src, Z_tgt, n_iter=SINKHORN_ITER, eps_scale=SINKHORN_EPS_SCALE):
    C = np.sum((Z_src[:, None, :] - Z_tgt[None, :, :]) ** 2, axis=2)
    eps = eps_scale * np.median(C)
    K = np.exp(-C / (eps + 1e-12))
    n, m = K.shape
    a = np.full(n, 1.0 / n)
    b = np.full(m, 1.0 / m)
    u = np.ones(n)
    v = np.ones(m)
    for _ in range(n_iter):
        u = a / (K @ v + 1e-15)
        v = b / (K.T @ u + 1e-15)
    P = (u[:, None] * K) * v[None, :]
    return (n * P) @ Z_tgt, P


# =============================================================================
# 1. LOAD MOUSE & KPMP DATA
# =============================================================================
print("=" * 76)
print("[1] Loading Mouse IRI and Human KPMP H5AD datasets...")
kpmp_path = find_input_file("kpmp_pt_stage0_clean.h5ad")
mouse_path = find_input_file("mouse_iri_pt_stage1_clean.h5ad")
adata_h = ad.read_h5ad(kpmp_path)
adata_m = ad.read_h5ad(mouse_path)

h_var_upper = {g.upper(): g for g in adata_h.var_names}
m_var_upper = {g.upper(): g for g in adata_m.var_names}
shared_upper = sorted(set(h_var_upper.keys()) & set(m_var_upper.keys()))
shared_tfs = [tf for tf in CANDIDATE_TFS if tf in shared_upper]
tf_idx = [shared_upper.index(tf) for tf in shared_tfs]
non_tf_idx = [i for i in range(len(shared_upper)) if i not in set(tf_idx)]

Xm_raw = to_dense_float(adata_m[:, [m_var_upper[g] for g in shared_upper]].X)
Xh_raw = to_dense_float(adata_h[:, [h_var_upper[g] for g in shared_upper]].X)

# Primary 799-gene L2-PCA & z-PCA
Xm_l2 = l2_normalize_rows(Xm_raw)
Xh_l2 = l2_normalize_rows(Xh_raw)
mu_m_l2 = Xm_l2.mean(axis=0, keepdims=True)
pca_l2 = PCA(n_components=N_PCS, random_state=SEED)
Zm_l2 = pca_l2.fit_transform(Xm_l2 - mu_m_l2)
Zh_l2 = pca_l2.transform(Xh_l2 - mu_m_l2)

mu_m_z = Xm_raw.mean(axis=0, keepdims=True)
sd_m_z = Xm_raw.std(axis=0, keepdims=True) + 1e-8
Zm_z = PCA(n_components=N_PCS, random_state=SEED).fit_transform((Xm_raw - mu_m_z) / sd_m_z)

m_ct = adata_m.obs["celltype"].astype(str).values
m_grp = adata_m.obs["Group"].astype(str).values
m_train_h = np.isin(m_ct, ["PTS1", "PTS2", "PTS3"]) & (m_grp == "Control")
m_train_fr = (m_ct == "NewPT2")
m_train_mask = m_train_h | m_train_fr

clf_l2 = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED)
clf_l2.fit(Zm_l2[m_train_mask], m_train_fr[m_train_mask].astype(int))
w_l2, b_l2 = clf_l2.coef_[0], float(clf_l2.intercept_[0])

clf_z = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED)
clf_z.fit(Zm_z[m_train_mask], m_train_fr[m_train_mask].astype(int))
w_z, b_z = clf_z.coef_[0], float(clf_z.intercept_[0])

Xm_tf_std = (Xm_raw[:, tf_idx] - Xm_raw[:, tf_idx].mean(axis=0)) / (Xm_raw[:, tf_idx].std(axis=0) + 1e-8)
Xh_tf_std = (Xh_raw[:, tf_idx] - Xh_raw[:, tf_idx].mean(axis=0)) / (Xh_raw[:, tf_idx].std(axis=0) + 1e-8)

# Identify KPMP cell-state & donor columns
h_ct_col = next(c for c in ["subclass.l2", "celltype", "subclass.l3"] if c in adata_h.obs.columns)
h_donor_col = next(c for c in ["donor_id", "specimen_id", "patient", "participant_id"] if c in adata_h.obs.columns)
h_ct = adata_h.obs[h_ct_col].astype(str).values
h_donor = adata_h.obs[h_donor_col].astype(str).values
h_apt = (h_ct == "aPT")
h_diff = np.isin(h_ct, ["PT-S1", "PT-S2", "PT-S3"])
h_non_apt = ~h_apt

cohorts = [
    ("Mouse_GSE139107", Xm_tf_std[m_train_h], Zm_l2[m_train_h], Xm_tf_std[m_train_fr], Zm_l2[m_train_fr], w_l2),
    ("KPMP_aPT_vs_NonAPT", Xh_tf_std[h_non_apt], Zh_l2[h_non_apt], Xh_tf_std[h_apt], Zh_l2[h_apt], w_l2),
    ("KPMP_aPT_vs_DiffPT", Xh_tf_std[h_diff], Zh_l2[h_diff], Xh_tf_std[h_apt], Zh_l2[h_apt], w_l2),
]

# =============================================================================
# Q1: MECHANISM DECOMPOSITION (FULL vs FIXED-LAMBDA vs STATE-CENTERED)
# =============================================================================
print("\n" + "=" * 76)
print("[Q1] Mechanism Decomposition: Mean Shift vs. Within-State Cov vs. Ridge Penalty")
q1_rows = []
for cname, XH, ZH, XI, ZI, wv in cohorts:
    mom = pure_moments(XH, ZH, XI, ZI)
    # Local reference (p=1.0) defines fixed_lam = 0.05 * mean(diag(S_XXI))
    lam_loc = float(0.05 * np.mean(np.diag(mom[4])))
    B_loc = analytical_B_from_moments(*mom, p=1.0, fixed_lam=lam_loc)
    cmax_loc = cmax_from_B(B_loc, wv, k=3)
    g_loc = B_loc.T @ wv
    S3_loc = topk_set(g_loc, 3)

    for p in COMP_FRACS:
        for mode, rm_ms, fl in [
            ("full_pooled_varying_lam", False, None),
            ("pooled_fixed_lam", False, lam_loc),
            ("state_centered_fixed_lam", True, lam_loc),
        ]:
            B_p = analytical_B_from_moments(*mom, p=p, remove_mean_shift=rm_ms, fixed_lam=fl)
            g_p = B_p.T @ wv
            flips = [shared_tfs[i] for i in range(len(shared_tfs)) if g_p[i] * g_loc[i] < 0]
            q1_rows.append({
                "cohort": cname, "p": p, "mode": mode,
                "cmax_ratio": cmax_from_B(B_p, wv, k=3) / cmax_loc,
                "cmax_abs": cmax_from_B(B_p, wv, k=3),
                "top3_jaccard": jaccard_sim(topk_set(g_p, 3), S3_loc),
                "spearman_abs_g": float(spearmanr(np.abs(g_p), np.abs(g_loc)).statistic),
                "n_sign_flips": len(flips),
                "flipped_tfs": ",".join(flips),
            })

q1_df = pd.DataFrame(q1_rows)
q1_df.to_csv(OUT_DIR / "q1_mechanism_decomposition.csv", index=False)
for cname in q1_df["cohort"].unique():
    print(f"\n  Cohort: {cname}")
    sub = q1_df[(q1_df["cohort"] == cname) & (q1_df["p"].isin([0.025, 0.10, 0.25, 0.50]))]
    for _, r in sub.iterrows():
        print(f"    p={r['p']:5.3f} | {r['mode']:26s} | ratio={r['cmax_ratio']:.3f} | J={r['top3_jaccard']:.2f} | rho={r['spearman_abs_g']:.2f} | flips={r['n_sign_flips']} ({r['flipped_tfs']})")

# =============================================================================
# Q2: SAMPLE-SIZE-MATCHED FOCAL-ONLY CONTROL + DONOR BOOTSTRAP ON GAINS
# =============================================================================
print("\n" + "=" * 76)
print("[Q2] Sample-Size-Matched Focal-Only Control & KPMP Donor Bootstrap on TF Gains")
q2_rows = []
for cname, XH, ZH, XI, ZI, wv in cohorts:
    B_loc, lam_loc = fit_ridge_operator(XI, ZI, alpha_ratio=0.05)
    g_loc = B_loc.T @ wv
    S3_loc = topk_set(g_loc, 3)

    for p in COMP_FRACS:
        n_I = max(1, int(round(COMP_N * p)))
        n_H = COMP_N - n_I
        j_pool, sp_pool, fl_pool = [], [], []
        j_pure, sp_pure, fl_pure = [], [], []
        for sd_i in COMP_SEEDS:
            rng = np.random.default_rng(1000 + sd_i)
            idx_i = rng.choice(len(XI), size=n_I, replace=(n_I > len(XI)))
            # Pure focal-only control of exact size n_I
            B_pure, _ = fit_ridge_operator(XI[idx_i], ZI[idx_i], alpha_ratio=0.05)
            g_pure = B_pure.T @ wv
            j_pure.append(jaccard_sim(topk_set(g_pure, 3), S3_loc))
            sp_pure.append(float(spearmanr(np.abs(g_pure), np.abs(g_loc)).statistic))
            fl_pure.append(sum(g_pure[i] * g_loc[i] < 0 for i in range(len(shared_tfs))))

            # Pooled mixture of total size N=1000 (n_I focal + n_H healthy)
            if n_H > 0:
                idx_h = rng.choice(len(XH), size=n_H, replace=(n_H > len(XH)))
                Xp, Zp = np.vstack([XH[idx_h], XI[idx_i]]), np.vstack([ZH[idx_h], ZI[idx_i]])
            else:
                Xp, Zp = XI[idx_i], ZI[idx_i]
            B_pool, _ = fit_ridge_operator(Xp, Zp, alpha_ratio=0.05)
            g_pool = B_pool.T @ wv
            j_pool.append(jaccard_sim(topk_set(g_pool, 3), S3_loc))
            sp_pool.append(float(spearmanr(np.abs(g_pool), np.abs(g_loc)).statistic))
            fl_pool.append(sum(g_pool[i] * g_loc[i] < 0 for i in range(len(shared_tfs))))

        q2_rows.append({
            "cohort": cname, "p": p, "n_focal": n_I,
            "pooled_J_mean": np.mean(j_pool), "pure_nI_J_mean": np.mean(j_pure),
            "pooled_rho_mean": np.mean(sp_pool), "pure_nI_rho_mean": np.mean(sp_pure),
            "pooled_flips_mean": np.mean(fl_pool), "pure_nI_flips_mean": np.mean(fl_pure),
        })

q2_df = pd.DataFrame(q2_rows)
q2_df.to_csv(OUT_DIR / "q2_sample_size_matched_control.csv", index=False)
for cname in q2_df["cohort"].unique():
    print(f"\n  Cohort: {cname}")
    for _, r in q2_df[q2_df["cohort"] == cname].iterrows():
        print(f"    p={r['p']:5.3f} (n_I={int(r['n_focal']):4d}) | Pooled J={r['pooled_J_mean']:.3f} vs Pure-nI J={r['pure_nI_J_mean']:.3f} | Pooled flips={r['pooled_flips_mean']:.2f} vs Pure-nI flips={r['pure_nI_flips_mean']:.2f}")

# Donor-level bootstrap 95% CI on KPMP gains (p=0.025, 0.10 vs p=1.0; aPT vs Diff PT)
print("\n  [Q2b] KPMP 500-iter Donor-Bootstrap 95% CIs on TF Gains (aPT vs Diff PT):")
unique_donors = np.unique(h_donor)
donor_to_diff = {d: np.where((h_donor == d) & h_diff)[0] for d in unique_donors}
donor_to_apt = {d: np.where((h_donor == d) & h_apt)[0] for d in unique_donors}
rng_b = np.random.default_rng(SEED)
n_boot = 500
G_loc_b = np.zeros((n_boot, len(shared_tfs)))
G_p025_b = np.zeros((n_boot, len(shared_tfs)))
G_p10_b = np.zeros((n_boot, len(shared_tfs)))
for b in range(n_boot):
    ds = rng_b.choice(unique_donors, size=len(unique_donors), replace=True)
    idx_h_b = np.concatenate([donor_to_diff[d] for d in ds if len(donor_to_diff[d]) > 0])
    idx_i_b = np.concatenate([donor_to_apt[d] for d in ds if len(donor_to_apt[d]) > 0])
    mom_b = pure_moments(Xh_tf_std[idx_h_b], Zh_l2[idx_h_b], Xh_tf_std[idx_i_b], Zh_l2[idx_i_b])
    G_loc_b[b] = analytical_B_from_moments(*mom_b, p=1.0).T @ w_l2
    G_p025_b[b] = analytical_B_from_moments(*mom_b, p=0.025).T @ w_l2
    G_p10_b[b] = analytical_B_from_moments(*mom_b, p=0.10).T @ w_l2

boot_rows = []
for j, tf in enumerate(shared_tfs):
    flip_025 = float(np.mean(G_p025_b[:, j] * G_loc_b[:, j] < 0))
    flip_10 = float(np.mean(G_p10_b[:, j] * G_loc_b[:, j] < 0))
    boot_rows.append({
        "TF": tf,
        "g_loc_mean": np.mean(G_loc_b[:, j]),
        "g_loc_ci_lo": np.percentile(G_loc_b[:, j], 2.5),
        "g_loc_ci_hi": np.percentile(G_loc_b[:, j], 97.5),
        "g_p025_mean": np.mean(G_p025_b[:, j]),
        "g_p025_ci_lo": np.percentile(G_p025_b[:, j], 2.5),
        "g_p025_ci_hi": np.percentile(G_p025_b[:, j], 97.5),
        "boot_flip_prob_p025": flip_025,
        "boot_flip_prob_p10": flip_10,
    })
boot_df = pd.DataFrame(boot_rows)
boot_df.to_csv(OUT_DIR / "q2_kpmp_donor_bootstrap_gains.csv", index=False)
for _, r in boot_df[boot_df["boot_flip_prob_p025"] >= 0.25].iterrows():
    print(f"    {r['TF']:7s}: g(1)={r['g_loc_mean']:+.3f} [{r['g_loc_ci_lo']:+.3f},{r['g_loc_ci_hi']:+.3f}] | g(2.5%)={r['g_p025_mean']:+.3f} [{r['g_p025_ci_lo']:+.3f},{r['g_p025_ci_hi']:+.3f}] | flip_prob={r['boot_flip_prob_p025']:.2f}")

# =============================================================================
# Q3: KPMP 30-SPLIT OOD WITH & WITHOUT p=1 + DEPLOYABLE BASELINES
# =============================================================================
print("\n" + "=" * 76)
print("[Q3] KPMP 30-Split Out-of-Donor Evaluation (With & Without p=1 + Baselines)")
q3_rows = []
for stratum_name, h_mask in [("aPT_vs_NonAPT", h_non_apt), ("aPT_vs_DiffPT", h_diff)]:
    for sp_idx in range(30):
        rng_sp = np.random.default_rng(5000 + sp_idx)
        perm_d = rng_sp.permutation(unique_donors)
        half = len(unique_donors) // 2
        tr_d, te_d = set(perm_d[:half]), set(perm_d[half:])
        tr_m = np.isin(h_donor, list(tr_d))
        te_m = np.isin(h_donor, list(te_d))

        XH_tr, ZH_tr = Xh_tf_std[tr_m & h_mask], Zh_l2[tr_m & h_mask]
        XI_tr, ZI_tr = Xh_tf_std[tr_m & h_apt], Zh_l2[tr_m & h_apt]
        XH_te, ZH_te = Xh_tf_std[te_m & h_mask], Zh_l2[te_m & h_mask]
        XI_te, ZI_te = Xh_tf_std[te_m & h_apt], Zh_l2[te_m & h_apt]

        mom_tr = pure_moments(XH_tr, ZH_tr, XI_tr, ZI_tr)
        cmax_loc_tr = cmax_from_B(analytical_B_from_moments(*mom_tr, p=1.0), w_l2, k=3)
        B_loc_te, _ = fit_ridge_operator(XI_te, ZI_te, alpha_ratio=0.05)
        cmax_loc_te = cmax_from_B(B_loc_te, w_l2, k=3)

        ana_curve, emp_curve = [], []
        for p in COMP_FRACS:
            B_pred_p = analytical_B_from_moments(*mom_tr, p=p)
            ana_curve.append(cmax_from_B(B_pred_p, w_l2, k=3) / cmax_loc_tr)
            n_I = max(1, int(round(COMP_N * p)))
            n_H = COMP_N - n_I
            r_seeds = []
            for sd_k in range(5):
                rng_k = np.random.default_rng(7000 + sp_idx * 100 + sd_k)
                ii = rng_k.choice(len(XI_te), size=n_I, replace=(n_I > len(XI_te)))
                if n_H > 0:
                    ih = rng_k.choice(len(XH_te), size=n_H, replace=(n_H > len(XH_te)))
                    Xp, Zp = np.vstack([XH_te[ih], XI_te[ii]]), np.vstack([ZH_te[ih], ZI_te[ii]])
                else:
                    Xp, Zp = XI_te[ii], ZI_te[ii]
                Bp, _ = fit_ridge_operator(Xp, Zp, alpha_ratio=0.05)
                r_seeds.append(cmax_from_B(Bp, w_l2, k=3) / cmax_loc_te)
            emp_curve.append(float(np.mean(r_seeds)))

        a_all, e_all = np.array(ana_curve), np.array(emp_curve)
        a_no1, e_no1 = a_all[:-1], e_all[:-1]
        q3_rows.append({
            "stratum": stratum_name, "split_id": sp_idx,
            "r_all": float(np.corrcoef(e_all, a_all)[0, 1]),
            "r_no_p1": float(np.corrcoef(e_no1, a_no1)[0, 1]),
            "R2_all": float(r2_score(e_all, a_all)),
            "R2_no_p1": float(r2_score(e_no1, a_no1)),
            "MAE_all": float(np.mean(np.abs(e_all - a_all))),
            "MAE_no_p1": float(np.mean(np.abs(e_no1 - a_no1))),
            "MAE_flat1_all": float(np.mean(np.abs(e_all - 1.0))),
            "MAE_flat1_no_p1": float(np.mean(np.abs(e_no1 - 1.0))),
            "beats_flat1_no_p1": bool(np.mean(np.abs(e_no1 - a_no1)) < np.mean(np.abs(e_no1 - 1.0))),
        })

q3_df = pd.DataFrame(q3_rows)
q3_df.to_csv(OUT_DIR / "q3_kpmp_ood_no_p1.csv", index=False)
for st in q3_df["stratum"].unique():
    s = q3_df[q3_df["stratum"] == st]
    print(f"  {st:16s} | ALL: r={s['r_all'].mean():.3f}, R2={s['R2_all'].mean():.2f}, MAE={s['MAE_all'].mean():.3f} (flat1={s['MAE_flat1_all'].mean():.3f})")
    print(f"  {'':16s} | NO p=1: r={s['r_no_p1'].mean():.3f}, R2={s['R2_no_p1'].mean():.2f}, MAE={s['MAE_no_p1'].mean():.3f} (flat1={s['MAE_flat1_no_p1'].mean():.3f}, beats flat1: {int(s['beats_flat1_no_p1'].sum())}/30)")

# =============================================================================
# Q4: KIDNEY STRICT NO-TF PCA SENSITIVITY CHECK (781 NON-TF GENES)
# =============================================================================
print("\n" + "=" * 76)
print("[Q4] Kidney Strict No-TF PCA Control (Excluding all 18 TFs from PCA)")
Xm_notf_l2 = l2_normalize_rows(Xm_raw[:, non_tf_idx])
Xh_notf_l2 = l2_normalize_rows(Xh_raw[:, non_tf_idx])
mu_notf = Xm_notf_l2.mean(axis=0, keepdims=True)
pca_notf = PCA(n_components=N_PCS, random_state=SEED)
Zm_notf = pca_notf.fit_transform(Xm_notf_l2 - mu_notf)
Zh_notf = pca_notf.transform(Xh_notf_l2 - mu_notf)

clf_notf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED)
clf_notf.fit(Zm_notf[m_train_mask], m_train_fr[m_train_mask].astype(int))
w_notf, b_notf = clf_notf.coef_[0], float(clf_notf.intercept_[0])

scores_notf = Zh_notf @ w_notf + b_notf
auc_nonapt_notf = roc_auc_score(h_apt.astype(int), scores_notf)
mask_d = h_apt | h_diff
auc_diff_notf = roc_auc_score(h_apt[mask_d].astype(int), scores_notf[mask_d])
print(f"  No-TF PCA (781 genes) KPMP Cell AUC: aPT vs non-aPT = {auc_nonapt_notf:.4f} | aPT vs Diff PT = {auc_diff_notf:.4f}")

for cname, XH, ZH, XI, ZI in [
    ("Mouse_NoTF_PCA", Xm_tf_std[m_train_h], Zm_notf[m_train_h], Xm_tf_std[m_train_fr], Zm_notf[m_train_fr]),
    ("KPMP_DiffPT_NoTF_PCA", Xh_tf_std[h_diff], Zh_notf[h_diff], Xh_tf_std[h_apt], Zh_notf[h_apt]),
]:
    mom_n = pure_moments(XH, ZH, XI, ZI)
    B_l = analytical_B_from_moments(*mom_n, p=1.0)
    g_l = B_l.T @ w_notf
    c_l = cmax_from_B(B_l, w_notf, k=3)
    B_025 = analytical_B_from_moments(*mom_n, p=0.025)
    g_025 = B_025.T @ w_notf
    B_50 = analytical_B_from_moments(*mom_n, p=0.50)
    g_50 = B_50.T @ w_notf
    flips_025 = [shared_tfs[i] for i in range(len(shared_tfs)) if g_025[i] * g_l[i] < 0]
    print(f"  {cname:22s}: ratio(2.5%)={cmax_from_B(B_025,w_notf)/c_l:.3f}, ratio(50%)={cmax_from_B(B_50,w_notf)/c_l:.3f}, J(2.5%)={jaccard_sim(topk_set(g_025,3),topk_set(g_l,3)):.2f}, J(50%)={jaccard_sim(topk_set(g_50,3),topk_set(g_l,3)):.2f}, flips(2.5%)={len(flips_025)} ({','.join(flips_025)})")

# =============================================================================
# Q5: STRICT LEAVE-ONE-OUT (LOO) SYSTEMA CENTERING ACROSS 5 PERTURBATIONS
# =============================================================================
print("\n" + "=" * 76)
print("[Q5] Strict Leave-One-Out (LOO) Systema Mean-Shift Centering (5 Human Perturbations)")
try:
    def ensure_download(url, dest):
        if not os.path.exists(dest):
            urllib.request.urlretrieve(url, dest)
        return dest

    def to_log2_cpm_samples_only(df):
        num = df[[c for c in df.columns if c.startswith("sample.")]].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        cpm = num.div(num.sum(axis=0).replace(0, 1.0), axis=1) * 1e6
        return np.log2(cpm + 1.0)

    def project_bulk_vec(series_upper):
        v = np.array([series_upper.get(g, 0.0) for g in shared_upper], dtype=np.float64)[None, :]
        return pca_l2.transform(l2_normalize_rows(v) - mu_m_l2)[0]

    # Locate or download GSE226439 & GSE220222 count matrices
    cache_dir = Path("/kaggle/working/geo_cache") if os.path.exists("/kaggle/working") else OUT_DIR / "geo_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    f_hnf = ensure_download(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE226nnn/GSE226439/suppl/GSE226439_counts.csv.gz",
        str(cache_dir / "GSE226439_counts.csv.gz"),
    )
    f_rpt = ensure_download(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE220nnn/GSE220222/suppl/GSE220222_counts.csv.gz",
        str(cache_dir / "GSE220222_counts.csv.gz"),
    )
    df_hnf = pd.read_csv(f_hnf, index_col=0)
    df_hnf.index = df_hnf.index.astype(str).str.upper()
    df_hnf = df_hnf.groupby(df_hnf.index).mean()
    m_hnf = to_log2_cpm_samples_only(df_hnf)

    df_rpt = pd.read_csv(f_rpt, index_col=0)
    df_rpt.index = df_rpt.index.astype(str).str.upper()
    df_rpt = df_rpt.groupby(df_rpt.index).mean()
    m_rpt = to_log2_cpm_samples_only(df_rpt)

    B_mouse_all, _ = fit_ridge_operator(Xm_tf_std, Zm_l2, alpha_ratio=0.05)

    pert_specs = [
        ("HNF4A-KO", m_hnf, [c for c in m_hnf.columns if "WT" in c.upper() or "CTRL" in c.upper()], [c for c in m_hnf.columns if "KO" in c.upper() or "HNF" in c.upper()], "HNF4A"),
        ("siPPARA",  m_rpt, [c for c in m_rpt.columns if "CTRL" in c.upper() or "SCR" in c.upper() or "NC" in c.upper()], [c for c in m_rpt.columns if "PPARA" in c.upper()], "PPARA"),
        ("siHIVEP2", m_rpt, [c for c in m_rpt.columns if "CTRL" in c.upper() or "SCR" in c.upper() or "NC" in c.upper()], [c for c in m_rpt.columns if "HIVEP2" in c.upper()], "HIVEP2"),
        ("siNFAT5",  m_rpt, [c for c in m_rpt.columns if "CTRL" in c.upper() or "SCR" in c.upper() or "NC" in c.upper()], [c for c in m_rpt.columns if "NFAT5" in c.upper()], "NFAT5"),
        ("siCREB5",  m_rpt, [c for c in m_rpt.columns if "CTRL" in c.upper() or "SCR" in c.upper() or "NC" in c.upper()], [c for c in m_rpt.columns if "CREB5" in c.upper()], "CREB5"),
    ]
    emp_s, pred_s = {}, {}
    for name, mat, c_cols, t_cols, tf in pert_specs:
        emp_s[tf] = project_bulk_vec(mat[t_cols].mean(axis=1)) - project_bulk_vec(mat[c_cols].mean(axis=1))
        pred_s[tf] = -2.0 * B_mouse_all[:, shared_tfs.index(tf)]

    tfs_eval = [x[4] for x in pert_specs]
    q5_rows = []
    for tf in tfs_eval:
        others = [t for t in tfs_eval if t != tf]
        loo_mean_emp = np.mean([emp_s[t] for t in others], axis=0)
        loo_mean_pred = np.mean([pred_s[t] for t in others], axis=0)
        de_c = emp_s[tf] - loo_mean_emp
        dp_c = pred_s[tf] - loo_mean_pred
        cos_raw = float(np.dot(emp_s[tf], pred_s[tf]) / (np.linalg.norm(emp_s[tf]) * np.linalg.norm(pred_s[tf]) + 1e-12))
        cos_loo_sys = float(np.dot(de_c, dp_c) / (np.linalg.norm(de_c) * np.linalg.norm(dp_c) + 1e-12))
        cos_loo_ms = float(np.dot(emp_s[tf], loo_mean_emp) / (np.linalg.norm(emp_s[tf]) * np.linalg.norm(loo_mean_emp) + 1e-12))
        q5_rows.append({
            "TF": tf, "cos_raw": cos_raw,
            "cos_LOO_systema": cos_loo_sys, "cos_LOO_meanshift_baseline": cos_loo_ms,
        })
        print(f"  {tf:7s} | raw={cos_raw:+.3f} | LOO-Systema={cos_loo_sys:+.3f} | LOO-MeanShift-Base={cos_loo_ms:+.3f}")
    q5_df = pd.DataFrame(q5_rows)
    q5_df.to_csv(OUT_DIR / "q5_loo_systema_perturbations.csv", index=False)
    print(f"  Mean across 5 TFs: raw={q5_df['cos_raw'].mean():+.3f} | LOO-Systema={q5_df['cos_LOO_systema'].mean():+.3f} | LOO-Base={q5_df['cos_LOO_meanshift_baseline'].mean():+.3f}")
except Exception as e:
    print(f"  [Q5 SKIPPED - offline/GEO filename mismatch]: {e}")

# =============================================================================
# Q6: 2x2 DYNAMIC OT — NEWLY CROSSING INITIALLY POSITIVE NUCLEI + BUDGETS
# =============================================================================
print("\n" + "=" * 76)
print("[Q6] Controlled 2x2 Dynamic OT: Newly Crossing Nuclei (l0 > 0 -> l1 <= 0) & Budget Sensitivity")
idx_d2_all = (m_grp == "2days")
idx_d14_all = (m_grp == "14days")
idx_d2_inj = (m_grp == "2days") & (~np.isin(m_ct, ["PTS1", "PTS2", "PTS3"]))
idx_d14_fr = (m_grp == "14days") & (m_ct == "NewPT2")

rng_ot = np.random.default_rng(SEED)
sub_d2_all = rng_ot.choice(np.where(idx_d2_all)[0], size=min(600, idx_d2_all.sum()), replace=False)
sub_d14_all = rng_ot.choice(np.where(idx_d14_all)[0], size=min(600, idx_d14_all.sum()), replace=False)
sub_d2_inj = rng_ot.choice(np.where(idx_d2_inj)[0], size=min(600, idx_d2_inj.sum()), replace=False)
sub_d14_fr = rng_ot.choice(np.where(idx_d14_fr)[0], size=min(600, idx_d14_fr.sum()), replace=False)

q6_rows = []
for pop_name, s2, s14 in [("WholeTissue", sub_d2_all, sub_d14_all), ("InjuredOnly", sub_d2_inj, sub_d14_fr)]:
    for rep_name, Zmat, wv, bv in [("z_PCA", Zm_z, w_z, b_z), ("L2_PCA", Zm_l2, w_l2, b_l2)]:
        Z2_s, Z14_s = Zmat[s2], Zmat[s14]
        Z14_bary, _ = sinkhorn_barycenter(Z2_s, Z14_s)
        reg_A = Ridge(alpha=10.0).fit(Z2_s, Z14_bary)
        A2, b2_vec = reg_A.coef_, reg_A.intercept_
        Z14_pred = Z2_s @ A2.T + b2_vec
        l_pred = Z14_pred @ wv + bv
        pos_mask = l_pred > 0
        n_pos = int(pos_mask.sum())

        B_d2, _ = fit_ridge_operator(Xm_tf_std[s2], Z2_s, alpha_ratio=0.05)
        B_d14, _ = fit_ridge_operator(Xm_tf_std[s14], Z14_s, alpha_ratio=0.05)
        g_early = B_d2.T @ (A2.T @ wv)
        g_late = B_d14.T @ wv

        for k_bud in [2, 3, 6]:
            for u_bud in [1.0, 2.0]:
                ce = float(u_bud * np.sum(np.sort(np.abs(g_early))[::-1][:k_bud]))
                cl = float(u_bud * np.sum(np.sort(np.abs(g_late))[::-1][:k_bud]))
                new_cross_e = int(np.sum((l_pred[pos_mask] - ce) <= 0)) if n_pos > 0 else 0
                new_cross_l = int(np.sum((l_pred[pos_mask] - cl) <= 0)) if n_pos > 0 else 0
                q6_rows.append({
                    "pop": pop_name, "rep": rep_name, "k": k_bud, "u_max": u_bud,
                    "n_initially_pos": n_pos, "cmax_early": ce, "cmax_late": cl,
                    "late_gt_early": bool(cl > ce),
                    "new_cross_early_n": new_cross_e,
                    "new_cross_early_pct": 100.0 * new_cross_e / max(1, n_pos),
                    "new_cross_late_n": new_cross_l,
                    "new_cross_late_pct": 100.0 * new_cross_l / max(1, n_pos),
                })

q6_df = pd.DataFrame(q6_rows)
q6_df.to_csv(OUT_DIR / "q6_dynamic_ot_newly_crossing.csv", index=False)
for _, r in q6_df[(q6_df["k"] == 6) & (q6_df["u_max"] == 2.0)].iterrows():
    print(f"  {r['pop']:11s} | {r['rep']:6s} | n_pos={int(r['n_initially_pos']):3d} | Cmax E={r['cmax_early']:.2f} vs L={r['cmax_late']:.2f} | Newly crossing: E={int(r['new_cross_early_n'])} ({r['new_cross_early_pct']:.1f}%), L={int(r['new_cross_late_n'])} ({r['new_cross_late_pct']:.1f}%)")
print(f"  Late > Early across all 24 (pop x rep x k x u_max) cells: {int(q6_df['late_gt_early'].sum())}/24")

print(f"\n[DONE] All Stage 21 CSVs saved to: {OUT_DIR}")