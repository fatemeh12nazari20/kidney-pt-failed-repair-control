"""
Stage 19: Zero-Leakage External Human Kidney Validation
=======================================================
Validates the frozen Mouse GSE139107 L2-PCA failed-repair scoring model,
closed-form mixture-covariance law (Equations 2-3), and composition-induced
TF target ranking instability across TWO completely independent human kidney
cohorts that played ZERO role in model training or upstream gene selection:

  1. Wilson et al. (2022, Nat Commun) — Human kidney cortex snRNA-seq
     (11,478 PT nuclei across 11 donors: 6 Normal/Control vs 5 DKD;
      explicit author labels PT [9,901] vs PTVCAM1 [1,577]).
  2. Kuppe et al. (2021, Nature; Kramann lab, Germany) — Human FACS-sorted
     CD10+ proximal tubule scRNA-seq (31,875 PT cells across 8 donors:
     5 Healthy [CDp3,4,5,6,8] vs 3 CKD [CDp1,2,7]).

Also tests a strictly Mouse-Only HVG frozen model (zero human data touched
at any step, including gene selection) on both external human cohorts.

Output: /kaggle/working/stage19_external_human_outputs.zip
"""

import os
import json
import zipfile
import tempfile
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.io import mmread
from scipy.stats import mannwhitneyu, spearmanr
import sklearn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import anndata as ad

warnings.filterwarnings("ignore")

SEED = 42
rng_global = np.random.default_rng(SEED)

# =============================================================================
# 0. Paths & Isolated Output Directory
# =============================================================================
MOUSE_H5AD = "/kaggle/input/notebooks/fatemehnazari2med/stage1-mouse-iri-dynamics/mouse_iri_pt_stage1_clean.h5ad"
KPMP_H5AD = "/kaggle/input/notebooks/fatemehnazari2med/stage0-kpmp-clean/kpmp_pt_stage0_clean.h5ad"
WILSON_H5AD = "/kaggle/input/datasets/fatemehnazari2med/manifoldextra/473d2e1c-a579-4682-96aa-b5b166d7b23e.h5ad"
KUPPE_DIR = "/kaggle/input/datasets/fatemehnazari2med/manifoldextra/Human_CD10plus/Human_CD10plus"

OUT_DIR = tempfile.mkdtemp(prefix="stage19_ext_", dir="/kaggle/working")
print(f"[INIT] Isolated output directory: {OUT_DIR}")

CANDIDATE_TFS = [
    "HNF4A", "PPARA", "ESRRG", "GATA3", "NFAT5", "CREB5",
    "NFKB1", "RELB", "KLF6", "GLIS3", "HIVEP2", "RREB1",
    "SOX9", "SOX4", "FOS", "STAT3", "SMAD3", "EGR1"
]

# Official Kuppe et al. (2021) patient clinical status from mahmoudibrahim/KidneyMap/patient_disease.txt
KUPPE_PATIENT_STATUS = {
    "CDp1": "CKD",
    "CDp2": "CKD",
    "CDp3": "Healthy",
    "CDp4": "Healthy",
    "CDp5": "Healthy",
    "CDp6": "Healthy",
    "CDp7": "CKD",
    "CDp8": "Healthy",
}


# =============================================================================
# Helper Functions
# =============================================================================
def to_dense_float32(X):
    if sp.issparse(X):
        return X.toarray().astype(np.float32)
    return np.asarray(X, dtype=np.float32)


def log1p_cp10k_sparse(X):
    """Apply standard CP10K library-size normalization + log1p to raw UMI counts."""
    if not sp.issparse(X):
        X = sp.csr_matrix(X)
    X = X.tocsr().astype(np.float32)
    row_sums = np.asarray(X.sum(axis=1)).ravel()
    scale = np.where(row_sums > 0, 1e4 / np.maximum(row_sums, 1e-12), 0.0).astype(np.float32)
    X = sp.diags(scale) @ X
    X.data = np.log1p(X.data)
    return X


def l2_normalize_rows(X):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / (norms + 1e-8)


def detect_mouse_labels(obs_mouse):
    """Robustly locate Mouse Control PT vs NewPT2 boolean arrays without pandas index misalignment."""
    n = len(obs_mouse)
    fr_col, tp_col, pt_col = None, None, None
    is_fr = np.zeros(n, dtype=bool)
    is_ctrl_tp = np.zeros(n, dtype=bool)
    is_healthy_pt = np.zeros(n, dtype=bool)

    for c in obs_mouse.columns:
        vals = obs_mouse[c].astype(str)
        m_fr = vals.str.contains(r"NewPT2|FR-PTC|Failed", case=False, regex=True).to_numpy(dtype=bool)
        if m_fr.sum() > is_fr.sum():
            is_fr = m_fr
            fr_col = c

        m_ctrl = vals.str.contains(r"control|ctrl|sham", case=False, regex=True).to_numpy(dtype=bool)
        if m_ctrl.sum() > is_ctrl_tp.sum():
            is_ctrl_tp = m_ctrl
            tp_col = c

        m_pt = vals.str.contains(r"PTS1|PTS2|PTS3|PT-S1|PT-S2|PT-S3", case=False, regex=True).to_numpy(dtype=bool)
        if m_pt.sum() > is_healthy_pt.sum():
            is_healthy_pt = m_pt
            pt_col = c

    if (is_ctrl_tp & is_healthy_pt).sum() >= 100:
        is_ctrl = is_ctrl_tp & is_healthy_pt
    elif is_ctrl_tp.sum() >= 100:
        is_ctrl = is_ctrl_tp
    else:
        is_ctrl = is_healthy_pt & (~is_fr)

    # Ensure disjoint classes
    is_ctrl = is_ctrl & (~is_fr)
    print(f"  Mouse obs columns: {list(obs_mouse.columns)}")
    print(f"  Detected label columns -> FR: {fr_col} ({is_fr.sum()}), Ctrl/TP: {tp_col} ({is_ctrl_tp.sum()}), PT-S1/2/3: {pt_col} ({is_healthy_pt.sum()})")
    if is_ctrl.sum() == 0 or is_fr.sum() == 0:
        for c in obs_mouse.columns:
            print(f"    [{c}] unique[:10]: {obs_mouse[c].astype(str).unique()[:10]}")
        raise ValueError(f"Could not find both Control ({is_ctrl.sum()}) and NewPT2 ({is_fr.sum()}) cells.")
    return is_ctrl, is_fr


def fit_frozen_mouse_model(X_mouse_raw, is_ctrl, is_fr, gene_list, n_pcs=30):
    """Fit frozen per-cell L2-PCA + balanced L2-logistic FR classifier strictly on mouse."""
    X_l2 = l2_normalize_rows(X_mouse_raw)
    mu_ref = X_l2.mean(axis=0, keepdims=True)
    X_centered = X_l2 - mu_ref
    pca = PCA(n_components=n_pcs, random_state=SEED)
    Z_mouse = pca.fit_transform(X_centered)

    mask_train = is_ctrl | is_fr
    y_train = is_fr[mask_train].astype(int)
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED)
    clf.fit(Z_mouse[mask_train], y_train)
    w = clf.coef_.ravel()
    b = float(clf.intercept_[0])
    return {
        "genes": list(gene_list),
        "mu_ref": mu_ref,
        "V": pca.components_.T,  # (n_genes, n_pcs)
        "w": w,
        "b": b,
        "n_ctrl": int(is_ctrl.sum()),
        "n_fr": int(is_fr.sum()),
    }


def project_to_frozen_mouse(X_target_dense, model):
    """Project target cells onto frozen mouse L2-PCA with zero target-cohort statistics."""
    X_l2 = l2_normalize_rows(X_target_dense)
    Z = (X_l2 - model["mu_ref"]) @ model["V"]
    logits = Z @ model["w"] + model["b"]
    return Z, logits


def align_matrix_to_genes(X_sparse_or_dense, src_genes_upper, target_genes):
    """Extract columns aligned to target_genes; missing genes filled with 0."""
    gene_to_idx = {}
    for idx, g in enumerate(src_genes_upper):
        if g not in gene_to_idx:
            gene_to_idx[g] = idx
    present_pos = []
    src_cols = []
    for pos, g in enumerate(target_genes):
        if g in gene_to_idx:
            present_pos.append(pos)
            src_cols.append(gene_to_idx[g])
    n_cells = X_sparse_or_dense.shape[0]
    out = np.zeros((n_cells, len(target_genes)), dtype=np.float32)
    if len(src_cols) > 0:
        sub = X_sparse_or_dense[:, src_cols]
        out[:, present_pos] = to_dense_float32(sub)
    return out, len(present_pos)


def ridge_B_from_moments(S_xx, S_zx, alpha_ratio=0.05):
    p = S_xx.shape[0]
    alpha_eff = alpha_ratio * float(np.mean(np.diag(S_xx)))
    return S_zx @ np.linalg.inv(S_xx + alpha_eff * np.eye(p))


def compute_cmax_and_g(B, w, k=3, u_max=2.0):
    g = B.T @ w
    cmax = u_max * float(np.sum(np.sort(np.abs(g))[::-1][:k]))
    return cmax, g


def jaccard_top_k(g1, g2, k=3):
    t1 = set(np.argsort(np.abs(g1))[::-1][:k])
    t2 = set(np.argsort(np.abs(g2))[::-1][:k])
    return len(t1 & t2) / len(t1 | t2)


def run_mixture_law_and_ranking_audit(Z_all, TF_all, mask_inj, mask_hlth, w, tf_names, cohort_label,
                                      p_grid=(0.025, 0.10, 0.25, 0.50, 0.75, 1.00),
                                      n_pool=1000, n_seeds=10):
    """Run closed-form analytical mixture-covariance law vs 10-seed empirical sweep + TF ranking instability."""
    Z_I, TF_I = Z_all[mask_inj], TF_all[mask_inj]
    Z_H, TF_H = Z_all[mask_hlth], TF_all[mask_hlth]

    # Fixed global TF SD across the combined (H U I) pool
    TF_comb = np.vstack([TF_H, TF_I])
    tf_sd = TF_comb.std(axis=0, ddof=0)
    tf_sd = np.where(tf_sd > 1e-8, tf_sd, 1.0)
    X_I = TF_I / tf_sd
    X_H = TF_H / tf_sd

    # Pure population moments
    mu_X_H, mu_X_I = X_H.mean(axis=0), X_I.mean(axis=0)
    mu_Z_H, mu_Z_I = Z_H.mean(axis=0), Z_I.mean(axis=0)
    dmu_X = mu_X_I - mu_X_H
    dmu_Z = mu_Z_I - mu_Z_H

    Xc_H, Zc_H = X_H - mu_X_H, Z_H - mu_Z_H
    Xc_I, Zc_I = X_I - mu_X_I, Z_I - mu_Z_I

    Sxx_H = (Xc_H.T @ Xc_H) / len(X_H)
    Szx_H = (Zc_H.T @ Xc_H) / len(X_H)
    Sxx_I = (Xc_I.T @ Xc_I) / len(X_I)
    Szx_I = (Zc_I.T @ Xc_I) / len(X_I)

    B_local = ridge_B_from_moments(Sxx_I, Szx_I)
    cmax_local, g_local = compute_cmax_and_g(B_local, w)

    rows_comp = []
    rows_rank = []

    for p in p_grid:
        # Analytical closed-form prediction
        Sxx_p = (1.0 - p) * Sxx_H + p * Sxx_I + p * (1.0 - p) * np.outer(dmu_X, dmu_X)
        Szx_p = (1.0 - p) * Szx_H + p * Szx_I + p * (1.0 - p) * np.outer(dmu_Z, dmu_X)
        B_ana = ridge_B_from_moments(Sxx_p, Szx_p)
        cmax_ana, g_ana = compute_cmax_and_g(B_ana, w)
        ana_ratio = cmax_ana / cmax_local

        jacc_ana = jaccard_top_k(g_ana, g_local, k=3)
        rho_ana = float(spearmanr(np.abs(g_ana), np.abs(g_local)).statistic)
        flips_ana_idx = np.where((g_ana * g_local) < 0)[0]
        flips_ana_names = ",".join([tf_names[i] for i in flips_ana_idx])
        top3_ana_names = ",".join([tf_names[i] for i in np.argsort(np.abs(g_ana))[::-1][:3]])

        # Empirical 10-seed sweep
        emp_ratios, emp_jacc, emp_rho, emp_flips = [], [], [], []
        n_I = max(5, int(round(n_pool * p)))
        n_H = n_pool - n_I
        for s in range(n_seeds):
            rr = np.random.default_rng(SEED + 1000 * s + int(round(p * 1000)))
            idx_I = rr.choice(len(X_I), size=n_I, replace=(n_I > len(X_I)))
            if n_H > 0:
                idx_H = rr.choice(len(X_H), size=n_H, replace=(n_H > len(X_H)))
                Xp = np.vstack([X_H[idx_H], X_I[idx_I]])
                Zp = np.vstack([Z_H[idx_H], Z_I[idx_I]])
            else:
                Xp, Zp = X_I[idx_I], Z_I[idx_I]
            Xpc = Xp - Xp.mean(axis=0, keepdims=True)
            Zpc = Zp - Zp.mean(axis=0, keepdims=True)
            B_emp = ridge_B_from_moments((Xpc.T @ Xpc) / len(Xp), (Zpc.T @ Xpc) / len(Xp))
            cmax_emp, g_emp = compute_cmax_and_g(B_emp, w)
            emp_ratios.append(cmax_emp / cmax_local)
            emp_jacc.append(jaccard_top_k(g_emp, g_local, k=3))
            emp_rho.append(float(spearmanr(np.abs(g_emp), np.abs(g_local)).statistic))
            emp_flips.append(int(np.sum((g_emp * g_local) < 0)))

        rows_comp.append({
            "cohort": cohort_label,
            "injured_fraction_p": p,
            "analytical_ratio_fixed_SD": ana_ratio,
            "empirical_mean_fixed_SD": float(np.mean(emp_ratios)),
            "empirical_sd_fixed_SD": float(np.std(emp_ratios)),
        })
        rows_rank.append({
            "cohort": cohort_label,
            "injured_fraction_p": p,
            "jaccard_top3_analytical": jacc_ana,
            "jaccard_top3_empirical_mean": float(np.mean(emp_jacc)),
            "jaccard_top3_empirical_sd": float(np.std(emp_jacc)),
            "spearman_abs_g_analytical": rho_ana,
            "spearman_abs_g_empirical_mean": float(np.mean(emp_rho)),
            "n_sign_flips_analytical": int(len(flips_ana_idx)),
            "n_sign_flips_empirical_mean": float(np.mean(emp_flips)),
            "analytical_flipped_tfs": flips_ana_names,
            "analytical_top3_tfs": top3_ana_names,
        })

    df_c = pd.DataFrame(rows_comp)
    y_true = df_c["empirical_mean_fixed_SD"].values
    y_pred = df_c["analytical_ratio_fixed_SD"].values
    r2 = float(1.0 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    return df_c, pd.DataFrame(rows_rank), r2, mae


# =============================================================================
# 1. Fit Frozen Mouse L2-PCA Models (Primary 799-gene + Strict Mouse-Only HVG)
# =============================================================================
print("\n" + "=" * 76)
print("[1] Fitting Frozen Mouse GSE139107 L2-PCA Models...")
ad_mouse = ad.read_h5ad(MOUSE_H5AD)
ad_kpmp_meta = ad.read_h5ad(KPMP_H5AD, backed="r")

mouse_genes_upper = [str(g).upper() for g in ad_mouse.var_names]
kpmp_genes_upper = [str(g).upper() for g in ad_kpmp_meta.var_names]
shared_799 = sorted(set(mouse_genes_upper) & set(kpmp_genes_upper))
shared_tfs = [t for t in CANDIDATE_TFS if t in set(shared_799)]
print(f"  Primary unified space: {len(shared_799)} shared symbols, {len(shared_tfs)} TFs")

is_ctrl_m, is_fr_m = detect_mouse_labels(ad_mouse.obs)

X_mouse_799, _ = align_matrix_to_genes(ad_mouse.X, mouse_genes_upper, shared_799)
model_799 = fit_frozen_mouse_model(X_mouse_799, is_ctrl_m, is_fr_m, shared_799)
print(f"  Frozen 799-gene model fitted on Mouse Control ({model_799['n_ctrl']}) vs NewPT2 ({model_799['n_fr']})")

# Strict Mouse-Only HVG model (top 1,000 highest-variance mouse genes — ZERO human data used!)
X_mouse_all = ad_mouse.X
if sp.issparse(X_mouse_all):
    mean_m = np.asarray(X_mouse_all.mean(axis=0)).ravel()
    mean_sq = np.asarray(X_mouse_all.power(2).mean(axis=0)).ravel()
    var_m = mean_sq - mean_m ** 2
else:
    var_m = np.var(X_mouse_all, axis=0)
top_idx = np.argsort(var_m)[::-1][:1000]
mouse_only_hvgs = sorted(set([mouse_genes_upper[i] for i in top_idx]) | (set(CANDIDATE_TFS) & set(mouse_genes_upper)))
X_mouse_hvg, _ = align_matrix_to_genes(ad_mouse.X, mouse_genes_upper, mouse_only_hvgs)
model_mouse_only = fit_frozen_mouse_model(X_mouse_hvg, is_ctrl_m, is_fr_m, mouse_only_hvgs)
print(f"  Strict Mouse-Only HVG model fitted ({len(mouse_only_hvgs)} genes, ZERO human genes consulted)")


# =============================================================================
# 2. External Cohort 1: Wilson et al. (2022, Nat Commun) — Human DKD snRNA-seq
# =============================================================================
print("\n" + "=" * 76)
print("[2] Validating on Wilson et al. (2022) Human Kidney Cortex snRNA-seq...")
ad_w = ad.read_h5ad(WILSON_H5AD)
pt_mask_w = ad_w.obs["author_cell_type"].astype(str).isin(["PT", "PTVCAM1"]).to_numpy(dtype=bool)
ad_w_pt = ad_w[pt_mask_w].copy()

w_genes_upper = [str(g).upper() for g in ad_w_pt.var["feature_name"].values]
X_w_raw = ad_w_pt.X
w_max = float(X_w_raw.data.max() if sp.issparse(X_w_raw) else np.max(X_w_raw))
w_is_counts = (w_max > 30.0)
print(f"  Wilson PT nuclei: {ad_w_pt.n_obs:,} (PT={(ad_w_pt.obs['author_cell_type']=='PT').sum():,}, "
      f"PTVCAM1={(ad_w_pt.obs['author_cell_type']=='PTVCAM1').sum():,}) | max_val={w_max:.1f} -> "
      f"{'applying log1p(CP10K)' if w_is_counts else 'already log-normalized'}")
if w_is_counts:
    X_w_norm = log1p_cp10k_sparse(X_w_raw)
else:
    X_w_norm = X_w_raw

# Project with Primary 799-gene model
X_w_799, n_w_799 = align_matrix_to_genes(X_w_norm, w_genes_upper, shared_799)
Z_w_799, logits_w_799 = project_to_frozen_mouse(X_w_799, model_799)

# Project with Strict Mouse-Only HVG model
X_w_hvg, n_w_hvg = align_matrix_to_genes(X_w_norm, w_genes_upper, mouse_only_hvgs)
_, logits_w_hvg = project_to_frozen_mouse(X_w_hvg, model_mouse_only)

y_w_vcam = (ad_w_pt.obs["author_cell_type"].astype(str) == "PTVCAM1").to_numpy(dtype=int)
auc_w_799 = float(roc_auc_score(y_w_vcam, logits_w_799))
auc_w_hvg = float(roc_auc_score(y_w_vcam, logits_w_hvg))
print(f"  Wilson Gene Overlap: {n_w_799}/{len(shared_799)} (primary) | {n_w_hvg}/{len(mouse_only_hvgs)} (mouse-only)")
print(f"  Wilson Cell-Level ROC-AUC (PTVCAM1 vs PT):")
print(f"    - Primary 799-gene frozen mouse L2-PCA : {auc_w_799:.4f}")
print(f"    - Strict Mouse-Only HVG frozen L2-PCA  : {auc_w_hvg:.4f}")

# Wilson Donor-Level Audit (11 donors: 5 DKD vs 6 Normal)
w_df = pd.DataFrame({
    "donor_id": ad_w_pt.obs["donor_id"].astype(str).values,
    "disease": ad_w_pt.obs["disease"].astype(str).values,
    "is_vcam1": y_w_vcam,
    "fr_logit": logits_w_799,
})
w_donors = []
for did, grp in w_df.groupby("donor_id"):
    vcam_grp = grp[grp["is_vcam1"] == 1]
    w_donors.append({
        "donor_id": did,
        "disease": grp["disease"].iloc[0],
        "is_dkd": int("diabetes" in grp["disease"].iloc[0].lower()),
        "n_pt": len(grp),
        "n_ptvcam1": int(grp["is_vcam1"].sum()),
        "frac_ptvcam1": float(grp["is_vcam1"].mean()),
        "mean_fr_logit": float(grp["fr_logit"].mean()),
        "p90_fr_logit": float(np.percentile(grp["fr_logit"], 90)),
        "mean_fr_within_ptvcam1": float(vcam_grp["fr_logit"].mean()) if len(vcam_grp) >= 5 else np.nan,
    })
df_w_donors = pd.DataFrame(w_donors).sort_values(["is_dkd", "donor_id"])
df_w_donors.to_csv(os.path.join(OUT_DIR, "wilson_donor_results.csv"), index=False)

w_donor_stats = []
for metric in ["mean_fr_logit", "p90_fr_logit", "frac_ptvcam1", "mean_fr_within_ptvcam1"]:
    sub = df_w_donors.dropna(subset=[metric])
    cases = sub[sub["is_dkd"] == 1][metric].values
    ctrls = sub[sub["is_dkd"] == 0][metric].values
    u_stat, p_val = mannwhitneyu(cases, ctrls, alternative="two-sided")
    auc = float(u_stat / (len(cases) * len(ctrls)))
    w_donor_stats.append({
        "cohort": "Wilson_2022_DKD_vs_Normal",
        "metric": metric,
        "n_case": len(cases),
        "n_control": len(ctrls),
        "case_mean": float(np.mean(cases)),
        "control_mean": float(np.mean(ctrls)),
        "ROC_AUC": auc,
        "p_value_two_sided": float(p_val),
    })
df_w_stats = pd.DataFrame(w_donor_stats)
print("\n  Wilson Donor-Level Audit (5 DKD vs 6 Normal):")
print(df_w_stats[["metric", "case_mean", "control_mean", "ROC_AUC", "p_value_two_sided"]].to_string(index=False))

# Wilson Mixture-Covariance Law & Target Ranking Instability
tf_indices_w = [shared_799.index(t) for t in shared_tfs]
TF_w = X_w_799[:, tf_indices_w]
df_w_comp, df_w_rank, r2_w, mae_w = run_mixture_law_and_ranking_audit(
    Z_w_799, TF_w, mask_inj=(y_w_vcam == 1), mask_hlth=(y_w_vcam == 0),
    w=model_799["w"], tf_names=shared_tfs, cohort_label="Wilson_2022_PTVCAM1_vs_PT"
)
print(f"\n  Wilson Analytical Mixture-Covariance Law: R^2 = {r2_w:.4f}, MAE = {mae_w:.4f}")
print(f"  Wilson Min Top-3 Jaccard (emp/ana): {df_w_rank['jaccard_top3_empirical_mean'].min():.2f} / "
      f"{df_w_rank['jaccard_top3_analytical'].min():.2f} | Max analytical sign flips: {df_w_rank['n_sign_flips_analytical'].max()}")


# =============================================================================
# 3. External Cohort 2: Kuppe et al. (2021, Nature) — German CD10+ PT scRNA-seq
# =============================================================================
print("\n" + "=" * 76)
print("[3] Validating on Kuppe et al. (2021, Nature) Independent German CD10+ PT scRNA-seq...")
kuppe_col = pd.read_csv(os.path.join(KUPPE_DIR, "PTmap_UMI_counts_colData.txt"))
kuppe_row = pd.read_csv(os.path.join(KUPPE_DIR, "PTmap_UMI_counts_rowData.txt"))
X_k_raw = mmread(os.path.join(KUPPE_DIR, "PTmap_UMI_counts.mtx")).tocsr()

if X_k_raw.shape[0] == len(kuppe_row) and X_k_raw.shape[1] == len(kuppe_col):
    X_k_raw = X_k_raw.T.tocsr()
assert X_k_raw.shape == (len(kuppe_col), len(kuppe_row)), f"Shape mismatch: {X_k_raw.shape}"

k_genes_upper = [str(g).upper() for g in kuppe_row["Gene.Symbol"].values]
X_k_norm = log1p_cp10k_sparse(X_k_raw)

# Project with Primary 799-gene & Strict Mouse-Only HVG models
X_k_799, n_k_799 = align_matrix_to_genes(X_k_norm, k_genes_upper, shared_799)
Z_k_799, logits_k_799 = project_to_frozen_mouse(X_k_799, model_799)

X_k_hvg, n_k_hvg = align_matrix_to_genes(X_k_norm, k_genes_upper, mouse_only_hvgs)
_, logits_k_hvg = project_to_frozen_mouse(X_k_hvg, model_mouse_only)

kuppe_col["disease"] = kuppe_col["Patient ID"].map(KUPPE_PATIENT_STATUS)
kuppe_col["is_ckd"] = (kuppe_col["disease"] == "CKD").astype(int)
kuppe_col["fr_logit_799"] = logits_k_799
kuppe_col["fr_logit_mouse_only"] = logits_k_hvg

# Canonical injury markers for biological check in Kuppe
for mg in ["VCAM1", "HAVCR1", "SOX9", "PROM1", "SLC34A1", "LRP2", "HNF4A"]:
    if mg in k_genes_upper:
        idx_m = k_genes_upper.index(mg)
        kuppe_col[mg] = to_dense_float32(X_k_norm[:, idx_m]).ravel()

vcam_pos = (kuppe_col["VCAM1"].to_numpy() > 0) if "VCAM1" in kuppe_col.columns else np.zeros(len(kuppe_col), dtype=bool)

auc_k_ckd_799 = float(roc_auc_score(kuppe_col["is_ckd"].values, logits_k_799))
auc_k_ckd_hvg = float(roc_auc_score(kuppe_col["is_ckd"].values, logits_k_hvg))
auc_k_vcam_799 = float(roc_auc_score(vcam_pos.astype(int), logits_k_799))
auc_k_vcam_hvg = float(roc_auc_score(vcam_pos.astype(int), logits_k_hvg))

print(f"  Kuppe PT cells: {len(kuppe_col):,} (CKD={kuppe_col['is_ckd'].sum():,}, Healthy={(1-kuppe_col['is_ckd']).sum():,}) | "
      f"VCAM1+={vcam_pos.sum():,} ({vcam_pos.mean()*100:.1f}%)")
print(f"  Kuppe Gene Overlap: {n_k_799}/{len(shared_799)} (primary) | {n_k_hvg}/{len(mouse_only_hvgs)} (mouse-only)")
print(f"  Kuppe Cell-Level ROC-AUC:")
print(f"    - VCAM1+ vs VCAM1- PT (799-gene / Mouse-Only HVG): {auc_k_vcam_799:.4f} / {auc_k_vcam_hvg:.4f}")
print(f"    - CKD vs Healthy PT   (799-gene / Mouse-Only HVG): {auc_k_ckd_799:.4f} / {auc_k_ckd_hvg:.4f}")

# Subcluster summary in Kuppe
sub_k = kuppe_col.groupby("Annotation.Level.3")[["fr_logit_799", "VCAM1", "HAVCR1", "SLC34A1", "LRP2", "is_ckd"]].mean()
sub_k["n_cells"] = kuppe_col.groupby("Annotation.Level.3").size()
sub_k.to_csv(os.path.join(OUT_DIR, "kuppe_subcluster_summary.csv"))
print("\n  Kuppe Subcluster Summary (Annotation.Level.3):")
print(sub_k.sort_values("fr_logit_799", ascending=False).to_string())

# Kuppe Donor-Level Audit (3 CKD vs 5 Healthy)
k_donors = []
for pid, grp in kuppe_col.groupby("Patient ID"):
    k_donors.append({
        "patient_id": pid,
        "disease": grp["disease"].iloc[0],
        "is_ckd": int(grp["is_ckd"].iloc[0]),
        "n_pt": len(grp),
        "frac_vcam1_pos": float((grp["VCAM1"] > 0).mean()) if "VCAM1" in grp.columns else np.nan,
        "mean_fr_logit": float(grp["fr_logit_799"].mean()),
        "p90_fr_logit": float(np.percentile(grp["fr_logit_799"], 90)),
    })
df_k_donors = pd.DataFrame(k_donors).sort_values(["is_ckd", "patient_id"])
df_k_donors.to_csv(os.path.join(OUT_DIR, "kuppe_donor_results.csv"), index=False)

k_donor_stats = []
for metric in ["mean_fr_logit", "p90_fr_logit", "frac_vcam1_pos"]:
    cases = df_k_donors[df_k_donors["is_ckd"] == 1][metric].values
    ctrls = df_k_donors[df_k_donors["is_ckd"] == 0][metric].values
    u_stat, p_val = mannwhitneyu(cases, ctrls, alternative="two-sided")
    auc = float(u_stat / (len(cases) * len(ctrls)))
    k_donor_stats.append({
        "cohort": "Kuppe_2021_CKD_vs_Healthy",
        "metric": metric,
        "n_case": len(cases),
        "n_control": len(ctrls),
        "case_mean": float(np.mean(cases)),
        "control_mean": float(np.mean(ctrls)),
        "ROC_AUC": auc,
        "p_value_two_sided": float(p_val),
    })
df_k_stats = pd.DataFrame(k_donor_stats)
print("\n  Kuppe Donor-Level Audit (3 CKD vs 5 Healthy):")
print(df_k_stats[["metric", "case_mean", "control_mean", "ROC_AUC", "p_value_two_sided"]].to_string(index=False))

# Kuppe Mixture-Covariance Law & Target Ranking Instability (both CKD vs Healthy AND VCAM1+ vs VCAM1-)
TF_k = X_k_799[:, tf_indices_w]
df_k_comp_ckd, df_k_rank_ckd, r2_k_ckd, mae_k_ckd = run_mixture_law_and_ranking_audit(
    Z_k_799, TF_k, mask_inj=(kuppe_col["is_ckd"].to_numpy() == 1), mask_hlth=(kuppe_col["is_ckd"].to_numpy() == 0),
    w=model_799["w"], tf_names=shared_tfs, cohort_label="Kuppe_2021_CKD_vs_Healthy"
)
df_k_comp_vcam, df_k_rank_vcam, r2_k_vcam, mae_k_vcam = run_mixture_law_and_ranking_audit(
    Z_k_799, TF_k, mask_inj=vcam_pos, mask_hlth=(~vcam_pos),
    w=model_799["w"], tf_names=shared_tfs, cohort_label="Kuppe_2021_VCAM1pos_vs_neg"
)
print(f"\n  Kuppe Mixture Law (CKD vs Healthy):   R^2 = {r2_k_ckd:.4f}, MAE = {mae_k_ckd:.4f}")
print(f"  Kuppe Mixture Law (VCAM1+ vs VCAM1-): R^2 = {r2_k_vcam:.4f}, MAE = {mae_k_vcam:.4f}")
print(f"  Kuppe Min Top-3 Jaccard (CKD / VCAM1+): "
      f"{df_k_rank_ckd['jaccard_top3_empirical_mean'].min():.2f} / {df_k_rank_vcam['jaccard_top3_empirical_mean'].min():.2f} | "
      f"Max analytical sign flips: {df_k_rank_ckd['n_sign_flips_analytical'].max()} / {df_k_rank_vcam['n_sign_flips_analytical'].max()}")


# =============================================================================
# 4. Save Unified Outputs & Clean ZIP Archive
# =============================================================================
pd.concat([df_w_stats, df_k_stats], ignore_index=True).to_csv(
    os.path.join(OUT_DIR, "external_human_donor_stats.csv"), index=False
)
pd.concat([df_w_comp, df_k_comp_ckd, df_k_comp_vcam], ignore_index=True).to_csv(
    os.path.join(OUT_DIR, "external_human_mixture_law.csv"), index=False
)
pd.concat([df_w_rank, df_k_rank_ckd, df_k_rank_vcam], ignore_index=True).to_csv(
    os.path.join(OUT_DIR, "external_human_target_ranking_instability.csv"), index=False
)

summary = {
    "pipeline_version": "Stage19_External_ZeroLeakage_Human_Validation",
    "utc_timestamp": datetime.now(timezone.utc).isoformat(),
    "software_versions": {
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "anndata": ad.__version__,
    },
    "wilson_2022": {
        "n_pt_nuclei": int(ad_w_pt.n_obs),
        "n_ptvcam1": int(y_w_vcam.sum()),
        "n_donors": int(len(df_w_donors)),
        "gene_overlap_799": int(n_w_799),
        "gene_overlap_mouse_only": int(n_w_hvg),
        "cell_auc_799": auc_w_799,
        "cell_auc_mouse_only_hvg": auc_w_hvg,
        "mixture_law_R2": r2_w,
        "mixture_law_MAE": mae_w,
    },
    "kuppe_2021": {
        "n_pt_cells": int(len(kuppe_col)),
        "n_ckd_cells": int(kuppe_col["is_ckd"].sum()),
        "n_vcam1_pos": int(vcam_pos.sum()),
        "n_donors": int(len(df_k_donors)),
        "gene_overlap_799": int(n_k_799),
        "gene_overlap_mouse_only": int(n_k_hvg),
        "cell_auc_vcam1_799": auc_k_vcam_799,
        "cell_auc_vcam1_mouse_only_hvg": auc_k_vcam_hvg,
        "cell_auc_ckd_799": auc_k_ckd_799,
        "cell_auc_ckd_mouse_only_hvg": auc_k_ckd_hvg,
        "mixture_law_ckd_R2": r2_k_ckd,
        "mixture_law_ckd_MAE": mae_k_ckd,
        "mixture_law_vcam1_R2": r2_k_vcam,
        "mixture_law_vcam1_MAE": mae_k_vcam,
    },
}
with open(os.path.join(OUT_DIR, "stage19_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

zip_path = "/kaggle/working/stage19_external_human_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for fn in sorted(os.listdir(OUT_DIR)):
        zf.write(os.path.join(OUT_DIR, fn), arcname=fn)

print("\n" + "=" * 76)
print(f"[DONE] Clean Stage 19 archive written: {zip_path}")
for fn in sorted(os.listdir(OUT_DIR)):
    fp = os.path.join(OUT_DIR, fn)
    print(f"  - {fn:45s} ({os.path.getsize(fp):8,d} bytes)")
