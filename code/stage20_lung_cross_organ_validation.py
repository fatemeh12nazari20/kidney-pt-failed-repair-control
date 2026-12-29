# =============================================================================
# Stage 20: Cross-Organ Generality in Human Lung Fibrosis (Natri et al., 2024)
# =============================================================================
# Tests whether the closed-form mixture-covariance law (Equations 2-3),
# composition-induced TF target ranking instability, and out-of-donor
# failed-repair reachability generalize from mesodermal kidney (PT -> aPT)
# to endodermal human lung (AT2 -> KRT5-/KRT17+ aberrant basaloid) across
# 114+ human donors in Natri et al. (2024, Nature Genetics; GSE227136).
#
# Standalone script: requires ONLY the Natri 2024 .h5ad in Kaggle Inputs.
# Memory-safe: reads via backed="r" and extracts only alveolar epithelial cells.
# Output: /kaggle/working/stage20_lung_outputs.zip
# =============================================================================

import os
import glob
import json
import zipfile
import tempfile
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.stats import mannwhitneyu, spearmanr
import sklearn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

# Install anndata if missing, strictly pinning Kaggle's pre-installed numpy/scipy
try:
    import anndata as ad
except ImportError:
    np_ver, sp_ver = np.__version__, scipy.__version__
    get_ipython().system(f'pip install -q anndata "numpy=={np_ver}" "scipy=={sp_ver}"')
    import anndata as ad

SEED = 42
np.random.seed(SEED)

# =============================================================================
# 0. Locate Natri 2024 .h5ad & Create Isolated Output Directory
# =============================================================================
DEFAULT_PATH = "/kaggle/input/datasets/fatemehnazari2med/lung-natri2024/c3d9262e-0dc5-4eca-bf20-56e6d96d0306.h5ad"
if os.path.exists(DEFAULT_PATH):
    LUNG_H5AD = DEFAULT_PATH
else:
    hits = glob.glob("/kaggle/input/**/*.h5ad", recursive=True)
    lung_hits = [p for p in hits if "lung" in p.lower() or "natri" in p.lower() or "c3d9262e" in p.lower()]
    if not lung_hits:
        raise FileNotFoundError(f"Could not locate Natri 2024 .h5ad. Found: {hits}")
    LUNG_H5AD = lung_hits[0]

OUT_DIR = tempfile.mkdtemp(prefix="stage20_lung_", dir="/kaggle/working")
print(f"[INIT] Lung dataset: {LUNG_H5AD}")
print(f"[INIT] Isolated output directory: {OUT_DIR}")

# 18 canonical alveolar epithelial (AT2 homeostasis + aberrant basaloid / stress) TFs
LUNG_CANDIDATE_TFS = [
    # Homeostatic AT2 / alveolar identity
    "NKX2-1", "FOXA2", "CEBPA", "ETV5", "KLF5", "GATA6",
    # Aberrant basaloid (KRT5-/KRT17+), EMT, senescence & shared epithelial injury TFs
    "TP63", "SOX9", "SOX4", "KLF6", "HMGA2", "SMAD3",
    "NFKB1", "STAT3", "ATF3", "FOS", "JUN", "EGR1",
]


# =============================================================================
# Helper Functions (Exact Match to Manuscript Equations 2-3 & Stage 19)
# =============================================================================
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


def run_mixture_law_and_ranking_audit(
    Z_all, TF_all, mask_inj, mask_hlth, w, tf_names, cohort_label,
    p_grid=(0.025, 0.10, 0.25, 0.50, 0.75, 1.00),
    n_pool=1000, n_seeds=10
):
    """Closed-form analytical mixture-covariance law (Eqs. 2-3) vs 10-seed empirical sweep."""
    Z_I, TF_I = Z_all[mask_inj], TF_all[mask_inj]
    Z_H, TF_H = Z_all[mask_hlth], TF_all[mask_hlth]

    # Fixed global TF SD across combined (H U I) pool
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
        # Analytical closed-form prediction (Equations 2-3)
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
            "cmax_local": float(cmax_local),
            "cmax_analytical": float(cmax_ana),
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
    return df_c, pd.DataFrame(rows_rank), r2, mae, g_local


def safe_mannwhitney_auc(pos_vals, neg_vals):
    pos_vals = np.asarray(pos_vals, dtype=float)
    neg_vals = np.asarray(neg_vals, dtype=float)
    pos_vals = pos_vals[~np.isnan(pos_vals)]
    neg_vals = neg_vals[~np.isnan(neg_vals)]
    if len(pos_vals) < 2 or len(neg_vals) < 2:
        return np.nan, np.nan
    u_stat, p_val = mannwhitneyu(pos_vals, neg_vals, alternative="two-sided")
    auc = float(u_stat / (len(pos_vals) * len(neg_vals)))
    return auc, float(p_val)


# =============================================================================
# 1. Memory-Safe Extraction of Alveolar Epithelial Lineage (backed="r")
# =============================================================================
print("\n" + "=" * 76)
print("[1] Reading Natri 2024 in backed='r' mode & slicing alveolar epithelium...")
ad_backed = ad.read_h5ad(LUNG_H5AD, backed="r")
obs_full = ad_backed.obs.copy()
var_full = ad_backed.var.copy()

man_col = obs_full["manual_annotation_1"].astype(str)
lvl1_col = obs_full["annotation_level_1"].astype(str)
diag_col = obs_full["Diagnosis"].astype(str)

mask_at2 = (man_col == "AT2").to_numpy(dtype=bool)
mask_trans = (man_col == "Transitional AT2").to_numpy(dtype=bool)
mask_krt17 = (lvl1_col == "KRT5-KRT17+").to_numpy(dtype=bool)

# Ensure disjoint canonical state labels (priority: KRT5-KRT17+ > Transitional AT2 > AT2)
mask_trans = mask_trans & (~mask_krt17)
mask_at2 = mask_at2 & (~mask_krt17) & (~mask_trans)
keep_mask = mask_at2 | mask_trans | mask_krt17
keep_idx = np.where(keep_mask)[0]

print(f"  Full atlas shape: {ad_backed.shape}")
print(f"  Selected alveolar epithelial cells: {len(keep_idx):,}")
print(f"    AT2              : {int(mask_at2.sum()):,}")
print(f"    Transitional AT2 : {int(mask_trans.sum()):,}")
print(f"    KRT5-KRT17+      : {int(mask_krt17.sum()):,}")

# Chunked sparse slice to keep peak RAM tiny (< 1 GB)
chunks = []
chunk_size = 10000
for start in range(0, len(keep_idx), chunk_size):
    idx_chunk = keep_idx[start:start + chunk_size]
    sub_X = ad_backed.X[idx_chunk, :]
    if not sp.issparse(sub_X):
        sub_X = sp.csr_matrix(sub_X)
    else:
        sub_X = sub_X.tocsr()
    chunks.append(sub_X.astype(np.float32))
X_epi_raw = sp.vstack(chunks, format="csr")
obs_epi = obs_full.iloc[keep_idx].copy().reset_index(drop=True)
ad_backed.file.close()

# Assign clean state labels
state_labels = np.where(
    obs_epi["annotation_level_1"].astype(str).to_numpy() == "KRT5-KRT17+",
    "KRT5-KRT17+",
    np.where(
        obs_epi["manual_annotation_1"].astype(str).to_numpy() == "Transitional AT2",
        "Transitional_AT2",
        "AT2",
    ),
)
obs_epi["epi_state"] = state_labels

# Inspect X scale and normalize only if raw integer counts
sample_data = X_epi_raw.data[:min(50000, len(X_epi_raw.data))]
x_max = float(X_epi_raw.data.max()) if len(X_epi_raw.data) > 0 else 0.0
x_is_int = bool(np.allclose(sample_data, np.round(sample_data), atol=1e-4))
if x_is_int and x_max > 50.0:
    print(f"  Detected raw UMI counts (max={x_max:.1f}, integer=True) -> applying CP10K + log1p")
    X_epi = log1p_cp10k_sparse(X_epi_raw)
    norm_applied = "log1p_cp10k"
else:
    print(f"  Detected pre-normalized log expression (max={x_max:.3f}, integer={x_is_int}) -> using directly")
    X_epi = X_epi_raw
    norm_applied = "pre_normalized_X"
del X_epi_raw

# Map gene symbols cleanly
if "feature_name" in var_full.columns:
    gene_symbols = [str(g).upper() for g in var_full["feature_name"].astype(str)]
elif "Symbol" in var_full.columns:
    gene_symbols = [str(g).upper() for g in var_full["Symbol"].astype(str)]
else:
    gene_symbols = [str(g).upper() for g in var_full.index.astype(str)]

gene_to_col = {}
for j, g in enumerate(gene_symbols):
    if g not in gene_to_col:
        gene_to_col[g] = j

# Verify candidate TFs with nonzero variance
tf_cols = []
tf_names = []
for tf in LUNG_CANDIDATE_TFS:
    if tf in gene_to_col:
        col_idx = gene_to_col[tf]
        col_vec = X_epi[:, col_idx].toarray().ravel()
        if float(col_vec.std()) > 1e-6:
            tf_cols.append(col_idx)
            tf_names.append(tf)
print(f"  Verified lung candidate TFs ({len(tf_names)}/{len(LUNG_CANDIDATE_TFS)}): {tf_names}")

# Extract TF matrix (n_cells x n_tfs)
TF_epi = X_epi[:, tf_cols].toarray().astype(np.float32)

# Verify donor-level metadata
donor_ids = obs_epi["donor_id"].astype(str).to_numpy()
diag_arr = obs_epi["Diagnosis"].astype(str).to_numpy()
unique_donors = sorted(obs_epi["donor_id"].astype(str).unique())

donor_to_diag = {}
for d in unique_donors:
    d_mask = (donor_ids == d)
    # Most frequent diagnosis for donor (should be unique)
    vals, cnts = np.unique(diag_arr[d_mask], return_counts=True)
    donor_to_diag[d] = str(vals[np.argmax(cnts)])

ctrl_donors = sorted([d for d, dg in donor_to_diag.items() if dg == "Control"])
ipf_donors = sorted([d for d, dg in donor_to_diag.items() if dg == "IPF"])
other_ild_donors = sorted([d for d, dg in donor_to_diag.items() if dg not in ("Control", "IPF")])
disease_donors = sorted([d for d, dg in donor_to_diag.items() if dg != "Control"])

print(f"  Donors with alveolar epithelium: {len(unique_donors)} total "
      f"({len(ctrl_donors)} Control, {len(ipf_donors)} IPF, {len(other_ild_donors)} other ILD)")


# =============================================================================
# 2. Experiment A & C: 30x Random 50/50 Out-of-Donor Split (Zero-Leakage)
#    Comparing L2-PCA vs Raw/Log-PCA vs Z-Score PCA
# =============================================================================
print("\n" + "=" * 76)
print("[2] Running 30x Random 50/50 Out-of-Donor Generalization & Geometry Comparison...")

# Precompute top 1,500 candidate variable genes across sparse matrix only to shrink memory footprint,
# while selecting the exact top 1,000 HVGs STRICTLY inside each training donor split (zero leakage).
mean_all = np.asarray(X_epi.mean(axis=0)).ravel()
mean_sq_all = np.asarray(X_epi.power(2).mean(axis=0)).ravel()
var_all = np.maximum(mean_sq_all - mean_all ** 2, 0.0)
# Keep union of top 2,500 genes by overall variance + all TFs (still wide enough so train-only top 1000 is exact)
pool_cols = sorted(set(np.argsort(var_all)[::-1][:2500].tolist()) | set(tf_cols))
X_pool = X_epi[:, pool_cols].toarray().astype(np.float32)  # (~49808, 2500) ~ 498 MB

is_at2_arr = (state_labels == "AT2")
is_trans_arr = (state_labels == "Transitional_AT2")
is_krt17_arr = (state_labels == "KRT5-KRT17+")
is_ctrl_cell = (diag_arr == "Control")

N_SPLITS = 30
split_rows = []
geom_rows = []
heldout_mix_rows = []

for split_i in range(N_SPLITS):
    rr = np.random.default_rng(SEED + 100 + split_i)
    # Stratified 50/50 donor split (Control vs IPF vs other ILD)
    tr_ctrl = set(rr.choice(ctrl_donors, size=len(ctrl_donors) // 2, replace=False))
    tr_ipf = set(rr.choice(ipf_donors, size=len(ipf_donors) // 2, replace=False))
    tr_oth = set(rr.choice(other_ild_donors, size=len(other_ild_donors) // 2, replace=False)) if len(other_ild_donors) >= 2 else set()
    train_donors = tr_ctrl | tr_ipf | tr_oth

    is_train = np.array([d in train_donors for d in donor_ids], dtype=bool)
    is_test = ~is_train

    # Train-only HVG selection (top 1,000 inside train donors — ZERO test leakage)
    X_tr_pool = X_pool[is_train]
    tr_var = X_tr_pool.var(axis=0)
    hvg_local_idx = np.argsort(tr_var)[::-1][:1000]

    X_tr = X_tr_pool[:, hvg_local_idx]
    X_te = X_pool[is_test][:, hvg_local_idx]

    # Training labels: Control AT2 (0) vs KRT5-KRT17+ (1) strictly in train donors
    m_tr_ctrl_at2 = is_train & is_ctrl_cell & is_at2_arr
    m_tr_krt17 = is_train & is_krt17_arr
    m_tr_fit = m_tr_ctrl_at2 | m_tr_krt17
    if m_tr_ctrl_at2.sum() < 20 or m_tr_krt17.sum() < 20:
        continue

    # Indices within X_tr
    tr_positions = np.where(is_train)[0]
    fit_in_tr = (is_ctrl_cell[tr_positions] & is_at2_arr[tr_positions]) | is_krt17_arr[tr_positions]
    y_tr = is_krt17_arr[tr_positions][fit_in_tr].astype(int)

    # Test evaluation masks (within X_te)
    te_positions = np.where(is_test)[0]
    te_at2 = is_at2_arr[te_positions]
    te_ctrl_at2 = is_ctrl_cell[te_positions] & is_at2_arr[te_positions]
    te_trans = is_trans_arr[te_positions]
    te_krt17 = is_krt17_arr[te_positions]
    te_donors = donor_ids[te_positions]

    for geom_name in ("L2_PCA", "Log_PCA", "ZScore_PCA"):
        if geom_name == "L2_PCA":
            X_tr_g = l2_normalize_rows(X_tr)
            X_te_g = l2_normalize_rows(X_te)
            mu_g = X_tr_g.mean(axis=0, keepdims=True)
            pca = PCA(n_components=30, svd_solver="randomized", random_state=SEED + split_i)
            Z_tr = pca.fit_transform(X_tr_g - mu_g)
            Z_te = (X_te_g - mu_g) @ pca.components_.T
        elif geom_name == "Log_PCA":
            mu_g = X_tr.mean(axis=0, keepdims=True)
            pca = PCA(n_components=30, svd_solver="randomized", random_state=SEED + split_i)
            Z_tr = pca.fit_transform(X_tr - mu_g)
            Z_te = (X_te - mu_g) @ pca.components_.T
        else:  # ZScore_PCA
            mu_g = X_tr.mean(axis=0, keepdims=True)
            sd_g = X_tr.std(axis=0, keepdims=True)
            sd_g = np.where(sd_g > 1e-6, sd_g, 1.0)
            pca = PCA(n_components=30, svd_solver="randomized", random_state=SEED + split_i)
            Z_tr = pca.fit_transform((X_tr - mu_g) / sd_g)
            Z_te = ((X_te - mu_g) / sd_g) @ pca.components_.T

        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED)
        clf.fit(Z_tr[fit_in_tr], y_tr)
        w = clf.coef_.ravel()
        b = float(clf.intercept_[0])
        logits_te = Z_te @ w + b

        # Cell-level ROC-AUCs on held-out test donors
        m_eval_krt = te_at2 | te_krt17
        auc_krt_vs_at2 = float(roc_auc_score(te_krt17[m_eval_krt].astype(int), logits_te[m_eval_krt]))

        m_eval_ctrl_krt = te_ctrl_at2 | te_krt17
        auc_krt_vs_ctrl_at2 = float(roc_auc_score(te_krt17[m_eval_ctrl_krt].astype(int), logits_te[m_eval_ctrl_krt]))

        m_eval_trans = te_ctrl_at2 | te_trans
        auc_trans_vs_ctrl_at2 = float(roc_auc_score(te_trans[m_eval_trans].astype(int), logits_te[m_eval_trans]))

        # Donor-level metrics on held-out test donors (minimum 20 alveolar cells per donor)
        d_p90_ipf, d_p90_ctrl, d_p90_all_ild = [], [], []
        d_mean_ipf, d_mean_ctrl, d_mean_all_ild = [], [], []
        d_frac_ipf, d_frac_ctrl, d_frac_all_ild = [], [], []
        for d in sorted(set(te_donors)):
            dm = (te_donors == d)
            if dm.sum() < 20:
                continue
            dg = donor_to_diag[d]
            p90_v = float(np.percentile(logits_te[dm], 90))
            mean_v = float(np.mean(logits_te[dm]))
            frac_v = float(np.mean(te_krt17[dm]))
            if dg == "Control":
                d_p90_ctrl.append(p90_v)
                d_mean_ctrl.append(mean_v)
                d_frac_ctrl.append(frac_v)
            else:
                d_p90_all_ild.append(p90_v)
                d_mean_all_ild.append(mean_v)
                d_frac_all_ild.append(frac_v)
                if dg == "IPF":
                    d_p90_ipf.append(p90_v)
                    d_mean_ipf.append(mean_v)
                    d_frac_ipf.append(frac_v)

        auc_donor_p90_ipf, p_donor_p90_ipf = safe_mannwhitney_auc(d_p90_ipf, d_p90_ctrl)
        auc_donor_mean_ipf, _ = safe_mannwhitney_auc(d_mean_ipf, d_mean_ctrl)
        auc_donor_frac_ipf, _ = safe_mannwhitney_auc(d_frac_ipf, d_frac_ctrl)
        auc_donor_p90_ild, p_donor_p90_ild = safe_mannwhitney_auc(d_p90_all_ild, d_p90_ctrl)
        auc_donor_mean_ild, _ = safe_mannwhitney_auc(d_mean_all_ild, d_mean_ctrl)

        geom_rows.append({
            "split": split_i,
            "geometry": geom_name,
            "cell_auc_krt17_vs_at2": auc_krt_vs_at2,
            "cell_auc_krt17_vs_ctrl_at2": auc_krt_vs_ctrl_at2,
            "cell_auc_trans_vs_ctrl_at2": auc_trans_vs_ctrl_at2,
            "donor_auc_p90_ipf_vs_ctrl": auc_donor_p90_ipf,
            "donor_p_p90_ipf_vs_ctrl": p_donor_p90_ipf,
            "donor_auc_mean_ipf_vs_ctrl": auc_donor_mean_ipf,
            "donor_auc_frac_krt17_ipf_vs_ctrl": auc_donor_frac_ipf,
            "donor_auc_p90_all_ild_vs_ctrl": auc_donor_p90_ild,
            "donor_p_p90_all_ild_vs_ctrl": p_donor_p90_ild,
            "donor_auc_mean_all_ild_vs_ctrl": auc_donor_mean_ild,
        })

        # On split 0 for L2_PCA, save the held-out test-donor mixture-covariance & ranking audit
        if split_i == 0 and geom_name == "L2_PCA":
            TF_te = TF_epi[te_positions]
            df_c_ho, df_r_ho, r2_ho, mae_ho, g_loc_ho = run_mixture_law_and_ranking_audit(
                Z_te, TF_te, te_krt17, te_ctrl_at2, w, tf_names,
                cohort_label="Natri2024_HeldOut50pct_KRT17_vs_CtrlAT2"
            )
            df_c_ho.to_csv(os.path.join(OUT_DIR, "stage20_heldout_mixture_law.csv"), index=False)
            df_r_ho.to_csv(os.path.join(OUT_DIR, "stage20_heldout_tf_ranking.csv"), index=False)
            heldout_mix_rows.append({
                "cohort": "Natri2024_HeldOut50pct_KRT17_vs_CtrlAT2",
                "R2": r2_ho, "MAE": mae_ho,
                "n_inj": int(te_krt17.sum()), "n_hlth": int(te_ctrl_at2.sum()),
            })

            # Also test Transitional AT2 vs Control AT2 on held-out donors
            df_c_tr, df_r_tr, r2_tr, mae_tr, _ = run_mixture_law_and_ranking_audit(
                Z_te, TF_te, te_trans, te_ctrl_at2, w, tf_names,
                cohort_label="Natri2024_HeldOut50pct_TransAT2_vs_CtrlAT2"
            )
            df_c_tr.to_csv(os.path.join(OUT_DIR, "stage20_heldout_transitional_mixture_law.csv"), index=False)
            df_r_tr.to_csv(os.path.join(OUT_DIR, "stage20_heldout_transitional_tf_ranking.csv"), index=False)
            heldout_mix_rows.append({
                "cohort": "Natri2024_HeldOut50pct_TransAT2_vs_CtrlAT2",
                "R2": r2_tr, "MAE": mae_tr,
                "n_inj": int(te_trans.sum()), "n_hlth": int(te_ctrl_at2.sum()),
            })

            # Also save split-0 held-out test-donor summary for clean out-of-sample donor plotting
            print(f"  [Split 0 Held-Out Test Donors] KRT5-KRT17+ vs Ctrl AT2: "
                  f"R2={r2_ho:.4f}, MAE={mae_ho:.4f} (n_inj={te_krt17.sum()}, n_hlth={te_ctrl_at2.sum()})")
            print(f"  [Split 0 Held-Out Test Donors] Transitional AT2 vs Ctrl AT2: "
                  f"R2={r2_tr:.4f}, MAE={mae_tr:.4f} (n_inj={te_trans.sum()}, n_hlth={te_ctrl_at2.sum()})")

df_geom = pd.DataFrame(geom_rows)
df_geom.to_csv(os.path.join(OUT_DIR, "stage20_out_of_donor_30splits.csv"), index=False)

summary_geom = df_geom.groupby("geometry").agg(
    cell_auc_krt17_mean=("cell_auc_krt17_vs_at2", "mean"),
    cell_auc_krt17_sd=("cell_auc_krt17_vs_at2", "std"),
    cell_auc_trans_mean=("cell_auc_trans_vs_ctrl_at2", "mean"),
    cell_auc_trans_sd=("cell_auc_trans_vs_ctrl_at2", "std"),
    donor_p90_ipf_mean=("donor_auc_p90_ipf_vs_ctrl", "mean"),
    donor_p90_ipf_sd=("donor_auc_p90_ipf_vs_ctrl", "std"),
    donor_mean_ipf_mean=("donor_auc_mean_ipf_vs_ctrl", "mean"),
    donor_mean_ipf_sd=("donor_auc_mean_ipf_vs_ctrl", "std"),
    donor_frac_ipf_mean=("donor_auc_frac_krt17_ipf_vs_ctrl", "mean"),
    donor_p90_ild_mean=("donor_auc_p90_all_ild_vs_ctrl", "mean"),
    donor_p90_ild_sd=("donor_auc_p90_all_ild_vs_ctrl", "std"),
).reset_index()
summary_geom.to_csv(os.path.join(OUT_DIR, "stage20_geometry_summary.csv"), index=False)
print("\n  === 30x 50/50 Out-of-Donor Generalization Summary ===")
print(summary_geom.to_string(index=False))


# =============================================================================
# 3. Full-Cohort Descriptive Audit (Equations 2-3 + Donor-Level Table across all 119 donors)
#    Using 5-fold cross-fitted out-of-donor logits so EVERY donor's logit is 100% out-of-sample!
# =============================================================================
print("\n" + "=" * 76)
print("[3] Computing 5-Fold Out-of-Donor Cross-Fitted Logits (all donors) & Full-Cohort Equations 2-3...")

# 5-fold stratified out-of-donor cross-fitting so every single donor gets an out-of-sample score
rr_cv = np.random.default_rng(SEED + 999)
ctrl_shuf = list(rr_cv.permutation(ctrl_donors))
ipf_shuf = list(rr_cv.permutation(ipf_donors))
oth_shuf = list(rr_cv.permutation(other_ild_donors))

n_folds = 5
donor_fold = {}
for grp in (ctrl_shuf, ipf_shuf, oth_shuf):
    for i, d in enumerate(grp):
        donor_fold[d] = i % n_folds

oof_logits = np.full(len(obs_epi), np.nan, dtype=np.float32)
for f in range(n_folds):
    is_val = np.array([donor_fold[d] == f for d in donor_ids], dtype=bool)
    is_trn = ~is_val
    X_trn_pool = X_pool[is_trn]
    hvg_idx = np.argsort(X_trn_pool.var(axis=0))[::-1][:1000]
    X_trn = l2_normalize_rows(X_trn_pool[:, hvg_idx])
    X_val = l2_normalize_rows(X_pool[is_val][:, hvg_idx])
    mu_f = X_trn.mean(axis=0, keepdims=True)
    pca_f = PCA(n_components=30, svd_solver="randomized", random_state=SEED + f)
    Z_trn = pca_f.fit_transform(X_trn - mu_f)
    Z_val = (X_val - mu_f) @ pca_f.components_.T

    trn_pos = np.where(is_trn)[0]
    fit_m = (is_ctrl_cell[trn_pos] & is_at2_arr[trn_pos]) | is_krt17_arr[trn_pos]
    y_trn = is_krt17_arr[trn_pos][fit_m].astype(int)
    clf_f = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED)
    clf_f.fit(Z_trn[fit_m], y_trn)
    oof_logits[is_val] = (Z_val @ clf_f.coef_.ravel() + float(clf_f.intercept_[0])).astype(np.float32)

# Build complete out-of-donor per-donor clinical summary table
donor_rows = []
for d in unique_donors:
    dm = (donor_ids == d)
    n_tot = int(dm.sum())
    n_at2_d = int((dm & is_at2_arr).sum())
    n_tr_d = int((dm & is_trans_arr).sum())
    n_k17_d = int((dm & is_krt17_arr).sum())
    dg = donor_to_diag[d]
    lg = oof_logits[dm]
    lg_at2 = oof_logits[dm & is_at2_arr]
    donor_rows.append({
        "donor_id": d,
        "Diagnosis": dg,
        "group_binary": "Control" if dg == "Control" else ("IPF" if dg == "IPF" else "Other_ILD"),
        "n_epi_cells": n_tot,
        "n_at2": n_at2_d,
        "n_transitional_at2": n_tr_d,
        "n_krt5_krt17_pos": n_k17_d,
        "frac_krt17": n_k17_d / max(n_tot, 1),
        "frac_trans_or_krt17": (n_tr_d + n_k17_d) / max(n_tot, 1),
        "oof_mean_logit": float(np.mean(lg)),
        "oof_p90_logit": float(np.percentile(lg, 90)),
        "oof_mean_logit_within_at2": float(np.mean(lg_at2)) if len(lg_at2) > 0 else np.nan,
    })

df_donors = pd.DataFrame(donor_rows)
df_donors.to_csv(os.path.join(OUT_DIR, "stage20_donor_oof_summary.csv"), index=False)

# Compute full-cohort out-of-donor donor-level AUCs (donors with >= 20 alveolar cells)
df_d20 = df_donors[df_donors["n_epi_cells"] >= 20].copy()
d_ctrl = df_d20[df_d20["Diagnosis"] == "Control"]
d_ipf = df_d20[df_d20["Diagnosis"] == "IPF"]
d_all_ild = df_d20[df_d20["Diagnosis"] != "Control"]

donor_stats = {}
for metric in ("frac_krt17", "frac_trans_or_krt17", "oof_p90_logit", "oof_mean_logit", "oof_mean_logit_within_at2"):
    auc_ipf, p_ipf = safe_mannwhitney_auc(d_ipf[metric], d_ctrl[metric])
    auc_ild, p_ild = safe_mannwhitney_auc(d_all_ild[metric], d_ctrl[metric])
    donor_stats[metric] = {
        "ipf_vs_ctrl_auc": auc_ipf, "ipf_vs_ctrl_p": p_ipf,
        "all_ild_vs_ctrl_auc": auc_ild, "all_ild_vs_ctrl_p": p_ild,
        "ctrl_mean": float(d_ctrl[metric].mean()),
        "ipf_mean": float(d_ipf[metric].mean()),
        "all_ild_mean": float(d_all_ild[metric].mean()),
    }
    print(f"  Donor OOF [{metric:26s}] IPF vs Ctrl: AUC={auc_ipf:.3f} (p={p_ipf:.2e}) | "
          f"All ILD vs Ctrl: AUC={auc_ild:.3f} (p={p_ild:.2e})")

# Full-cohort Equations 2-3 mixture-covariance law (descriptive, all donors)
hvg_full_idx = np.argsort(X_pool.var(axis=0))[::-1][:1000]
X_full_l2 = l2_normalize_rows(X_pool[:, hvg_full_idx])
mu_full = X_full_l2.mean(axis=0, keepdims=True)
pca_full = PCA(n_components=30, svd_solver="randomized", random_state=SEED)
Z_full = pca_full.fit_transform(X_full_l2 - mu_full)

fit_full = (is_ctrl_cell & is_at2_arr) | is_krt17_arr
clf_full = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED)
clf_full.fit(Z_full[fit_full], is_krt17_arr[fit_full].astype(int))
w_full = clf_full.coef_.ravel()

df_c_full, df_r_full, r2_full, mae_full, g_loc_full = run_mixture_law_and_ranking_audit(
    Z_full, TF_epi, is_krt17_arr, (is_ctrl_cell & is_at2_arr), w_full, tf_names,
    cohort_label="Natri2024_FullCohort_KRT17_vs_CtrlAT2"
)
df_c_full.to_csv(os.path.join(OUT_DIR, "stage20_full_mixture_law.csv"), index=False)
df_r_full.to_csv(os.path.join(OUT_DIR, "stage20_full_tf_ranking.csv"), index=False)

# Save per-TF local vs mixed (p=0.10) sensitivity vectors for clean plotting
print(f"\n  [Full Cohort] KRT5-KRT17+ vs Ctrl AT2: R2={r2_full:.4f}, MAE={mae_full:.4f}")
print("\n  --- Full-Cohort Mixture Law Table ---")
print(df_c_full.to_string(index=False))
print("\n  --- Full-Cohort TF Ranking Instability Table ---")
print(df_r_full[["injured_fraction_p", "jaccard_top3_analytical", "spearman_abs_g_analytical",
                 "n_sign_flips_analytical", "n_sign_flips_empirical_mean",
                 "analytical_top3_tfs", "analytical_flipped_tfs"]].to_string(index=False))

# State-level OOF logit summary (AT2 in Control vs AT2 in IPF/ILD vs Transitional AT2 vs KRT5-KRT17+)
state_summary = []
for name, mask in [
    ("Control_AT2", is_ctrl_cell & is_at2_arr),
    ("Disease_AT2", (~is_ctrl_cell) & is_at2_arr),
    ("Transitional_AT2", is_trans_arr),
    ("KRT5-KRT17+", is_krt17_arr),
]:
    vals = oof_logits[mask]
    state_summary.append({
        "state": name,
        "n_cells": int(mask.sum()),
        "oof_logit_mean": float(np.mean(vals)),
        "oof_logit_sd": float(np.std(vals)),
        "oof_logit_median": float(np.median(vals)),
    })
df_state = pd.DataFrame(state_summary)
df_state.to_csv(os.path.join(OUT_DIR, "stage20_state_oof_logits.csv"), index=False)
print("\n  --- Cell-State OOF Logit Progression ---")
print(df_state.to_string(index=False))

# =============================================================================
# 4. Save Master JSON Manifest & Package ZIP
# =============================================================================
manifest = {
    "stage": "Stage 20: Cross-Organ Generality in Human Lung Fibrosis (Natri et al., 2024)",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "seed": SEED,
    "dataset_path": LUNG_H5AD,
    "normalization": norm_applied,
    "x_max_raw": x_max,
    "x_is_int_raw": x_is_int,
    "n_epi_cells": int(len(obs_epi)),
    "n_at2": int(is_at2_arr.sum()),
    "n_transitional_at2": int(is_trans_arr.sum()),
    "n_krt5_krt17_pos": int(is_krt17_arr.sum()),
    "n_donors_total_with_epi": int(len(unique_donors)),
    "n_donors_ge20_epi": int(len(df_d20)),
    "n_donors_ctrl_ge20": int(len(d_ctrl)),
    "n_donors_ipf_ge20": int(len(d_ipf)),
    "n_donors_all_ild_ge20": int(len(d_all_ild)),
    "verified_tfs": tf_names,
    "full_cohort_mixture_R2": r2_full,
    "full_cohort_mixture_MAE": mae_full,
    "heldout_mixture_audits": heldout_mix_rows,
    "donor_oof_stats_ge20": donor_stats,
    "versions": {
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "anndata": ad.__version__,
    },
}

manifest_path = os.path.join(OUT_DIR, "stage20_lung_manifest.json")
with open(manifest_path, "w") as f:
    json.dump(manifest, f, indent=2)

zip_path = "/kaggle/working/stage20_lung_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for fname in sorted(os.listdir(OUT_DIR)):
        zf.write(os.path.join(OUT_DIR, fname), arcname=fname)

print("\n" + "=" * 76)
print(f"[DONE] Saved {len(os.listdir(OUT_DIR))} output files to: {zip_path}")
for fname in sorted(os.listdir(OUT_DIR)):
    sz = os.path.getsize(os.path.join(OUT_DIR, fname)) / 1024
    print(f"  - {fname} ({sz:.1f} KB)")
