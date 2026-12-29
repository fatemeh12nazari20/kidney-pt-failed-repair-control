#!/usr/bin/env python3
"""
REGEN-HORIZON — Unified Stage 14–18 Clean Reproducibility & Extension Pipeline
================================================================================
Single self-contained, zero-stale-file Kaggle script that runs inside a fresh
`tempfile.mkdtemp()` directory and produces ONE verified archive:
`/kaggle/working/stage14_18_unified_outputs.zip`.

Modules included (ALL executed in one clean run, seed=42):
  [Stage 14] Complete Reproducibility & Bug Fixes:
    - Fresh mkdtemp() output folder (zero mixing with prior runs)
    - Complete `model_configuration.json` with library versions & metadata
    - Exact 5!=120 permutation p = 1/120 = 0.00833 (no +1 bias on exact enum)
    - Exploratory within-RPTEC 4!=24 sensitivity permutation (p = 1/24 = 0.0417)
    - MLPRegressor with `early_stopping=True` matching Methods
    - Consistent C_max, Gramian EffRank, Mahalanobis D_H + boundary crossing,
      and full OT predicted vs observed distributions (mean & SD)

  [Stage 15] True Biological-Animal-Level Validation (Leakage-Free):
    - Maps technical libraries (`1_1, 1_2 -> Animal 1`; `2_1, 2_2 -> Animal 2`;
      `3 -> Animal 3`) to true biological animals (n=3 per timepoint)
    - Strictly nested Leave-One-Animal-Out CV (scaling, PCA, and Sinkhorn OT
      fitted ONLY on training animals; evaluated on held-out animal via
      Wasserstein-1 distance vs Identity/Mean-Shift baselines and R^2)
    - Critical defense of operator B: held-out R^2_FR-axis for `w^T B x + b'`
      and inter-animal stability of `g = B^T w` (pairwise cosine, Spearman
      rank correlation, Top-3 Jaccard, and sign consistency across mice)

  [Stage 16] Clinical Composition Audit (FR Score vs aPT Fraction):
    - 10,000-iteration donor-level bootstrap 95% CIs for S_FR, f_aPT,
      within-aPT mean FR score, and AUC difference (f_aPT - S_FR)
    - Repeated Stratified 5-Fold CV comparing nested logistic models:
      M1 (Y ~ f_aPT), M2 (Y ~ S_FR), M3 (Y ~ f_aPT + S_FR)

  [Stage 17] Out-of-Donor Generalization of Analytical Mixture-Covariance Law:
    - 30 random 50/50 donor-level splits of KPMP (79 donors)
    - Pure-population moments estimated strictly on Train donors
    - Empirical mixtures sampled strictly from held-out Test donors
    - Reports out-of-donor R^2 and MAE (mean +/- SD) for both reference strata

  [Stage 18] Composition-Induced Target Ranking Instability & Sign Flips:
    - Top-3 TF Jaccard similarity J(p) = |S3(p) ∩ S3(1)| / |S3(p) ∪ S3(1)|
    - Spearman rank correlation of |g(p)| vs |g(1)|
    - Sign-flip detection g_j(p) * g_j(1) < 0 (empirical 10-seed & analytical)
"""

import os
import sys
import glob
import json
import shutil
import tempfile
import datetime
import itertools
import urllib.request
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.stats import mannwhitneyu, spearmanr, wasserstein_distance
import sklearn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

try:
    import anndata as ad
except ImportError:
    raise ImportError("Please run `!pip install -q anndata` in a cell before executing this script.")

# =============================================================================
# 0. FRESH OUTPUT DIRECTORY & GLOBAL CONFIGURATION
# =============================================================================
WORK_ROOT = "/kaggle/working" if os.path.exists("/kaggle/working") else "."
OUT_DIR = tempfile.mkdtemp(prefix="stage14_18_", dir=WORK_ROOT)
print(f"[INIT] Fresh isolated output directory: {OUT_DIR}")

SEED = 42
N_PCS = 30
U_MAX = 2.0
SINKHORN_ITER = 80
SINKHORN_EPS_SCALE = 0.15
N_PERM_MC = 1000
N_BOOT_DONOR = 10000
N_OOD_SPLITS = 30
COMP_FRACS = [0.025, 0.10, 0.25, 0.50, 0.75, 1.00]
COMP_N = 1000
COMP_SEEDS = list(range(10))

CANDIDATE_TFS = [
    "HNF4A", "HNF4G", "PPARA", "ESRRG", "ESRRA", "PPARGC1A", "NR1H4", "MAF",
    "GATA3", "KLF15", "NFAT5", "CREB5", "NFKB1", "NFKB2", "RELB", "RELA",
    "KLF6", "GLIS3", "HIVEP2", "RREB1", "SOX9", "SOX4", "JUN", "JUNB",
    "FOS", "FOSL1", "FOSL2", "ATF3", "STAT3", "BACH1", "TEAD1", "WWTR1",
    "SMAD3", "EGR1"
]

CANONICAL_12_MARKERS = [
    ("SLC34A1", "Healthy_PT"), ("LRP2", "Healthy_PT"), ("CUBN", "Healthy_PT"),
    ("SLC5A2", "Healthy_PT"), ("ALDOB", "Healthy_PT"), ("HNF4A", "Healthy_PT"),
    ("VCAM1", "Failed_Repair"), ("HAVCR1", "Failed_Repair"), ("PROM1", "Failed_Repair"),
    ("CCL2", "Failed_Repair"), ("TPM1", "Failed_Repair"), ("SOX9", "Failed_Repair"),
]


def find_input_file(pattern):
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    if not hits:
        hits = glob.glob(f"/kaggle/working/**/{pattern}", recursive=True)
    if not hits:
        raise FileNotFoundError(f"Could not locate {pattern}")
    return hits[0]


def to_dense_float(X):
    return X.toarray().astype(np.float64) if sp.issparse(X) else np.asarray(X, dtype=np.float64)


def l2_normalize_rows(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def fit_ridge_operator(X_tf, Z_state, alpha_ratio=0.05):
    Xc = X_tf - X_tf.mean(axis=0, keepdims=True)
    Zc = Z_state - Z_state.mean(axis=0, keepdims=True)
    XtX = Xc.T @ Xc
    alpha_eff = alpha_ratio * np.mean(np.diag(XtX))
    B = np.linalg.solve(XtX + alpha_eff * np.eye(Xc.shape[1]), Xc.T @ Zc).T
    return B, float(alpha_eff)


def cmax_from_B(B, w, k=3, u_max=U_MAX):
    g = np.abs(B.T @ w)
    return float(u_max * np.sum(np.sort(g)[::-1][:k]))


def topk_set(g_vec, k=3):
    return set(np.argsort(np.abs(g_vec))[::-1][:k].tolist())


def jaccard_sim(s1, s2):
    return float(len(s1 & s2) / len(s1 | s2)) if (s1 | s2) else 1.0


def shannon_eff_rank(eigs):
    e = np.maximum(np.asarray(eigs, dtype=float), 0.0)
    s = e.sum()
    if s <= 0:
        return 0.0
    p = e / s
    p = p[p > 0]
    return float(np.exp(-np.sum(p * np.log(p))))


def sinkhorn_barycenter(Z_src, Z_tgt, n_iter=SINKHORN_ITER, eps_scale=SINKHORN_EPS_SCALE):
    C = np.sum((Z_src[:, None, :] - Z_tgt[None, :, :]) ** 2, axis=2)
    eps = eps_scale * float(np.median(C))
    K = np.exp(-C / max(eps, 1e-8))
    u = np.ones(Z_src.shape[0]) / Z_src.shape[0]
    v = np.ones(Z_tgt.shape[0]) / Z_tgt.shape[0]
    a = np.ones(Z_src.shape[0]) / Z_src.shape[0]
    b = np.ones(Z_tgt.shape[0]) / Z_tgt.shape[0]
    for _ in range(n_iter):
        u = a / (K @ v + 1e-12)
        v = b / (K.T @ u + 1e-12)
    P = (u[:, None] * K) * v[None, :]
    row_sums = P.sum(axis=1, keepdims=True) + 1e-12
    Z_bary = (P / row_sums) @ Z_tgt
    return Z_bary, P


def audit_donor_group(case_vals, ctrl_vals, label):
    case_vals = np.asarray(case_vals, dtype=float)
    ctrl_vals = np.asarray(ctrl_vals, dtype=float)
    case_vals = case_vals[~np.isnan(case_vals)]
    ctrl_vals = ctrl_vals[~np.isnan(ctrl_vals)]
    res = mannwhitneyu(case_vals, ctrl_vals, alternative="two-sided")
    y = np.r_[np.ones(len(case_vals)), np.zeros(len(ctrl_vals))]
    s = np.r_[case_vals, ctrl_vals]
    auc = float(roc_auc_score(y, s))
    auc_from_u = float(res.statistic / (len(case_vals) * len(ctrl_vals)))
    assert np.isclose(auc, auc_from_u, atol=1e-6), f"AUC/U mismatch: {auc} vs {auc_from_u}"
    return {
        "comparison": label,
        "n_case": int(len(case_vals)),
        "n_control": int(len(ctrl_vals)),
        "case_mean": float(np.mean(case_vals)),
        "control_mean": float(np.mean(ctrl_vals)),
        "U_statistic": float(res.statistic),
        "ROC_AUC": auc,
        "p_value_two_sided": float(res.pvalue),
    }


def _fast_batch_auc(s1, s0):
    """Exact vectorized Mann-Whitney ROC-AUC for batches (B, n1) vs (B, n0)."""
    diff = s1[:, :, None] - s0[:, None, :]
    return np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64), axis=(1, 2))


def bootstrap_auc_ci(case_vals, ctrl_vals, n_boot=N_BOOT_DONOR, seed=SEED):
    rng = np.random.default_rng(seed)
    c1 = np.asarray(case_vals, dtype=float)
    c0 = np.asarray(ctrl_vals, dtype=float)
    c1, c0 = c1[~np.isnan(c1)], c0[~np.isnan(c0)]
    aucs = np.empty(n_boot, dtype=float)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        sz = min(chunk, n_boot - start)
        s1 = c1[rng.integers(0, len(c1), size=(sz, len(c1)))]
        s0 = c0[rng.integers(0, len(c0), size=(sz, len(c0)))]
        aucs[start:start + sz] = _fast_batch_auc(s1, s0)
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def bootstrap_paired_auc_diff_ci(case_a, ctrl_a, case_b, ctrl_b, n_boot=N_BOOT_DONOR, seed=SEED):
    """Exact vectorized paired bootstrap 95% CI for AUC(a) - AUC(b)."""
    rng = np.random.default_rng(seed)
    n1, n0 = len(case_a), len(ctrl_a)
    diffs = np.empty(n_boot, dtype=float)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        sz = min(chunk, n_boot - start)
        i1 = rng.integers(0, n1, size=(sz, n1))
        i0 = rng.integers(0, n0, size=(sz, n0))
        diffs[start:start + sz] = _fast_batch_auc(case_a[i1], ctrl_a[i0]) - _fast_batch_auc(case_b[i1], ctrl_b[i0])
    return float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


# =============================================================================
# 1. LOAD DATASETS & UNIFIED 799-GENE SPACE
# =============================================================================
print("=" * 76)
print("[1] Loading Human KPMP and Mouse IRI H5AD datasets...")
kpmp_path = find_input_file("kpmp_pt_stage0_clean.h5ad")
mouse_path = find_input_file("mouse_iri_pt_stage1_clean.h5ad")
adata_h = ad.read_h5ad(kpmp_path)
adata_m = ad.read_h5ad(mouse_path)

h_var_upper = {g.upper(): g for g in adata_h.var_names}
m_var_upper = {g.upper(): g for g in adata_m.var_names}
shared_upper = sorted(set(h_var_upper.keys()) & set(m_var_upper.keys()))
shared_tfs = [tf for tf in CANDIDATE_TFS if tf in shared_upper]
tf_idx_in_shared = [shared_upper.index(tf) for tf in shared_tfs]

print(f"  Human PT: {adata_h.n_obs:,} | Mouse PT: {adata_m.n_obs:,}")
print(f"  Shared symbols: {len(shared_upper)} | Shared TFs: {len(shared_tfs)}")

Xm_raw = to_dense_float(adata_m[:, [m_var_upper[g] for g in shared_upper]].X)
Xh_raw = to_dense_float(adata_h[:, [h_var_upper[g] for g in shared_upper]].X)

# L2-PCA (Target-cohort-independent normalization at inference)
Xm_l2 = l2_normalize_rows(Xm_raw)
Xh_l2 = l2_normalize_rows(Xh_raw)
mu_m_l2 = Xm_l2.mean(axis=0, keepdims=True)
pca_l2 = PCA(n_components=N_PCS, random_state=SEED)
Zm_l2 = pca_l2.fit_transform(Xm_l2 - mu_m_l2)
Zh_l2 = pca_l2.transform(Xh_l2 - mu_m_l2)

# z-PCA on exact same 799 genes (for controlled 2x2 OT audit)
mu_m_z = Xm_raw.mean(axis=0, keepdims=True)
sd_m_z = Xm_raw.std(axis=0, keepdims=True) + 1e-8
Xm_z = (Xm_raw - mu_m_z) / sd_m_z
pca_z = PCA(n_components=N_PCS, random_state=SEED)
Zm_z = pca_z.fit_transform(Xm_z)

m_ct = adata_m.obs["celltype"].astype(str).values
m_grp = adata_m.obs["Group"].astype(str).values
m_rep = adata_m.obs["Replicates"].astype(str).values
# Map technical replicates (1_1, 1_2 -> 1; 2_1, 2_2 -> 2; 3 -> 3) to biological animal ID
m_animal = np.array([r.split("_")[0] for r in m_rep], dtype=str)

print(f"  Mouse Replicates values (Day 2):  {sorted(set(m_rep[m_grp == '2days']))}")
print(f"  Mouse Animal IDs        (Day 2):  {sorted(set(m_animal[m_grp == '2days']))}")
print(f"  Mouse Replicates values (Day 14): {sorted(set(m_rep[m_grp == '14days']))}")
print(f"  Mouse Animal IDs        (Day 14): {sorted(set(m_animal[m_grp == '14days']))}")

m_train_h = np.isin(m_ct, ["PTS1", "PTS2", "PTS3"]) & (m_grp == "Control")
m_train_fr = (m_ct == "NewPT2")
m_train_mask = m_train_h | m_train_fr

clf_l2 = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED)
clf_l2.fit(Zm_l2[m_train_mask], m_train_fr[m_train_mask].astype(int))
w_l2, b_l2 = clf_l2.coef_[0], float(clf_l2.intercept_[0])

clf_z = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED)
clf_z.fit(Zm_z[m_train_mask], m_train_fr[m_train_mask].astype(int))
w_z, b_z = clf_z.coef_[0], float(clf_z.intercept_[0])

m_logits_l2 = Zm_l2 @ w_l2 + b_l2
h_logits_l2 = Zh_l2 @ w_l2 + b_l2
m_logits_z  = Zm_z @ w_z + b_z

# =============================================================================
# 2. STAGE 16: 79-DONOR INTEGRITY, BOOTSTRAP CIs, WITHIN-aPT & M1/M2/M3 MODELS
# =============================================================================
print("\n" + "=" * 76)
print("[2] Stage 16: Human KPMP Cell/Donor Audit, Bootstrap CIs & M1/M2/M3 Comparison...")
h_sub = adata_h.obs["subclass.l2"].astype(str).values
is_apt = (h_sub == "aPT")
is_diff_pt = np.isin(h_sub, ["PT-S1", "PT-S2", "PT-S3"])
diff_mask = is_apt | is_diff_pt

auc_apt_nonapt = float(roc_auc_score(is_apt.astype(int), h_logits_l2))
auc_apt_diffpt = float(roc_auc_score(is_apt[diff_mask].astype(int), h_logits_l2[diff_mask]))
print(f"  aPT ({is_apt.sum():,}) vs non-aPT ({(~is_apt).sum():,})          ROC-AUC = {auc_apt_nonapt:.4f}")
print(f"  aPT ({is_apt.sum():,}) vs differentiated PT ({is_diff_pt.sum():,}) ROC-AUC = {auc_apt_diffpt:.4f}")

obs_h = adata_h.obs.copy()
obs_h["fr_logit_l2"] = h_logits_l2
obs_h["is_apt"] = is_apt.astype(int)
obs_h["is_diff_pt"] = is_diff_pt.astype(int)

cohort_col = "clean_cohort" if "clean_cohort" in obs_h.columns else "disease_category"
donor_df = obs_h.groupby("donor_id", observed=True).agg(
    n_cells=("fr_logit_l2", "size"),
    n_apt=("is_apt", "sum"),
    n_diff_pt=("is_diff_pt", "sum"),
    mean_fr_logit=("fr_logit_l2", "mean"),
    median_fr_logit=("fr_logit_l2", "median"),
    p90_fr_logit=("fr_logit_l2", lambda s: float(np.percentile(s, 90))),
    frac_apt=("is_apt", "mean"),
    cohort=(cohort_col, "first"),
).reset_index()

# Within-aPT donor FR score (strictly inside each donor's aPT cells)
within_apt = (
    obs_h[obs_h["is_apt"] == 1]
    .groupby("donor_id", observed=True)["fr_logit_l2"]
    .agg(mean_fr_within_apt="mean", median_fr_within_apt="median")
    .reset_index()
)
donor_df = donor_df.merge(within_apt, on="donor_id", how="left")
donor_df.to_csv(os.path.join(OUT_DIR, "donor_level_results.csv"), index=False)

strict_hr = (donor_df["cohort"].astype(str) == "Healthy_Reference")
all_ref   = (~donor_df["cohort"].astype(str).isin(["AKI", "CKD"]))
aki_mask  = (donor_df["cohort"].astype(str) == "AKI")
ckd_mask  = (donor_df["cohort"].astype(str) == "CKD")
dis_mask  = aki_mask | ckd_mask

donor_audits = []
for ref_name, ref_m in [("StrictHealthy_n11", strict_hr), ("AllReference_n24", all_ref)]:
    for metric in ["mean_fr_logit", "median_fr_logit", "p90_fr_logit", "frac_apt", "mean_fr_within_apt"]:
        for grp_name, grp_m in [("AKI", aki_mask), ("CKD", ckd_mask), ("Diseased", dis_mask)]:
            rec = audit_donor_group(donor_df.loc[grp_m, metric], donor_df.loc[ref_m, metric], f"{grp_name}_vs_{ref_name}_{metric}")
            ci_lo, ci_hi = bootstrap_auc_ci(donor_df.loc[grp_m, metric], donor_df.loc[ref_m, metric], n_boot=N_BOOT_DONOR, seed=SEED)
            rec["boot_ci_low_95"] = ci_lo
            rec["boot_ci_high_95"] = ci_hi
            donor_audits.append(rec)

donor_audit_df = pd.DataFrame(donor_audits)
donor_audit_df.to_csv(os.path.join(OUT_DIR, "donor_stats_verified.csv"), index=False)

# Paired bootstrap difference AUC(frac_apt) - AUC(p90_fr_logit) + Nested CV M1/M2/M3
comp_rows = []
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=SEED)
for ref_name, ref_m in [("StrictHealthy_n11", strict_hr), ("AllReference_n24", all_ref)]:
    for grp_name, grp_m in [("AKI", aki_mask), ("CKD", ckd_mask), ("Diseased", dis_mask)]:
        sub = donor_df[grp_m | ref_m].copy()
        y_bin = grp_m[grp_m | ref_m].astype(int).values
        f_apt = sub["frac_apt"].values
        s_p90 = sub["p90_fr_logit"].values
        s_mean = sub["mean_fr_logit"].values

        d_mu, d_lo, d_hi = bootstrap_paired_auc_diff_ci(
            f_apt[y_bin == 1], f_apt[y_bin == 0],
            s_p90[y_bin == 1], s_p90[y_bin == 0],
            n_boot=N_BOOT_DONOR, seed=SEED
        )

        # Nested CV models M1 (f_aPT), M2 (S_FR P90), M3 (f_aPT + S_FR P90)
        cv_aucs = {"M1_f_aPT": [], "M2_S_FR_P90": [], "M3_f_aPT_plus_S_FR_P90": [], "M2_S_FR_Mean": [], "M3_f_aPT_plus_S_FR_Mean": []}
        X_dict = {
            "M1_f_aPT": f_apt[:, None],
            "M2_S_FR_P90": s_p90[:, None],
            "M3_f_aPT_plus_S_FR_P90": np.c_[f_apt, s_p90],
            "M2_S_FR_Mean": s_mean[:, None],
            "M3_f_aPT_plus_S_FR_Mean": np.c_[f_apt, s_mean],
        }
        for tr, te in rskf.split(f_apt[:, None], y_bin):
            for mname, Xm_mod in X_dict.items():
                sc_m = StandardScaler()
                Xtr = sc_m.fit_transform(Xm_mod[tr])
                Xte = sc_m.transform(Xm_mod[te])
                lr = LogisticRegression(C=1.0, random_state=SEED)
                lr.fit(Xtr, y_bin[tr])
                probs = lr.predict_proba(Xte)[:, 1]
                cv_aucs[mname].append(roc_auc_score(y_bin[te], probs))

        row = {
            "comparison": f"{grp_name}_vs_{ref_name}",
            "n_case": int(y_bin.sum()), "n_control": int((1 - y_bin).sum()),
            "auc_diff_f_aPT_minus_P90_mean": d_mu,
            "auc_diff_ci_low": d_lo, "auc_diff_ci_high": d_hi,
        }
        for mname, vals in cv_aucs.items():
            row[f"{mname}_cv_auc_mean"] = float(np.mean(vals))
            row[f"{mname}_cv_auc_sd"] = float(np.std(vals))
        comp_rows.append(row)

comp_models_df = pd.DataFrame(comp_rows)
comp_models_df.to_csv(os.path.join(OUT_DIR, "donor_composition_m1_m2_m3.csv"), index=False)
print("  Saved donor_level_results.csv, donor_stats_verified.csv, donor_composition_m1_m2_m3.csv")
print(comp_models_df[["comparison", "M1_f_aPT_cv_auc_mean", "M2_S_FR_P90_cv_auc_mean", "M3_f_aPT_plus_S_FR_P90_cv_auc_mean", "auc_diff_ci_low", "auc_diff_ci_high"]].to_string(index=False))

# =============================================================================
# 3. STAGE 14: ALL-5 HUMAN PERTURBATIONS + EXACT 1/120 & WITHIN-RPTEC 1/24
# =============================================================================
print("\n" + "=" * 76)
print("[3] Stage 14: All-5 Human Perturbations (Exact 1/120, Within-RPTEC 1/24, 1,000-MC)...")

def ensure_download(url, dest):
    if not os.path.exists(dest):
        urllib.request.urlretrieve(url, dest)
    return dest

hnf4_path = ensure_download(
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE226nnn/GSE226439/suppl/GSE226439_all.gene_counts.tsv.gz",
    os.path.join(WORK_ROOT, "GSE226439_all.gene_counts.tsv.gz")
)
ledru_path = ensure_download(
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE220nnn/GSE220222/suppl/GSE220222_all_rnaseq_gene_counts.tsv.gz",
    os.path.join(WORK_ROOT, "GSE220222_all_rnaseq_gene_counts.tsv.gz")
)

def to_log2_cpm_samples_only(df):
    gene_col = df.columns[0]
    for cand in ["gene_name", "symbol", "Symbol", "Gene", "external_gene_name"]:
        if cand in df.columns:
            gene_col = cand
            break
    sample_cols = [c for c in df.columns if c.startswith("sample.")]
    mat = df[sample_cols].copy()
    mat.index = df[gene_col].astype(str).str.upper()
    mat = mat.groupby(mat.index).sum()
    lib = mat.sum(axis=0).replace(0, np.nan)
    return np.log2(mat.div(lib, axis=1) * 1e6 + 1.0)

log_hnf4 = to_log2_cpm_samples_only(pd.read_csv(hnf4_path, sep="\t"))
log_ledru = to_log2_cpm_samples_only(pd.read_csv(ledru_path, sep="\t"))

pert_specs = [
    ("GSE226439_HNF4A_KO", log_hnf4,  [c for c in log_hnf4.columns if "an1" in c], [c for c in log_hnf4.columns if "2g4" in c], "HNF4A"),
    ("GSE220222_siNFAT5",  log_ledru, [c for c in log_ledru.columns if ".nt" in c], [c for c in log_ledru.columns if ".nf" in c], "NFAT5"),
    ("GSE220222_siPPARA",  log_ledru, [c for c in log_ledru.columns if ".nt" in c], [c for c in log_ledru.columns if ".pp" in c], "PPARA"),
    ("GSE220222_siHIVEP2", log_ledru, [c for c in log_ledru.columns if ".nt" in c], [c for c in log_ledru.columns if ".hiv" in c], "HIVEP2"),
    ("GSE220222_siCREB5",  log_ledru, [c for c in log_ledru.columns if ".nt" in c], [c for c in log_ledru.columns if ".cr" in c], "CREB5"),
]

Xm_tf_raw = Xm_raw[:, tf_idx_in_shared]
Xm_tf_std = (Xm_tf_raw - Xm_tf_raw.mean(axis=0)) / (Xm_tf_raw.std(axis=0) + 1e-8)
B_mouse_all, _ = fit_ridge_operator(Xm_tf_std, Zm_l2, alpha_ratio=0.05)

def project_bulk_vec(series_upper):
    vec = np.zeros(len(shared_upper), dtype=np.float64)
    for i, g in enumerate(shared_upper):
        if g in series_upper.index:
            vec[i] = float(series_upper.loc[g])
    v_l2 = vec / (np.linalg.norm(vec) + 1e-8)
    return pca_l2.transform((v_l2 - mu_m_l2.ravel())[None, :])[0]

emp_shifts, pred_shifts, pert_rows = {}, {}, []
for name, mat, c_cols, t_cols, tf in pert_specs:
    z_ctrl = project_bulk_vec(mat[c_cols].mean(axis=1))
    z_trt  = project_bulk_vec(mat[t_cols].mean(axis=1))
    dz_emp = z_trt - z_ctrl
    dz_pred = -2.0 * B_mouse_all[:, shared_tfs.index(tf)]
    emp_shifts[tf], pred_shifts[tf] = dz_emp, dz_pred

    cos_raw = float(np.dot(dz_emp, dz_pred) / (np.linalg.norm(dz_emp) * np.linalg.norm(dz_pred) + 1e-12))
    dl_emp, dl_pred = float(np.dot(w_l2, dz_emp)), float(np.dot(w_l2, dz_pred))
    pert_rows.append({
        "experiment": name, "TF": tf,
        "ctrl_cols": ",".join(sorted(c_cols)), "trt_cols": ",".join(sorted(t_cols)),
        "n_ctrl": len(c_cols), "n_trt": len(t_cols),
        "cos_raw_30D": cos_raw,
        "delta_fr_logit_emp": dl_emp, "delta_fr_logit_pred": dl_pred,
        "fr_direction_match": bool(np.sign(dl_emp) == np.sign(dl_pred)),
    })

pert_df = pd.DataFrame(pert_rows)
tfs_eval = list(pert_df["TF"].values)

mean_emp = np.mean([emp_shifts[tf] for tf in tfs_eval], axis=0)
mean_pred = np.mean([pred_shifts[tf] for tf in tfs_eval], axis=0)
cos_sys, cos_ms = [], []
for tf in tfs_eval:
    de_c, dp_c = emp_shifts[tf] - mean_emp, pred_shifts[tf] - mean_pred
    cos_sys.append(float(np.dot(de_c, dp_c) / (np.linalg.norm(de_c) * np.linalg.norm(dp_c) + 1e-12)))
    cos_ms.append(float(np.dot(emp_shifts[tf], mean_emp) / (np.linalg.norm(emp_shifts[tf]) * np.linalg.norm(mean_emp) + 1e-12)))
pert_df["cos_systema_centered"] = cos_sys
pert_df["cos_shared_meanshift_baseline"] = cos_ms
pert_df.to_csv(os.path.join(OUT_DIR, "perturbation_all_five.csv"), index=False)

# Leave-one-TF-out
loo_rows = []
for drop_tf in tfs_eval:
    sub = pert_df[pert_df["TF"] != drop_tf]
    loo_rows.append({
        "dropped_TF": drop_tf,
        "remaining_mean_cos_raw": float(sub["cos_raw_30D"].mean()),
        "remaining_mean_cos_systema": float(sub["cos_systema_centered"].mean()),
    })
pd.DataFrame(loo_rows).to_csv(os.path.join(OUT_DIR, "perturbation_leave_one_out.csv"), index=False)

# Exact 5!=120 permutation (CORRECTED: no +1 bias on exact enumeration!)
obs_mean_5 = float(pert_df["cos_raw_30D"].mean())
exact_perm_means = []
for perm in itertools.permutations(tfs_eval):
    vals = [
        float(np.dot(emp_shifts[tf_o], pred_shifts[tf_p]) /
              (np.linalg.norm(emp_shifts[tf_o]) * np.linalg.norm(pred_shifts[tf_p]) + 1e-12))
        for tf_o, tf_p in zip(tfs_eval, perm)
    ]
    exact_perm_means.append(np.mean(vals))
exact_perm_means = np.asarray(exact_perm_means)
p_exact_5 = float(np.mean(exact_perm_means >= obs_mean_5 - 1e-12))
np.save(os.path.join(OUT_DIR, "permutation_exact_5fact.npy"), exact_perm_means)

# Exploratory within-RPTEC 4!=24 sensitivity permutation (fixing HNF4A organoid)
rptec_tfs = ["NFAT5", "PPARA", "HIVEP2", "CREB5"]
obs_mean_4 = float(pert_df.loc[pert_df["TF"].isin(rptec_tfs), "cos_raw_30D"].mean())
exact_perm_4 = []
for perm in itertools.permutations(rptec_tfs):
    vals = [
        float(np.dot(emp_shifts[tf_o], pred_shifts[tf_p]) /
              (np.linalg.norm(emp_shifts[tf_o]) * np.linalg.norm(pred_shifts[tf_p]) + 1e-12))
        for tf_o, tf_p in zip(rptec_tfs, perm)
    ]
    exact_perm_4.append(np.mean(vals))
exact_perm_4 = np.asarray(exact_perm_4)
p_exact_4_rptec = float(np.mean(exact_perm_4 >= obs_mean_4 - 1e-12))
np.save(os.path.join(OUT_DIR, "permutation_exact_4fact_rptec.npy"), exact_perm_4)

# 1,000-iteration full-column Monte Carlo null (p = (b+1)/(N+1))
rng_mc = np.random.default_rng(SEED)
mc_null = np.empty(N_PERM_MC, dtype=float)
for it in range(N_PERM_MC):
    perm_cols = rng_mc.permutation(len(shared_tfs))
    vals = []
    for tf_o in tfs_eval:
        dz_p = -2.0 * B_mouse_all[:, perm_cols[shared_tfs.index(tf_o)]]
        vals.append(float(np.dot(emp_shifts[tf_o], dz_p) / (np.linalg.norm(emp_shifts[tf_o]) * np.linalg.norm(dz_p) + 1e-12)))
    mc_null[it] = np.mean(vals)
p_mc_1000 = float((np.sum(mc_null >= obs_mean_5 - 1e-12) + 1) / (N_PERM_MC + 1))
np.save(os.path.join(OUT_DIR, "permutation_null.npy"), mc_null)

perm_summary = pd.DataFrame([
    {"test": "Exact_5fact_all_5", "n_perms": len(exact_perm_means), "obs_mean_cos": obs_mean_5, "p_value": p_exact_5, "null_mean": float(exact_perm_means.mean()), "null_sd": float(exact_perm_means.std())},
    {"test": "Exact_4fact_within_RPTEC", "n_perms": len(exact_perm_4), "obs_mean_cos": obs_mean_4, "p_value": p_exact_4_rptec, "null_mean": float(exact_perm_4.mean()), "null_sd": float(exact_perm_4.std())},
    {"test": "MC_1000_full_18_cols", "n_perms": N_PERM_MC, "obs_mean_cos": obs_mean_5, "p_value": p_mc_1000, "null_mean": float(mc_null.mean()), "null_sd": float(mc_null.std())},
])
perm_summary.to_csv(os.path.join(OUT_DIR, "perturbation_permutation_summary.csv"), index=False)
print(perm_summary.to_string(index=False))

# Inverse-PCA 12 canonical markers under 3-TF control (NFAT5-, HNF4A+, RELB-)
idx_d14_fr = (m_ct == "NewPT2") & (m_grp == "14days")
B_d14_z_inv, _ = fit_ridge_operator(Xm_tf_std[idx_d14_fr], Zm_z[idx_d14_fr], alpha_ratio=0.05)
g_d14_z = B_d14_z_inv.T @ w_z
top3_idx = np.argsort(np.abs(g_d14_z))[::-1][:3]
u_3tf = np.zeros(len(shared_tfs))
for j in top3_idx:
    u_3tf[j] = -U_MAX * np.sign(g_d14_z[j])
dz_3tf_z = B_d14_z_inv @ u_3tf
dx_3tf_sd = pca_z.components_.T @ dz_3tf_z

marker_rows = []
for g_sym, role in CANONICAL_12_MARKERS:
    if g_sym in shared_upper:
        val = float(dx_3tf_sd[shared_upper.index(g_sym)])
        aligned = (val > 0) if role == "Healthy_PT" else (val < 0)
        marker_rows.append({"gene": g_sym, "role": role, "predicted_shift_SD": val, "direction_aligned": bool(aligned)})
    else:
        marker_rows.append({"gene": g_sym, "role": role, "predicted_shift_SD": np.nan, "direction_aligned": np.nan})
pd.DataFrame(marker_rows).to_csv(os.path.join(OUT_DIR, "inverse_pca_12markers.csv"), index=False)

# =============================================================================
# 4. STAGES 13, 17, 18: ANALYTICAL MIXTURE THEORY, OUT-OF-DONOR GENERALIZATION,
#    AND TARGET RANKING INSTABILITY (J(p) & SIGN FLIPS)
# =============================================================================
print("\n" + "=" * 76)
print("[4] Stages 13, 17, 18: Analytical Composition Law, Out-of-Donor CV & Target Instability...")

Xh_tf_raw = Xh_raw[:, tf_idx_in_shared]
Xh_tf_std = (Xh_tf_raw - Xh_tf_raw.mean(axis=0)) / (Xh_tf_raw.std(axis=0) + 1e-8)

def analytical_B_from_moments(mu_XH, S_XXH, S_ZXH, mu_XI, S_XXI, S_ZXI, mu_ZH, mu_ZI, p, alpha_ratio=0.05):
    dX = (mu_XI - mu_XH)[:, None]
    dZ = (mu_ZI - mu_ZH)[:, None]
    S_XX = (1 - p) * S_XXH + p * S_XXI + p * (1 - p) * (dX @ dX.T)
    S_ZX = (1 - p) * S_ZXH + p * S_ZXI + p * (1 - p) * (dZ @ dX.T)
    lam = alpha_ratio * np.mean(np.diag(S_XX))
    B_pred = np.linalg.solve(S_XX + lam * np.eye(S_XX.shape[0]), S_ZX.T).T
    return B_pred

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

def run_composition_and_instability(cohort_name, X_H, Z_H, X_I, Z_I, w_vec):
    mom = pure_moments(X_H, Z_H, X_I, Z_I)
    B_local_ana = analytical_B_from_moments(*mom, p=1.0)
    cmax_loc_ana = cmax_from_B(B_local_ana, w_vec, k=3)
    g_loc_ana = B_local_ana.T @ w_vec
    S3_loc_ana = topk_set(g_loc_ana, k=3)

    # Full-population local empirical reference
    B_loc_emp, _ = fit_ridge_operator(X_I, Z_I, alpha_ratio=0.05)
    cmax_loc_emp = cmax_from_B(B_loc_emp, w_vec, k=3)
    g_loc_emp = B_loc_emp.T @ w_vec
    S3_loc_emp = topk_set(g_loc_emp, k=3)

    comp_out, inst_out, flip_details = [], [], []
    for p in COMP_FRACS:
        B_ana = analytical_B_from_moments(*mom, p=p)
        ratio_ana = cmax_from_B(B_ana, w_vec, k=3) / cmax_loc_ana
        g_ana = B_ana.T @ w_vec
        j_ana = jaccard_sim(topk_set(g_ana, 3), S3_loc_ana)
        sp_ana = float(spearmanr(np.abs(g_ana), np.abs(g_loc_ana)).statistic)
        flips_ana = [shared_tfs[i] for i in range(len(shared_tfs)) if (g_ana[i] * g_loc_ana[i] < 0)]

        ratios_fix, ratios_wz = [], []
        j_emps, sp_emps, n_flips_emps = [], [], []
        flip_counts = {tf: 0 for tf in shared_tfs}
        n_I = max(1, int(round(COMP_N * p)))
        n_H = COMP_N - n_I

        for sd_i in COMP_SEEDS:
            rng = np.random.default_rng(1000 + sd_i)
            idx_i = rng.choice(len(X_I), size=n_I, replace=(n_I > len(X_I)))
            if n_H > 0:
                idx_h = rng.choice(len(X_H), size=n_H, replace=(n_H > len(X_H)))
                Xp = np.vstack([X_H[idx_h], X_I[idx_i]])
                Zp = np.vstack([Z_H[idx_h], Z_I[idx_i]])
            else:
                Xp, Zp = X_I[idx_i], Z_I[idx_i]

            # Fixed global SD + consistent within-pool centering
            Bp, _ = fit_ridge_operator(Xp, Zp, alpha_ratio=0.05)
            ratios_fix.append(cmax_from_B(Bp, w_vec, k=3) / cmax_loc_emp)

            gp = Bp.T @ w_vec
            j_emps.append(jaccard_sim(topk_set(gp, 3), S3_loc_emp))
            sp_emps.append(float(spearmanr(np.abs(gp), np.abs(g_loc_emp)).statistic))
            fl = [shared_tfs[i] for i in range(len(shared_tfs)) if (gp[i] * g_loc_emp[i] < 0)]
            n_flips_emps.append(len(fl))
            for tf in fl:
                flip_counts[tf] += 1

            # Within-pool TF z-standardization
            Xp_wz = (Xp - Xp.mean(axis=0)) / (Xp.std(axis=0) + 1e-8)
            Bp_wz, _ = fit_ridge_operator(Xp_wz, Zp, alpha_ratio=0.05)
            ratios_wz.append(cmax_from_B(Bp_wz, w_vec, k=3) / cmax_loc_emp)

        comp_out.append({
            "cohort": cohort_name, "injured_fraction_p": p,
            "analytical_ratio_fixed_SD": ratio_ana,
            "empirical_mean_fixed_SD": float(np.mean(ratios_fix)),
            "empirical_sd_fixed_SD": float(np.std(ratios_fix)),
            "empirical_mean_within_z": float(np.mean(ratios_wz)),
            "empirical_sd_within_z": float(np.std(ratios_wz)),
        })
        inst_out.append({
            "cohort": cohort_name, "injured_fraction_p": p,
            "jaccard_top3_analytical": j_ana,
            "jaccard_top3_empirical_mean": float(np.mean(j_emps)),
            "jaccard_top3_empirical_sd": float(np.std(j_emps)),
            "spearman_abs_g_analytical": sp_ana,
            "spearman_abs_g_empirical_mean": float(np.mean(sp_emps)),
            "n_sign_flips_analytical": len(flips_ana),
            "n_sign_flips_empirical_mean": float(np.mean(n_flips_emps)),
            "analytical_flipped_tfs": ",".join(flips_ana),
            "analytical_top3_tfs": ",".join([shared_tfs[i] for i in np.argsort(np.abs(g_ana))[::-1][:3]]),
        })
        for tf, cnt in flip_counts.items():
            if cnt > 0 or tf in flips_ana:
                flip_details.append({
                    "cohort": cohort_name, "injured_fraction_p": p, "TF": tf,
                    "empirical_flip_freq_10seeds": cnt / len(COMP_SEEDS),
                    "analytical_flipped": tf in flips_ana,
                    "g_local_ana": float(g_loc_ana[shared_tfs.index(tf)]),
                    "g_p_ana": float(g_ana[shared_tfs.index(tf)]),
                })
    return comp_out, inst_out, flip_details

all_comp, all_inst, all_flips = [], [], []
for cname, XH, ZH, XI, ZI in [
    ("Mouse_GSE139107_L2", Xm_tf_std[m_train_h], Zm_l2[m_train_h], Xm_tf_std[m_train_fr], Zm_l2[m_train_fr]),
    ("Human_KPMP_aPT_vs_non_aPT", Xh_tf_std[~is_apt], Zh_l2[~is_apt], Xh_tf_std[is_apt], Zh_l2[is_apt]),
    ("Human_KPMP_aPT_vs_diff_PT", Xh_tf_std[is_diff_pt], Zh_l2[is_diff_pt], Xh_tf_std[is_apt], Zh_l2[is_apt]),
]:
    c_o, i_o, f_o = run_composition_and_instability(cname, XH, ZH, XI, ZI, w_l2)
    all_comp.extend(c_o); all_inst.extend(i_o); all_flips.extend(f_o)

comp_df = pd.DataFrame(all_comp)
inst_df = pd.DataFrame(all_inst)
flips_df = pd.DataFrame(all_flips)
comp_df.to_csv(os.path.join(OUT_DIR, "composition_analytical_vs_empirical.csv"), index=False)
inst_df.to_csv(os.path.join(OUT_DIR, "target_ranking_instability.csv"), index=False)
flips_df.to_csv(os.path.join(OUT_DIR, "target_sign_flips_detail.csv"), index=False)

for cname in comp_df["cohort"].unique():
    sub = comp_df[comp_df["cohort"] == cname]
    r2_c = r2_score(sub["empirical_mean_fixed_SD"], sub["analytical_ratio_fixed_SD"])
    mae_c = np.mean(np.abs(sub["empirical_mean_fixed_SD"] - sub["analytical_ratio_fixed_SD"]))
    sub_i = inst_df[inst_df["cohort"] == cname]
    j_min = sub_i["jaccard_top3_empirical_mean"].min()
    max_fl = sub_i["n_sign_flips_analytical"].max()
    print(f"  {cname:28s}: In-sample R^2={r2_c:.4f}, MAE={mae_c:.4f} | Min Top-3 Jaccard={j_min:.3f} | Max Analytical Sign Flips={max_fl}")

# --- STAGE 17: OUT-OF-DONOR GENERALIZATION OF ANALYTICAL MIXTURE THEORY ---
print(f"\n  [Stage 17] Running {N_OOD_SPLITS}-split Out-of-Donor Analytical Generalization on KPMP (79 donors)...")
unique_donors = np.array(sorted(adata_h.obs["donor_id"].astype(str).unique()))
donor_ids_cell = adata_h.obs["donor_id"].astype(str).values
ood_rows = []
for stratum_name, h_mask_all in [("Human_KPMP_aPT_vs_non_aPT", ~is_apt), ("Human_KPMP_aPT_vs_diff_PT", is_diff_pt)]:
    for sp_idx in range(N_OOD_SPLITS):
        rng_sp = np.random.default_rng(5000 + sp_idx)
        perm_d = rng_sp.permutation(unique_donors)
        tr_donors = set(perm_d[:len(unique_donors) // 2])
        te_donors = set(perm_d[len(unique_donors) // 2:])
        tr_cells = np.isin(donor_ids_cell, list(tr_donors))
        te_cells = np.isin(donor_ids_cell, list(te_donors))

        # Train-only TF standardization (zero leakage from test donors!)
        mu_tr = Xh_tf_raw[tr_cells].mean(axis=0)
        sd_tr = Xh_tf_raw[tr_cells].std(axis=0) + 1e-8
        X_tr_std = (Xh_tf_raw - mu_tr) / sd_tr

        # Pure moments STRICTLY from Train donors
        mom_tr = pure_moments(
            X_tr_std[tr_cells & h_mask_all], Zh_l2[tr_cells & h_mask_all],
            X_tr_std[tr_cells & is_apt],     Zh_l2[tr_cells & is_apt]
        )
        B_loc_tr = analytical_B_from_moments(*mom_tr, p=1.0)
        cmax_loc_tr = cmax_from_B(B_loc_tr, w_l2, k=3)
        g_loc_tr = B_loc_tr.T @ w_l2
        S3_loc_tr = topk_set(g_loc_tr, 3)

        # Held-out Test donors empirical mixtures
        XH_te, ZH_te = X_tr_std[te_cells & h_mask_all], Zh_l2[te_cells & h_mask_all]
        XI_te, ZI_te = X_tr_std[te_cells & is_apt],     Zh_l2[te_cells & is_apt]
        B_loc_te, _ = fit_ridge_operator(XI_te, ZI_te, alpha_ratio=0.05)
        cmax_loc_te = cmax_from_B(B_loc_te, w_l2, k=3)

        ana_curve, emp_curve, j_pred_vs_te = [], [], []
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

        r2_ood = float(r2_score(emp_curve, ana_curve))
        mae_ood = float(np.mean(np.abs(np.array(emp_curve) - np.array(ana_curve))))
        corr_ood = float(np.corrcoef(emp_curve, ana_curve)[0, 1])
        ood_rows.append({
            "stratum": stratum_name, "split_id": sp_idx,
            "n_train_donors": len(tr_donors), "n_test_donors": len(te_donors),
            "ood_R2": r2_ood, "ood_MAE": mae_ood, "ood_Pearson_r": corr_ood,
        })

ood_df = pd.DataFrame(ood_rows)
ood_df.to_csv(os.path.join(OUT_DIR, "out_of_donor_analytical_generalization.csv"), index=False)
for st in ood_df["stratum"].unique():
    sub = ood_df[ood_df["stratum"] == st]
    print(f"    OOD {st:28s} (30 splits): R^2 = {sub['ood_R2'].mean():.4f} ± {sub['ood_R2'].std():.4f} | MAE = {sub['ood_MAE'].mean():.4f} ± {sub['ood_MAE'].std():.4f} | r = {sub['ood_Pearson_r'].mean():.4f}")

# =============================================================================
# 5. STAGE 14: CONTROLLED 2x2 DYNAMIC OT AUDIT, GRAMIAN & MAHALANOBIS D_H
# =============================================================================
print("\n" + "=" * 76)
print("[5] Stage 14: Controlled 2x2 Dynamic OT Audit, Exact Gramian & Mahalanobis D_H...")

idx_d2_all  = (m_grp == "2days")
idx_d14_all = (m_grp == "14days")
idx_d2_inj  = (m_grp == "2days") & (~np.isin(m_ct, ["PTS1", "PTS2", "PTS3"]))

rng_ot = np.random.default_rng(SEED)
sub_d2_all  = rng_ot.choice(np.where(idx_d2_all)[0],  size=min(600, idx_d2_all.sum()),  replace=False)
sub_d14_all = rng_ot.choice(np.where(idx_d14_all)[0], size=min(600, idx_d14_all.sum()), replace=False)
sub_d2_inj  = rng_ot.choice(np.where(idx_d2_inj)[0],  size=min(600, idx_d2_inj.sum()),  replace=False)
sub_d14_fr  = rng_ot.choice(np.where(idx_d14_fr)[0],  size=min(600, idx_d14_fr.sum()),  replace=False)

ot_rows = []
for pop_name, s2, s14 in [("WholeTissue_D2_to_D14", sub_d2_all, sub_d14_all), ("InjuredOnly_D2_to_D14", sub_d2_inj, sub_d14_fr)]:
    for rep_name, Zmat, w_v, b_v in [("z_PCA_799", Zm_z, w_z, b_z), ("L2_PCA_799", Zm_l2, w_l2, b_l2)]:
        Z2_s, Z14_s = Zmat[s2], Zmat[s14]
        Z14_bary, _ = sinkhorn_barycenter(Z2_s, Z14_s)

        reg_A = Ridge(alpha=10.0)
        reg_A.fit(Z2_s, Z14_bary)
        A2 = reg_A.coef_
        b2_vec = reg_A.intercept_

        rho_A = float(np.max(np.abs(np.linalg.eigvals(A2))))
        sig_max = float(np.linalg.svd(A2, compute_uv=False)[0])

        B_d2, _  = fit_ridge_operator(Xm_tf_std[s2],  Z2_s,  alpha_ratio=0.05)
        B_d14, _ = fit_ridge_operator(Xm_tf_std[s14], Z14_s, alpha_ratio=0.05)

        g_early = B_d2.T @ (A2.T @ w_v)
        g_d2_raw = B_d2.T @ w_v
        g_late  = B_d14.T @ w_v
        dir_amp = float(np.linalg.norm(g_early) / (np.linalg.norm(g_d2_raw) + 1e-12))

        Wc = (A2 @ B_d2) @ (A2 @ B_d2).T + B_d14 @ B_d14.T
        eigs_wc = np.sort(np.real(np.linalg.eigvalsh(Wc)))[::-1]
        eff_r = shannon_eff_rank(eigs_wc)

        cmax_e6 = float(U_MAX * np.sum(np.sort(np.abs(g_early))[::-1][:6]))
        cmax_l6 = float(U_MAX * np.sum(np.sort(np.abs(g_late))[::-1][:6]))

        pred_d14_logits = (Z2_s @ A2.T + b2_vec) @ w_v + b_v
        obs_d2_logits   = Z2_s @ w_v + b_v
        obs_d14_logits  = Z14_s @ w_v + b_v
        w1_cal = float(wasserstein_distance(pred_d14_logits, obs_d14_logits))

        pct_e6 = float(np.mean((pred_d14_logits - cmax_e6) <= 0.0) * 100.0)
        pct_l6 = float(np.mean((pred_d14_logits - cmax_l6) <= 0.0) * 100.0)

        ot_rows.append({
            "ot_population": pop_name, "representation": rep_name,
            "rho_A": rho_A, "sigma_max_A": sig_max, "dir_amp_ratio": dir_amp,
            "eff_rank_Wc": eff_r, "C_max_early6": cmax_e6, "C_max_late6": cmax_l6,
            "pct_early6": pct_e6, "pct_late6": pct_l6,
            "obs_D2_mean": float(obs_d2_logits.mean()), "obs_D2_sd": float(obs_d2_logits.std()),
            "pred_D14_mean": float(pred_d14_logits.mean()), "pred_D14_sd": float(pred_d14_logits.std()),
            "obs_D14_mean": float(obs_d14_logits.mean()), "obs_D14_sd": float(obs_d14_logits.std()),
            "W1_pred_vs_obs_D14": w1_cal,
        })

        if pop_name == "WholeTissue_D2_to_D14" and rep_name == "z_PCA_799":
            np.save(os.path.join(OUT_DIR, "gramian_eigenvalues_wholetissue_z.npy"), eigs_wc)
        if pop_name == "InjuredOnly_D2_to_D14" and rep_name == "z_PCA_799":
            np.save(os.path.join(OUT_DIR, "gramian_eigenvalues_injured_z.npy"), eigs_wc)
            pd.DataFrame({"rank": np.arange(1, N_PCS + 1), "eigenvalue": eigs_wc}).to_csv(
                os.path.join(OUT_DIR, "gramian_eigenvalues_injured_z.csv"), index=False
            )
            pd.DataFrame({
                "obs_D2_logit": obs_d2_logits,
                "ot_pred_D14_logit": pred_d14_logits,
                "obs_D14_logit": obs_d14_logits,
            }).to_csv(os.path.join(OUT_DIR, "dynamic_distributions.csv"), index=False)

            # Budget split grid (from SAME run, guaranteed identical C_max!)
            creb_i = shared_tfs.index("CREB5")
            grid_rows = []
            for tf_set_name, mask_tf in [("All_Shared_TFs", np.ones(len(shared_tfs), dtype=bool)),
                                         ("Excluding_CREB5", np.arange(len(shared_tfs)) != creb_i)]:
                ge_m = np.sort(np.abs(g_early[mask_tf]))[::-1]
                gl_m = np.sort(np.abs(g_late[mask_tf]))[::-1]
                for k2 in range(6, -1, -1):
                    k14 = 6 - k2
                    ctot = float(U_MAX * (ge_m[:k2].sum() + gl_m[:k14].sum()))
                    pct_r = float(np.mean((pred_d14_logits - ctot) <= 0.0) * 100.0)
                    grid_rows.append({"TF_set": tf_set_name, "k_Day2": k2, "k_Day14": k14, "C_max_total": ctot, "pct_rescued_pred_D14": pct_r})
            pd.DataFrame(grid_rows).to_csv(os.path.join(OUT_DIR, "dynamic_budget_grid.csv"), index=False)

            # Regularized Mahalanobis distance D_H(z) + explicit boundary crossing audit
            ZH_ctrl = Zm_z[m_train_h]
            mu_H = ZH_ctrl.mean(axis=0)
            cov_H = np.cov(ZH_ctrl, rowvar=False) + 0.1 * np.eye(N_PCS)
            inv_cov_H = np.linalg.inv(cov_H)

            g_l = B_d14.T @ w_z
            t3 = np.argsort(np.abs(g_l))[::-1][:3]
            u3 = np.zeros(len(shared_tfs))
            for j in t3:
                u3[j] = -U_MAX * np.sign(g_l[j])
            dz3 = B_d14 @ u3
            Z14_after = Z14_s + dz3[None, :]

            dh_bef = np.sqrt(np.einsum("ij,jk,ik->i", Z14_s - mu_H, inv_cov_H, Z14_s - mu_H))
            dh_aft = np.sqrt(np.einsum("ij,jk,ik->i", Z14_after - mu_H, inv_cov_H, Z14_after - mu_H))
            l_bef  = Z14_s @ w_z + b_z
            l_aft  = Z14_after @ w_z + b_z

            mah_df = pd.DataFrame({
                "logit_before": l_bef, "logit_after_3TF": l_aft, "delta_logit": l_aft - l_bef,
                "mahalanobis_D_H_before": dh_bef, "mahalanobis_D_H_after_3TF": dh_aft, "delta_D_H": dh_aft - dh_bef,
            })
            mah_df.to_csv(os.path.join(OUT_DIR, "mahalanobis_healthy_distance.csv"), index=False)
            n_closer = int(np.sum(dh_aft < dh_bef))
            init_pos = (l_bef > 0)
            n_crossed = int(np.sum(init_pos & (l_aft <= 0)))
            print(f"  Mahalanobis D_H: {dh_bef.mean():.2f} -> {dh_aft.mean():.2f} ({n_closer}/{len(dh_bef)} = {100*n_closer/len(dh_bef):.2f}% closer)")
            print(f"  Classifier boundary crossing: {n_crossed}/{int(init_pos.sum())} ({100*n_crossed/int(init_pos.sum()):.2f}%) | Uniform delta_logit = {(l_aft - l_bef).mean():.4f}")

ot_df = pd.DataFrame(ot_rows)
ot_df.to_csv(os.path.join(OUT_DIR, "dynamic_2x2_controlled_audit.csv"), index=False)
print(ot_df[["ot_population", "representation", "rho_A", "sigma_max_A", "eff_rank_Wc", "C_max_early6", "C_max_late6", "pred_D14_mean", "pred_D14_sd", "obs_D14_mean", "obs_D14_sd"]].to_string(index=False))

# =============================================================================
# 6. STAGE 15: TRUE BIOLOGICAL-ANIMAL-LEVEL VALIDATION (LEAKAGE-FREE) &
#    OPERATOR B DEFENSE (R^2_FR-AXIS + INTER-ANIMAL g = B^T w STABILITY)
# =============================================================================
print("\n" + "=" * 76)
print("[6] Stage 15: True Biological-Animal-Level Validation (n=3 mice, Leakage-Free)...")

# 6A. Animal-level & replicate-level FR logits
an_rows = []
for g_lbl, mask_g in [("2days_Injured", idx_d2_inj), ("14days_NewPT2", idx_d14_fr)]:
    for rep_id in sorted(set(m_rep[mask_g])):
        mk = mask_g & (m_rep == rep_id)
        an_rows.append({
            "group": g_lbl, "replicate_id": rep_id, "animal_id": rep_id.split("_")[0],
            "n_cells": int(mk.sum()),
            "mean_logit_L2": float(m_logits_l2[mk].mean()),
            "mean_logit_z": float(m_logits_z[mk].mean()),
        })
pd.DataFrame(an_rows).to_csv(os.path.join(OUT_DIR, "animal_level_results.csv"), index=False)

# 6B. Strictly Nested Leakage-Free Leave-One-Animal-Out CV for OT Transitions (n=3 mice: 1, 2, 3)
animals_3 = sorted(set(m_animal[idx_d2_inj]) & set(m_animal[idx_d14_fr]))
print(f"  Shared biological animals across Day 2 & Day 14: {animals_3}")

loao_ot_rows = []
for held_out in animals_3:
    tr_d2_mask  = idx_d2_inj & (m_animal != held_out)
    tr_d14_mask = idx_d14_fr & (m_animal != held_out)
    te_d2_mask  = idx_d2_inj & (m_animal == held_out)
    te_d14_mask = idx_d14_fr & (m_animal == held_out)
    tr_all_mask = (m_animal != held_out)

    # Fit scaling, PCA, and FR classifier STRICTLY inside training fold!
    mu_f = Xm_raw[tr_all_mask].mean(axis=0, keepdims=True)
    sd_f = Xm_raw[tr_all_mask].std(axis=0, keepdims=True) + 1e-8
    X_tr_z = (Xm_raw - mu_f) / sd_f
    pca_f = PCA(n_components=N_PCS, random_state=SEED)
    pca_f.fit(X_tr_z[tr_all_mask])
    Z_f = pca_f.transform(X_tr_z)

    tr_clf_mask = tr_all_mask & m_train_mask
    clf_f = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED)
    clf_f.fit(Z_f[tr_clf_mask], m_train_fr[tr_clf_mask].astype(int))
    wf, bf = clf_f.coef_[0], float(clf_f.intercept_[0])

    # Subsample up to 400 cells per timepoint strictly from training animals for Sinkhorn OT
    rng_f = np.random.default_rng(SEED + int(held_out))
    tr_i2  = rng_f.choice(np.where(tr_d2_mask)[0],  size=min(400, tr_d2_mask.sum()),  replace=False)
    tr_i14 = rng_f.choice(np.where(tr_d14_mask)[0], size=min(400, tr_d14_mask.sum()), replace=False)
    Z2_tr, Z14_tr = Z_f[tr_i2], Z_f[tr_i14]
    Z14_bary_tr, _ = sinkhorn_barycenter(Z2_tr, Z14_tr)

    Z2_te, Z14_te = Z_f[te_d2_mask], Z_f[te_d14_mask]
    # True held-out Day 14 distribution logits (ZERO leakage!)
    l_te_d2  = Z2_te @ wf + bf
    l_te_d14 = Z14_te @ wf + bf
    # Baselines
    w1_identity = float(wasserstein_distance(l_te_d2, l_te_d14))
    mean_shift_tr = Z14_tr.mean(axis=0) - Z2_tr.mean(axis=0)
    l_pred_meanshift = (Z2_te + mean_shift_tr) @ wf + bf
    w1_meanshift = float(wasserstein_distance(l_pred_meanshift, l_te_d14))

    models = {
        "Linear_Ridge": Ridge(alpha=10.0),
        "MLP_2Layer_EarlyStop": MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=SEED),
        "RBF_KernelRidge": KernelRidge(alpha=10.0, kernel="rbf"),
    }
    # Held-out barycenter only for R^2 diagnostic; primary metric is W1 against observed held-out D14!
    Z14_bary_te, _ = sinkhorn_barycenter(Z2_te, Z14_te)

    for mname, mdl in models.items():
        mdl.fit(Z2_tr, Z14_bary_tr)
        Z14_hat = mdl.predict(Z2_te)
        l_hat = Z14_hat @ wf + bf
        w1_mdl = float(wasserstein_distance(l_hat, l_te_d14))
        r2_bary = float(r2_score(Z14_bary_te, Z14_hat))
        loao_ot_rows.append({
            "held_out_animal": held_out, "model": mname,
            "n_test_d2": len(Z2_te), "n_test_d14": len(Z14_te),
            "W1_model_vs_obs_D14": w1_mdl,
            "W1_identity_baseline": w1_identity,
            "W1_meanshift_baseline": w1_meanshift,
            "pred_D14_mean": float(l_hat.mean()), "pred_D14_sd": float(l_hat.std()),
            "obs_D14_mean": float(l_te_d14.mean()), "obs_D14_sd": float(l_te_d14.std()),
            "R2_vs_heldout_barycenter": r2_bary,
        })

loao_ot_df = pd.DataFrame(loao_ot_rows)
loao_ot_df.to_csv(os.path.join(OUT_DIR, "loao_leakage_free_ot_cv.csv"), index=False)
print("  [Leakage-Free Leave-One-Animal-Out OT Summary (n=3 biological mice)]:")
print(loao_ot_df.groupby("model")[["W1_model_vs_obs_D14", "W1_identity_baseline", "W1_meanshift_baseline", "R2_vs_heldout_barycenter"]].mean().to_string())

# 6C. Critical Defense of Operator B: R^2_FR-axis vs 30D R^2 + Inter-Animal Stability of g = B^T w
tf_fr_rows = []
for stage_lbl, mask_st in [("Day14_NewPT2", idx_d14_fr), ("Day2_Injured", idx_d2_inj), ("All_Mouse_PT", np.ones(len(m_ct), dtype=bool))]:
    st_animals = sorted(set(m_animal[mask_st]))
    for held_out in st_animals:
        tr_m = mask_st & (m_animal != held_out)
        te_m = mask_st & (m_animal == held_out)
        if te_m.sum() < 20 or tr_m.sum() < 50:
            continue
        mu_tf = Xm_tf_raw[tr_m].mean(axis=0)
        sd_tf = Xm_tf_raw[tr_m].std(axis=0) + 1e-8
        Xtr = (Xm_tf_raw[tr_m] - mu_tf) / sd_tf
        Xte = (Xm_tf_raw[te_m] - mu_tf) / sd_tf
        Ztr, Zte = Zm_l2[tr_m], Zm_l2[te_m]
        ltr, lte = m_logits_l2[tr_m], m_logits_l2[te_m]

        B_tr, _ = fit_ridge_operator(Xtr, Ztr, alpha_ratio=0.05)
        Zhat = (Xte - Xtr.mean(axis=0)) @ B_tr.T + Ztr.mean(axis=0)
        lhat = Zhat @ w_l2 + b_l2
        r2_30d = float(r2_score(Zte, Zhat))
        r2_fr  = float(r2_score(lte, lhat))
        corr_fr = float(np.corrcoef(lte, lhat)[0, 1])

        # Also compare MLP (early_stopping=True) & RBF on FR axis
        mlp = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=SEED)
        mlp.fit(Xtr, Ztr)
        Zhat_mlp = mlp.predict(Xte)
        r2_30d_mlp = float(r2_score(Zte, Zhat_mlp))
        r2_fr_mlp  = float(r2_score(lte, Zhat_mlp @ w_l2 + b_l2))

        tf_fr_rows.append({
            "population": stage_lbl, "held_out_animal": held_out, "n_test": int(te_m.sum()),
            "Ridge_R2_30D": r2_30d, "Ridge_R2_FR_axis": r2_fr, "Ridge_r_FR_axis": corr_fr,
            "MLP_R2_30D": r2_30d_mlp, "MLP_R2_FR_axis": r2_fr_mlp,
        })

tf_fr_df = pd.DataFrame(tf_fr_rows)
tf_fr_df.to_csv(os.path.join(OUT_DIR, "loao_tf_to_fr_axis_cv.csv"), index=False)
print("\n  [Operator B Defense: Held-Out 30D R^2 vs FR-Axis R^2 & Pearson r]:")
print(tf_fr_df.groupby("population")[["Ridge_R2_30D", "Ridge_R2_FR_axis", "Ridge_r_FR_axis", "MLP_R2_FR_axis"]].mean().to_string())

# 6D. Inter-animal stability of g = B^T w across biological mice
stab_rows = []
for stage_lbl, mask_st in [("Day14_NewPT2", idx_d14_fr), ("Day2_Injured", idx_d2_inj), ("All_Mouse_PT", np.ones(len(m_ct), dtype=bool))]:
    st_animals = sorted(set(m_animal[mask_st]))
    g_by_an = {}
    for an in st_animals:
        mk = mask_st & (m_animal == an)
        if mk.sum() < 20:
            continue
        B_an, _ = fit_ridge_operator(Xm_tf_std[mk], Zm_l2[mk], alpha_ratio=0.05)
        g_by_an[an] = B_an.T @ w_l2
    an_keys = sorted(g_by_an.keys())
    cos_list, sp_list, jac_list, sign_agree = [], [], [], []
    for a1, a2 in itertools.combinations(an_keys, 2):
        g1, g2 = g_by_an[a1], g_by_an[a2]
        cos_list.append(float(np.dot(g1, g2) / (np.linalg.norm(g1) * np.linalg.norm(g2) + 1e-12)))
        sp_list.append(float(spearmanr(np.abs(g1), np.abs(g2)).statistic))
        jac_list.append(jaccard_sim(topk_set(g1, 3), topk_set(g2, 3)))
        sign_agree.append(float(np.mean(np.sign(g1) == np.sign(g2))))
    stab_rows.append({
        "population": stage_lbl, "n_animals": len(an_keys),
        "pairwise_cosine_g_mean": float(np.mean(cos_list)), "pairwise_cosine_g_sd": float(np.std(cos_list)),
        "pairwise_spearman_abs_g_mean": float(np.mean(sp_list)),
        "pairwise_top3_jaccard_mean": float(np.mean(jac_list)),
        "pairwise_sign_consistency_mean": float(np.mean(sign_agree)),
        "top3_per_animal": " | ".join([f"M{a}:{','.join([shared_tfs[i] for i in np.argsort(np.abs(g_by_an[a]))[::-1][:3]])}" for a in an_keys]),
    })

stab_df = pd.DataFrame(stab_rows)
stab_df.to_csv(os.path.join(OUT_DIR, "inter_animal_g_stability.csv"), index=False)
print("\n  [Inter-Animal Stability of Control Gradient g = B^T w]:")
print(stab_df[["population", "n_animals", "pairwise_cosine_g_mean", "pairwise_spearman_abs_g_mean", "pairwise_top3_jaccard_mean", "pairwise_sign_consistency_mean"]].to_string(index=False))

# =============================================================================
# 7. COMPLETE PROVENANCE JSON & SINGLE CLEAN ZIP ARCHIVE
# =============================================================================
config = {
    "pipeline_version": "Stage14_18_Unified_Clean_Reproducibility_Audit",
    "utc_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "isolated_output_dir": OUT_DIR,
    "software_versions": {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "anndata": ad.__version__,
    },
    "parameters": {
        "seed": SEED,
        "n_pcs": N_PCS,
        "u_max_sd": U_MAX,
        "sinkhorn_iterations": SINKHORN_ITER,
        "sinkhorn_eps_scale": SINKHORN_EPS_SCALE,
        "n_perm_mc": N_PERM_MC,
        "n_boot_donor": N_BOOT_DONOR,
        "n_ood_donor_splits": N_OOD_SPLITS,
        "mlp_early_stopping": True,
        "ridge_alpha_ratio_composition": 0.05,
        "ridge_alpha_ot": 10.0,
    },
    "datasets": {
        "n_human_pt": int(adata_h.n_obs),
        "n_human_apt": int(is_apt.sum()),
        "n_human_diff_pt": int(is_diff_pt.sum()),
        "n_human_donors": int(len(donor_df)),
        "n_mouse_pt": int(adata_m.n_obs),
        "n_shared_gene_symbols": int(len(shared_upper)),
        "shared_tfs": shared_tfs,
        "mouse_replicate_column": "Replicates",
        "mouse_biological_animal_mapping": "prefix before '_' (1_1,1_2->1; 2_1,2_2->2; 3->3)",
        "mouse_biological_animals_shared_D2_D14": animals_3,
    },
}
with open(os.path.join(OUT_DIR, "model_configuration.json"), "w") as f:
    json.dump(config, f, indent=2)

zip_base = os.path.join(WORK_ROOT, "stage14_18_unified_outputs")
zip_path = shutil.make_archive(zip_base, "zip", OUT_DIR)
print("\n" + "=" * 76)
print(f"[DONE] Single clean unified archive written: {zip_path}")
print(f"       Total files in clean run: {len(os.listdir(OUT_DIR))}")
for fn in sorted(os.listdir(OUT_DIR)):
    fp = os.path.join(OUT_DIR, fn)
    print(f"         - {fn:44s} ({os.path.getsize(fp):8,d} bytes)")