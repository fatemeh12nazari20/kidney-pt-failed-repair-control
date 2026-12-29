# =============================================================================
# Stage 20 (V9 Complete Revision) — Strictly Leakage-Free Human Lung Donor Audit
#   1. Primary 30x 50/50 out-of-donor + 5-fold OOF (L2-PCA, train-only HVGs)
#      - Computes BOTH R2_train_to_test AND R2_same_test_moments,
#        R2_excluding_anchor, MAE_flat_one, MAE_absolute_capacity
#      - Computes BOTH cell-weighted AND equal-donor-weighted test mixtures
#      - Saves full TF gain magnitudes & cross-split sign stability
#   2. Strict Sensitivity Run: OMIT_TF_FROM_PCA=True & OMIT_TRANSITIONAL_FROM_PCA=True
#   3. Influential-Donor Sensitivity: drop VUHD117, drop VUILD108, drop both
#   4. Cohort Reconciliation & Confounder Audit (Processing_site, Sample_Source, etc.)
#
# Runs completely on Kaggle CPU (~2-4 min total) and exports ONE zip archive:
#   /kaggle/working/stage20_v9_lung_complete_audit.zip
# =============================================================================

import os
import glob
import json
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.stats import mannwhitneyu, chi2_contingency
import sklearn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.utils.sparsefuncs import mean_variance_axis
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore", category=FutureWarning)

# Install anndata if missing, pinning Kaggle's pre-installed numpy/scipy
try:
    import anndata as ad
except ImportError:
    np_ver, sp_ver = np.__version__, scipy.__version__
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "anndata", f"numpy=={np_ver}", f"scipy=={sp_ver}"])
    import anndata as ad

SEED = 42
np.random.seed(SEED)
N_SPLITS = 30
GRID = [0.025, 0.10, 0.25, 0.50, 0.75, 1.00]

LUNG_CANDIDATE_TFS = [
    # Homeostatic AT2 / alveolar identity
    "NKX2-1", "FOXA2", "CEBPA", "ETV5", "KLF5", "GATA6",
    # Aberrant basaloid (KRT5-/KRT17+), EMT, senescence & shared epithelial injury TFs
    "TP63", "SOX9", "SOX4", "KLF6", "HMGA2", "SMAD3",
    "NFKB1", "STAT3", "ATF3", "FOS", "JUN", "EGR1",
]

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
    assert len(lung_hits) == 1, f"Specify DEFAULT_PATH; multiple matches: {lung_hits}"
    LUNG_H5AD = lung_hits[0]

WORK_ROOT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
OUT_DIR = Path(tempfile.mkdtemp(prefix="stage20_v9_", dir=WORK_ROOT))
print(f"[INIT] Lung dataset: {LUNG_H5AD}")
print(f"[INIT] Isolated output directory: {OUT_DIR}")


# =============================================================================
# Helper Functions
# =============================================================================
def log1p_cp10k_sparse(X):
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


def safe_mannwhitney_auc(pos_vals, neg_vals):
    pos_vals = np.asarray(pos_vals, dtype=float)
    neg_vals = np.asarray(neg_vals, dtype=float)
    pos_vals = pos_vals[~np.isnan(pos_vals)]
    neg_vals = neg_vals[~np.isnan(neg_vals)]
    if len(pos_vals) < 2 or len(neg_vals) < 2:
        return np.nan, np.nan
    u_stat, p_val = mannwhitneyu(pos_vals, neg_vals, alternative="two-sided")
    return float(u_stat / (len(pos_vals) * len(neg_vals))), float(p_val)


def cmax(g):
    return 2.0 * float(np.sort(np.abs(g))[-3:].sum())


def moments(X, Y):
    mx, mz = X.mean(0), Y.mean(0)
    xc, yc = X - mx, Y - mz
    return mx, mz, (xc.T @ xc) / len(X), (yc.T @ xc) / len(X)


def gain(xx, zx, w):
    ridge = 0.05 * np.trace(xx) / len(xx)
    if ridge <= 0:
        raise ValueError("All predictors constant")
    return np.linalg.solve(xx + ridge * np.eye(len(xx)), zx.T @ w)


def curve(X, Z, h, i, w):
    a, b, c, d = moments(X[h], Z[h])
    e, f, g, j = moments(X[i], Z[i])
    return np.array([
        gain(
            (1.0 - p) * c + p * g + p * (1.0 - p) * np.outer(e - a, e - a),
            (1.0 - p) * d + p * j + p * (1.0 - p) * np.outer(f - b, e - a),
            w,
        )
        for p in GRID
    ])


def norm_ratio(g_arr):
    den = cmax(g_arr[-1])
    if den <= 1e-12:
        raise ValueError("Cannot normalize by zero local capacity")
    return np.array([cmax(v) / den for v in g_arr])


def jacc(x, y):
    a = set(np.argsort(np.abs(x))[-3:])
    b = set(np.argsort(np.abs(y))[-3:])
    return len(a & b) / len(a | b)


def top3_str(g, tf_names):
    return ",".join(tf_names[i] for i in np.argsort(-np.abs(g))[:3])


def sample_cells(ids, D_arr, n, rng, equal_donors):
    if n == 0:
        return np.empty(0, dtype=int)
    if not equal_donors:
        return rng.choice(ids, n, replace=len(ids) < n)
    _, inv, cnt = np.unique(D_arr[ids], return_inverse=True, return_counts=True)
    prob = 1.0 / cnt[inv]
    return rng.choice(ids, n, replace=True, p=prob / prob.sum())


def empirical_mixtures(X, Z, D_arr, h, i, w, seed, equal_donors=False):
    hs, ins = np.flatnonzero(h), np.flatnonzero(i)
    rng = np.random.default_rng(seed)
    out = []
    for p in GRID:
        vals = []
        for _ in range(10):
            n = int(round(1000 * p))
            ix = np.r_[
                sample_cells(hs, D_arr, 1000 - n, rng, equal_donors),
                sample_cells(ins, D_arr, n, rng, equal_donors),
            ]
            _, _, xx, zx = moments(X[ix], Z[ix])
            vals.append(gain(xx, zx, w))
        out.append(vals)
    return np.array(out)


# =============================================================================
# 1. Load Natri 2024 in backed='r' mode & slice alveolar epithelium
# =============================================================================
print("\n" + "=" * 76)
print("[1] Reading Natri 2024 in backed='r' mode & slicing alveolar epithelium...")
ad_backed = ad.read_h5ad(LUNG_H5AD, backed="r")
obs_full = ad_backed.obs.copy()
var_full = ad_backed.var.copy()

man_col = obs_full["manual_annotation_1"].astype(str)
lvl1_col = obs_full["annotation_level_1"].astype(str)

mask_at2 = (man_col == "AT2").to_numpy(dtype=bool)
mask_trans = (man_col == "Transitional AT2").to_numpy(dtype=bool)
mask_krt17 = (lvl1_col == "KRT5-KRT17+").to_numpy(dtype=bool)

mask_trans = mask_trans & (~mask_krt17)
mask_at2 = mask_at2 & (~mask_krt17) & (~mask_trans)
keep_mask = mask_at2 | mask_trans | mask_krt17
keep_idx = np.where(keep_mask)[0]

print(f"  Full atlas shape: {ad_backed.shape}")
print(f"  Selected alveolar epithelial cells: {len(keep_idx):,}")
print(f"    AT2              : {int(mask_at2.sum()):,}")
print(f"    Transitional AT2 : {int(mask_trans.sum()):,}")
print(f"    KRT5-KRT17+      : {int(mask_krt17.sum()):,}")

chunks = []
for start in range(0, len(keep_idx), 10000):
    sub_X = ad_backed.X[keep_idx[start:start + 10000], :]
    sub_X = sp.csr_matrix(sub_X) if not sp.issparse(sub_X) else sub_X.tocsr()
    chunks.append(sub_X.astype(np.float32))
X_epi_raw = sp.vstack(chunks, format="csr")
obs_epi = obs_full.iloc[keep_idx].copy().reset_index(drop=True)
ad_backed.file.close()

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

sample_data = X_epi_raw.data[:min(50000, len(X_epi_raw.data))]
x_max = float(X_epi_raw.data.max()) if len(X_epi_raw.data) > 0 else 0.0
x_is_int = bool(np.allclose(sample_data, np.round(sample_data), atol=1e-4))
if x_is_int and x_max > 50.0:
    print(f"  Detected raw UMI counts (max={x_max:.1f}) -> applying CP10K + log1p")
    X_epi = log1p_cp10k_sparse(X_epi_raw)
    norm_applied = "log1p_cp10k"
else:
    print(f"  Detected pre-normalized log expression (max={x_max:.3f}) -> using directly")
    X_epi = X_epi_raw
    norm_applied = "pre_normalized_X"
del X_epi_raw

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

tf_names = list(LUNG_CANDIDATE_TFS)
tf_cols = [gene_to_col[x] for x in tf_names]
TF_epi = X_epi[:, tf_cols].toarray().astype(np.float64)

# =============================================================================
# 2. Metadata Cohort Reconciliation & Confounder Audit
# =============================================================================
print("\n" + "=" * 76)
print("[2] Running Cohort Reconciliation & Metadata Confounder Audit...")
assert not obs_epi[["donor_id", "Diagnosis"]].isna().any().any()
assert obs_epi.groupby("donor_id", observed=True)["Diagnosis"].nunique().max() == 1

meta_cols = ["donor_id", "Diagnosis"] + [
    c for c in ["Processing_site", "Sample_Source", "Sample_Type", "Flowcell_ID", "sex", "Tobacco", "is_primary_data", "Status"]
    if c in obs_epi.columns
]
meta_df = obs_epi[meta_cols].astype(str).drop_duplicates("donor_id").reset_index(drop=True)
meta_df.to_csv(OUT_DIR / "metadata_donor_audit.csv", index=False)

# Donor cell counts per state
donor_counts = pd.crosstab(obs_epi["donor_id"].astype(str), obs_epi["epi_state"])
donor_counts["total_epi"] = donor_counts.sum(axis=1)
donor_counts = donor_counts.merge(meta_df, left_index=True, right_on="donor_id", how="left")
donor_counts.to_csv(OUT_DIR / "donor_state_cell_counts.csv", index=False)

# Atlas vs alveolar subset donor reconciliation
atlas_donors = set(obs_full["donor_id"].astype(str).unique())
subset_donors = set(obs_epi["donor_id"].astype(str).unique())
excluded_donors = sorted(atlas_donors - subset_donors)
print(f"  Full atlas unique donors: {len(atlas_donors)} | Alveolar subset: {len(subset_donors)} | Excluded (0 alveolar cells): {excluded_donors}")

confounder_summary = []
for col in ["Processing_site", "Sample_Source", "Sample_Type", "is_primary_data"]:
    if col in meta_df.columns:
        ct = pd.crosstab(meta_df["Diagnosis"], meta_df[col])
        ct.to_csv(OUT_DIR / f"crosstab_Diagnosis_vs_{col}.csv")
        chi2, p_chi, dof, _ = chi2_contingency(ct)
        # Also binary ILD/IPF vs Control
        bin_diag = np.where(meta_df["Diagnosis"] == "Control", "Control", "ILD_or_IPF")
        ct_bin = pd.crosstab(bin_diag, meta_df[col])
        chi2_b, p_chi_b, _, _ = chi2_contingency(ct_bin)
        confounder_summary.append(dict(
            variable=col,
            all_diag_chi2=float(chi2), all_diag_p=float(p_chi),
            ctrl_vs_disease_chi2=float(chi2_b), ctrl_vs_disease_p=float(p_chi_b),
        ))
        print(f"  Confounder check [{col}]: Ctrl vs Disease p={p_chi_b:.3e}")
        print(ct_bin)
pd.DataFrame(confounder_summary).to_csv(OUT_DIR / "confounder_tests.csv", index=False)


# =============================================================================
# 3. Core Audit Runner (Parameterized for Primary + Sensitivity Runs)
# =============================================================================
def run_experiment(
    run_name,
    exclude_donors=None,
    omit_tf_from_pca=False,
    omit_transitional_from_pca=False,
    n_splits=N_SPLITS,
):
    print("\n" + "=" * 76)
    print(f"[RUN: {run_name}] omit_tf={omit_tf_from_pca}, omit_trans={omit_transitional_from_pca}, exclude={exclude_donors}")
    run_dir = OUT_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    D_all = obs_epi["donor_id"].astype(str).to_numpy()
    if exclude_donors:
        keep_r = ~np.isin(D_all, list(exclude_donors))
    else:
        keep_r = np.ones(len(D_all), dtype=bool)

    X_sub = X_epi[keep_r]
    tf_sub = TF_epi[keep_r]
    D = D_all[keep_r]
    diag = obs_epi["Diagnosis"].astype(str).to_numpy()[keep_r]
    st = state_labels[keep_r]

    is_at2 = st == "AT2"
    is_trans = st == "Transitional_AT2"
    is_krt17 = st == "KRT5-KRT17+"
    H = (diag == "Control") & is_at2
    states_map = {"KRT17": is_krt17, "transitional": is_trans}

    u_donors = sorted(np.unique(D))
    d2diag = {d: str(diag[D == d][0]) for d in u_donors}
    ctrl_d = sorted([d for d, dg in d2diag.items() if dg == "Control"])
    ipf_d = sorted([d for d, dg in d2diag.items() if dg == "IPF"])
    other_d = sorted([d for d, dg in d2diag.items() if dg not in ("Control", "IPF")])

    rows, metrics, gains, feature_rows, score_rows, cell_aucs = [], [], [], [], [], []

    def audit_split(split_i, tr, te, state_key, Z, w):
        i_mask = states_map[state_key]
        a, b = tr & H, tr & i_mask
        c, d = te & H, te & i_mask
        if min(a.sum(), b.sum(), c.sum(), d.sum()) < 5:
            return
        sd = tf_sub[a | b].std(axis=0)
        X_tf = tf_sub / np.where(sd > 1e-8, sd, 1.0)
        train_g = curve(X_tf, Z, a, b, w)
        test_g = curve(X_tf, Z, c, d, w)
        pred = norm_ratio(train_g)
        within = norm_ratio(test_g)
        base_seed = 10000 + split_i * 113 + (1 if state_key == "KRT17" else 2)

        for weighting in ["cells", "donors"]:
            sims = empirical_mixtures(X_tf, Z, D, c, d, w, base_seed, equal_donors=(weighting == "donors"))
            caps = np.array([[cmax(v) for v in mat] for mat in sims])
            den = cmax(test_g[-1]) if weighting == "cells" else caps[-1].mean()
            emp = caps.mean(1) / den
            tag = dict(run=run_name, split=split_i, state=state_key, weighting=weighting)
            metrics.append(dict(
                **tag,
                n_test_state=int(d.sum()),
                n_test_state_donors=int(len(set(D[d]))),
                largest_test_share=float(pd.Series(D[d]).value_counts(normalize=True).max()),
                R2_train_to_test=float(r2_score(emp, pred, force_finite=False)),
                MAE_train_to_test=float(np.abs(pred - emp).mean()),
                r_train_to_test=float(np.corrcoef(emp, pred)[0, 1]),
                MAE_flat_one=float(np.abs(emp - 1.0).mean()),
                R2_same_test_moments=float(r2_score(emp, within, force_finite=False)) if weighting == "cells" else np.nan,
                MAE_same_test_moments=float(np.abs(within - emp).mean()) if weighting == "cells" else np.nan,
                R2_excluding_anchor=float(r2_score(emp[:-1], pred[:-1], force_finite=False)),
                MAE_absolute_capacity=float(np.abs(caps.mean(1) - np.array([cmax(x) for x in train_g])).mean()),
            ))
            for k_idx, p in enumerate(GRID):
                loc = test_g[-1] if weighting == "cells" else sims[-1].mean(0)
                rows.append(dict(
                    **tag,
                    p=p,
                    train_pred=float(pred[k_idx]),
                    test_emp=float(emp[k_idx]),
                    test_sd=float(caps[k_idx].std() / den),
                    test_moments=float(within[k_idx]) if weighting == "cells" else np.nan,
                    cross_rank_jaccard=float(np.mean([jacc(v, train_g[k_idx]) for v in sims[k_idx]])),
                    local_rank_jaccard=float(np.mean([jacc(v, loc) for v in sims[k_idx]])),
                    flips_mean=float(np.mean([(v * loc < 0).sum() for v in sims[k_idx]])),
                    top_train=top3_str(train_g[k_idx], tf_names),
                    top_test_emp=top3_str(sims[k_idx].mean(0), tf_names),
                ))
                if weighting == "cells":
                    for j_idx, tname in enumerate(tf_names):
                        gains.append(dict(
                            split=split_i, state=state_key, p=p, TF=tname,
                            train_g=float(train_g[k_idx, j_idx]),
                            test_g=float(test_g[k_idx, j_idx]),
                            test_local_g=float(loc[j_idx]),
                            test_sign_flip=int(test_g[k_idx, j_idx] * loc[j_idx] < 0),
                        ))

    def fit_fold(train_donors, split_i, mode):
        tr = np.isin(D, list(train_donors))
        te = ~tr
        assert set(D[tr]).isdisjoint(D[te])
        pool = tr & (~is_trans if omit_transitional_from_pca else True)
        var = mean_variance_axis(X_sub[pool], axis=0)[1]
        if omit_tf_from_pca:
            var[tf_cols] = -np.inf
        cols = np.argsort(var)[::-1][:1000]
        overlap_tfs = sorted(set(tf_names) & {gene_symbols[j] for j in cols})
        feature_rows.append(dict(mode=mode, split=split_i, n_tf_overlap=len(overlap_tfs), overlap=",".join(overlap_tfs)))

        x = l2_normalize_rows(X_sub[:, cols].toarray())
        pca = PCA(n_components=30, svd_solver="randomized", random_state=42 + split_i).fit(x[pool])
        Z = pca.transform(x).astype(float)
        fit_mask = tr & (H | is_krt17)
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42).fit(
            Z[fit_mask], is_krt17[fit_mask].astype(int)
        )
        logits = clf.decision_function(Z)
        if mode == "half":
            for sk in states_map:
                audit_split(split_i, tr, te, sk, Z, clf.coef_[0])
        for donor in sorted(set(D[te])):
            dm = D == donor
            a = dm & is_at2
            score_rows.append(dict(
                mode=mode, split=split_i, donor=donor, diagnosis=d2diag[donor],
                n_epi=int(dm.sum()), n_AT2=int(a.sum()),
                frac_krt17=float(is_krt17[dm].mean()),
                within_at2=float(logits[a].mean()) if a.any() else np.nan,
                p90=float(np.percentile(logits[dm], 90)),
            ))
        return {
            sk: float(roc_auc_score(mask[te & (H | mask)], logits[te & (H | mask)]))
            for sk, mask in states_map.items()
            if (te & mask).sum() > 0 and (te & H).sum() > 0
        }

    with threadpool_limits(limits=2):
        for s in range(n_splits):
            rng = np.random.default_rng(142 + s)
            tr_set = set()
            for grp in [ctrl_d, ipf_d, other_d]:
                if len(grp) >= 2:
                    tr_set.update(rng.choice(grp, len(grp) // 2, replace=False))
            res = fit_fold(tr_set, s, "half")
            cell_aucs.append(dict(split=s, **res))
            if s % 10 == 0 or s == n_splits - 1:
                print(f"  [{run_name}] split {s:02d}/{n_splits-1}: {res}")

        rng = np.random.default_rng(1041)
        fold_map = {d: j % 5 for grp in [ctrl_d, ipf_d, other_d] for j, d in enumerate(rng.permutation(grp))}
        for s in range(5):
            fit_fold({d for d in u_donors if fold_map[d] != s}, s, "oof")

    df_m = pd.DataFrame(metrics)
    df_c = pd.DataFrame(rows)
    df_g = pd.DataFrame(gains)
    df_f = pd.DataFrame(feature_rows)
    df_d = pd.DataFrame(score_rows)
    df_a = pd.DataFrame(cell_aucs)

    df_m.to_csv(run_dir / "metrics.csv", index=False)
    df_c.to_csv(run_dir / "curves.csv", index=False)
    df_f.to_csv(run_dir / "features.csv", index=False)
    df_d.to_csv(run_dir / "donors.csv", index=False)
    df_a.to_csv(run_dir / "cell_auc.csv", index=False)

    # Compact TF gain magnitude & sign-flip summary (keeps zip small & interpretable)
    if len(df_g) > 0:
        g_sum = df_g.groupby(["state", "p", "TF"], as_index=False).agg(
            mean_train_g=("train_g", "mean"),
            mean_test_g=("test_g", "mean"),
            sd_test_g=("test_g", "std"),
            mean_abs_test_g=("test_g", lambda s: float(np.mean(np.abs(s)))),
            mean_test_local_g=("test_local_g", "mean"),
            frac_sign_flip=("test_sign_flip", "mean"),
        )
        g_sum.to_csv(run_dir / "gains_summary.csv", index=False)
        if run_name == "primary":
            df_g.to_csv(run_dir / "gains_full.csv", index=False)

    # Print crisp summary
    print(f"\n  --- [{run_name}] Mixture Summary (Mean across {n_splits} splits) ---")
    print(df_m.groupby(["state", "weighting"])[
        ["R2_train_to_test", "MAE_train_to_test", "r_train_to_test", "MAE_flat_one", "R2_same_test_moments", "R2_excluding_anchor"]
    ].mean().round(4))

    don_oof = df_d.query("mode == 'oof' and n_epi >= 20")
    oof_stats = []
    for metric_col in ["p90", "frac_krt17", "within_at2"]:
        auc_ipf, p_ipf = safe_mannwhitney_auc(
            don_oof.loc[don_oof.diagnosis == "IPF", metric_col],
            don_oof.loc[don_oof.diagnosis == "Control", metric_col],
        )
        auc_all, p_all = safe_mannwhitney_auc(
            don_oof.loc[don_oof.diagnosis != "Control", metric_col],
            don_oof.loc[don_oof.diagnosis == "Control", metric_col],
        )
        oof_stats.append(dict(run=run_name, metric=metric_col, ipf_auc=auc_ipf, ipf_p=p_ipf, all_ild_auc=auc_all, all_ild_p=p_all))
    df_oof_stats = pd.DataFrame(oof_stats)
    df_oof_stats.to_csv(run_dir / "oof_donor_auc_summary.csv", index=False)
    print(f"  --- [{run_name}] 5-Fold OOF Donor AUCs (n_epi>=20, n={len(don_oof)}) ---")
    print(df_oof_stats[["metric", "ipf_auc", "ipf_p", "all_ild_auc"]].round(4).to_string(index=False))

    # Min-AT2 cutoff sensitivity
    for cutoff in [1, 20, 50]:
        sub = don_oof[don_oof.n_AT2 >= cutoff]
        a_cut, p_cut = safe_mannwhitney_auc(
            sub.loc[sub.diagnosis == "IPF", "within_at2"],
            sub.loc[sub.diagnosis == "Control", "within_at2"],
        )
        print(f"    Min AT2 >= {cutoff:2d}: n(IPF+Ctrl)={int(sub.diagnosis.isin(['IPF','Control']).sum()):2d}, within-AT2 AUC={a_cut:.4f} (p={p_cut:.2e})")

    return dict(
        run=run_name,
        n_cells=int(len(D)),
        n_donors=int(len(u_donors)),
        omit_tf=omit_tf_from_pca,
        omit_trans=omit_transitional_from_pca,
        excluded=list(exclude_donors) if exclude_donors else [],
        mean_krt17_auc=float(df_a["KRT17"].mean()),
        sd_krt17_auc=float(df_a["KRT17"].std()),
        mean_trans_auc=float(df_a["transitional"].mean()),
        sd_trans_auc=float(df_a["transitional"].std()),
    )


# =============================================================================
# 4. Execute All Required V9 Runs in One Shot
# =============================================================================
run_summaries = []
run_summaries.append(run_experiment("primary", exclude_donors=None, omit_tf_from_pca=False, omit_transitional_from_pca=False, n_splits=30))
run_summaries.append(run_experiment("strict_no_tf_no_trans", exclude_donors=None, omit_tf_from_pca=True, omit_transitional_from_pca=True, n_splits=30))
run_summaries.append(run_experiment("drop_VUHD117", exclude_donors=["VUHD117"], omit_tf_from_pca=False, omit_transitional_from_pca=False, n_splits=30))
run_summaries.append(run_experiment("drop_VUILD108", exclude_donors=["VUILD108"], omit_tf_from_pca=False, omit_transitional_from_pca=False, n_splits=30))
run_summaries.append(run_experiment("drop_VUHD117_and_VUILD108", exclude_donors=["VUHD117", "VUILD108"], omit_tf_from_pca=False, omit_transitional_from_pca=False, n_splits=30))

pd.DataFrame(run_summaries).to_csv(OUT_DIR / "all_runs_overview.csv", index=False)

manifest = dict(
    seed=SEED,
    n_splits=N_SPLITS,
    normalization=norm_applied,
    source=os.path.basename(LUNG_H5AD),
    n_atlas_donors=len(atlas_donors),
    n_alveolar_donors=len(subset_donors),
    excluded_zero_alveolar_donors=excluded_donors,
    versions=dict(
        numpy=np.__version__,
        pandas=pd.__version__,
        sklearn=sklearn.__version__,
        scipy=scipy.__version__,
        anndata=ad.__version__,
    ),
    runs=run_summaries,
)
(OUT_DIR / "manifest_v9.json").write_text(json.dumps(manifest, indent=2))

zip_target = os.path.join(WORK_ROOT, "stage20_v9_lung_complete_audit")
zip_file = shutil.make_archive(zip_target, "zip", str(OUT_DIR))
print("\n" + "=" * 76)
print(f"[DONE] Complete V9 Lung Audit archived to: {zip_file}")
print("=" * 76)
