# =============================================================================
# Stage 21 — Human Lung (Natri 2024) Reviewer Ablations (Interface Revision)
#   1. [Lung Q1] Mechanism Decomposition across 30 held-out splits:
#        full_pooled_varying_lam vs. pooled_fixed_lam vs. state_centered_fixed_lam
#        for both KRT5-KRT17+ and Transitional AT2
#   2. [Lung Q2] Sample-Size-Matched Control (Pooled vs. Pure-nI, nI=25..1000)
#        for both KRT5-KRT17+ and Transitional AT2 (cell-weighted & equal-donor)
#   3. [Lung Q4] Separated Feature/State Restrictions (30 splits + 5-fold OOF):
#        (a) omit_tf_only (omit_tf=True, omit_trans=False)
#        (b) omit_trans_only (omit_tf=False, omit_trans=True)
#   4. [Lung Source-Blocked Refit] Full end-to-end refit (train-only HVGs,
#        L2-PCA, classifier, 30 splits, 5-fold OOF donor AUCs) strictly inside
#        Sample_Source == 'Vanderbilt' donors (eliminating cross-source leakage)
#
# Runs completely on Kaggle CPU (~2-3 min total) and exports ONE zip archive:
#   /kaggle/working/stage21_lung_reviewer_ablations.zip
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
from scipy.stats import mannwhitneyu, spearmanr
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
OUT_DIR = Path(tempfile.mkdtemp(prefix="stage21_lung_", dir=WORK_ROOT))
print(f"[INIT] Lung dataset: {LUNG_H5AD}")
print(f"[INIT] Output directory: {OUT_DIR}")


# =============================================================================
# Helper Functions (identical to Stage 20)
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


def gain(xx, zx, w, fixed_ridge=None):
    ridge = (0.05 * np.trace(xx) / len(xx)) if fixed_ridge is None else float(fixed_ridge)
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


def curve_variants(X, Z, h, i, w):
    """Returns dict of 3 gain curves (len(GRID) x d) for Q1 decomposition."""
    a, b, c, d = moments(X[h], Z[h])
    e, f, g, j = moments(X[i], Z[i])
    lam_ref = 0.05 * np.trace(g) / len(g)
    full_var, pooled_fix, centered_fix = [], [], []
    for p in GRID:
        xx_pool = (1.0 - p) * c + p * g + p * (1.0 - p) * np.outer(e - a, e - a)
        zx_pool = (1.0 - p) * d + p * j + p * (1.0 - p) * np.outer(f - b, e - a)
        xx_cent = (1.0 - p) * c + p * g
        zx_cent = (1.0 - p) * d + p * j
        full_var.append(gain(xx_pool, zx_pool, w, fixed_ridge=None))
        pooled_fix.append(gain(xx_pool, zx_pool, w, fixed_ridge=lam_ref))
        centered_fix.append(gain(xx_cent, zx_cent, w, fixed_ridge=lam_ref))
    return {
        "full_pooled_varying_lam": np.array(full_var),
        "pooled_fixed_lam": np.array(pooled_fix),
        "state_centered_fixed_lam": np.array(centered_fix),
    }


def norm_ratio(g_arr):
    den = cmax(g_arr[-1])
    if den <= 1e-12:
        raise ValueError("Cannot normalize by zero local capacity")
    return np.array([cmax(v) / den for v in g_arr])


def jacc(x, y):
    a = set(np.argsort(np.abs(x))[-3:])
    b = set(np.argsort(np.abs(y))[-3:])
    return len(a & b) / len(a | b)


def spearman_abs(x, y):
    r, _ = spearmanr(np.abs(x), np.abs(y))
    return float(r) if np.isfinite(r) else np.nan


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


def empirical_pooled_vs_pure(X, Z, D_arr, h, i, w, seed, equal_donors=False):
    """Returns pooled (n_H + n_I = 1000) and pure-nI (n_I injured cells only) gain arrays."""
    hs, ins = np.flatnonzero(h), np.flatnonzero(i)
    rng = np.random.default_rng(seed)
    out_pool, out_pure = [], []
    for p in GRID:
        vals_pool, vals_pure = [], []
        n_i = int(round(1000 * p))
        n_h = 1000 - n_i
        for _ in range(10):
            ix_i = sample_cells(ins, D_arr, n_i, rng, equal_donors)
            ix_h = sample_cells(hs, D_arr, n_h, rng, equal_donors)
            ix_p = np.r_[ix_h, ix_i]
            _, _, xx_p, zx_p = moments(X[ix_p], Z[ix_p])
            vals_pool.append(gain(xx_p, zx_p, w))
            _, _, xx_i, zx_i = moments(X[ix_i], Z[ix_i])
            vals_pure.append(gain(xx_i, zx_i, w))
        out_pool.append(vals_pool)
        out_pure.append(vals_pure)
    return np.array(out_pool), np.array(out_pure)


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
keep_idx = np.where(mask_at2 | mask_trans | mask_krt17)[0]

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
    X_epi = log1p_cp10k_sparse(X_epi_raw)
    norm_applied = "log1p_cp10k"
else:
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

print(f"  Alveolar cells loaded: {len(obs_epi):,} | Norm: {norm_applied}")
if "Sample_Source" in obs_epi.columns:
    donor_src = obs_epi[["donor_id", "Diagnosis", "Sample_Source"]].astype(str).drop_duplicates("donor_id")
    print("\n  [Sample_Source vs Diagnosis (donors)]")
    print(pd.crosstab(donor_src["Diagnosis"], donor_src["Sample_Source"]))


# =============================================================================
# 2. Core Runner Supporting Q1, Q2, Q4, and Source-Blocked Refit
# =============================================================================
def run_lung_experiment(
    run_name,
    row_mask=None,
    omit_tf_from_pca=False,
    omit_transitional_from_pca=False,
    run_q1_q2=False,
    n_splits=N_SPLITS,
):
    print("\n" + "=" * 76)
    print(f"[RUN: {run_name}] omit_tf={omit_tf_from_pca}, omit_trans={omit_transitional_from_pca}, q1_q2={run_q1_q2}")
    run_dir = OUT_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    if row_mask is None:
        keep_r = np.ones(len(obs_epi), dtype=bool)
    else:
        keep_r = np.asarray(row_mask, dtype=bool)

    X_sub = X_epi[keep_r]
    tf_sub = TF_epi[keep_r]
    D = obs_epi["donor_id"].astype(str).to_numpy()[keep_r]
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
    print(f"  Cells: {len(D):,} | Donors: {len(u_donors)} (Ctrl={len(ctrl_d)}, IPF={len(ipf_d)}, OtherILD={len(other_d)})")

    metrics, score_rows, cell_aucs, q1_rows, q2_rows = [], [], [], [], []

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

        # Standard OOD mixture metrics (cells & equal-donor)
        for weighting in ["cells", "donors"]:
            sims = empirical_mixtures(X_tf, Z, D, c, d, w, base_seed, equal_donors=(weighting == "donors"))
            caps = np.array([[cmax(v) for v in mat] for mat in sims])
            den = cmax(test_g[-1]) if weighting == "cells" else caps[-1].mean()
            emp = caps.mean(1) / den
            metrics.append(dict(
                run=run_name, split=split_i, state=state_key, weighting=weighting,
                R2_train_to_test=float(r2_score(emp, pred, force_finite=False)),
                MAE_train_to_test=float(np.abs(pred - emp).mean()),
                r_train_to_test=float(np.corrcoef(emp, pred)[0, 1]),
                MAE_flat_one=float(np.abs(emp - 1.0).mean()),
                R2_same_test_moments=float(r2_score(emp, within, force_finite=False)) if weighting == "cells" else np.nan,
                R2_excluding_anchor=float(r2_score(emp[:-1], pred[:-1], force_finite=False)),
            ))

        if run_q1_q2:
            # Q1: Mechanism Decomposition on held-out test set
            variants = curve_variants(X_tf, Z, c, d, w)
            loc_ref = test_g[-1]
            den_ref = cmax(loc_ref)
            for vname, g_mat in variants.items():
                for k_idx, p in enumerate(GRID):
                    gv = g_mat[k_idx]
                    q1_rows.append(dict(
                        split=split_i, state=state_key, variant=vname, p=p,
                        ratio=float(cmax(gv) / den_ref),
                        jaccard=float(jacc(gv, loc_ref)),
                        rho=float(spearman_abs(gv, loc_ref)),
                        flips=int((gv * loc_ref < 0).sum()),
                    ))

            # Q2: Sample-Size-Matched Pooled vs Pure-nI Control
            for weighting in ["cells", "donors"]:
                s_pool, s_pure = empirical_pooled_vs_pure(
                    X_tf, Z, D, c, d, w, base_seed + 777, equal_donors=(weighting == "donors")
                )
                loc = test_g[-1] if weighting == "cells" else s_pool[-1].mean(0)
                for k_idx, p in enumerate(GRID):
                    n_i = int(round(1000 * p))
                    q2_rows.append(dict(
                        split=split_i, state=state_key, weighting=weighting, p=p, n_I=n_i,
                        pooled_J=float(np.mean([jacc(v, loc) for v in s_pool[k_idx]])),
                        pure_J=float(np.mean([jacc(v, loc) for v in s_pure[k_idx]])),
                        pooled_flips=float(np.mean([(v * loc < 0).sum() for v in s_pool[k_idx]])),
                        pure_flips=float(np.mean([(v * loc < 0).sum() for v in s_pure[k_idx]])),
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

        rng = np.random.default_rng(1041)
        fold_map = {d: j % 5 for grp in [ctrl_d, ipf_d, other_d] for j, d in enumerate(rng.permutation(grp))}
        for s in range(5):
            fit_fold({d for d in u_donors if fold_map[d] != s}, s, "oof")

    df_m = pd.DataFrame(metrics)
    df_d = pd.DataFrame(score_rows)
    df_a = pd.DataFrame(cell_aucs)
    df_m.to_csv(run_dir / "metrics.csv", index=False)
    df_d.to_csv(run_dir / "donors.csv", index=False)
    df_a.to_csv(run_dir / "cell_auc.csv", index=False)

    print(f"  Cell AUCs (30 splits): KRT17={df_a['KRT17'].mean():.4f} +/- {df_a['KRT17'].std():.4f} | "
          f"Transitional={df_a['transitional'].mean():.4f} +/- {df_a['transitional'].std():.4f}")
    print(f"  Mixture OOD Summary (mean across {n_splits} splits):")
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
        oof_stats.append(dict(metric=metric_col, ipf_auc=auc_ipf, ipf_p=p_ipf, all_ild_auc=auc_all, all_ild_p=p_all))
    df_oof = pd.DataFrame(oof_stats)
    df_oof.to_csv(run_dir / "oof_donor_auc_summary.csv", index=False)
    print(f"  5-Fold OOF Donor AUCs (n_epi>=20, n={len(don_oof)}):")
    print(df_oof.round(4).to_string(index=False))

    if run_q1_q2:
        df_q1 = pd.DataFrame(q1_rows)
        df_q2 = pd.DataFrame(q2_rows)
        df_q1.to_csv(run_dir / "lung_q1_decomposition.csv", index=False)
        df_q2.to_csv(run_dir / "lung_q2_sample_size_control.csv", index=False)

        print("\n  === [LUNG Q1] Mechanism Decomposition (Mean across 30 held-out splits) ===")
        q1_sum = df_q1.groupby(["state", "p", "variant"], as_index=False)[["ratio", "jaccard", "rho", "flips"]].mean()
        for sk in ["KRT17", "transitional"]:
            print(f"\n  State: {sk}")
            sub = q1_sum[(q1_sum.state == sk) & (q1_sum.p.isin([0.025, 0.10, 0.25, 0.50]))]
            for _, r in sub.iterrows():
                print(f"    p={r.p:.3f} | {r.variant:24s} | ratio={r.ratio:.3f} | J={r.jaccard:.3f} | rho={r.rho:.3f} | flips={r.flips:.2f}")

        print("\n  === [LUNG Q2] Sample-Size-Matched Control: Pooled vs Pure-nI (Mean across 30 splits) ===")
        q2_sum = df_q2.groupby(["state", "weighting", "p", "n_I"], as_index=False)[
            ["pooled_J", "pure_J", "pooled_flips", "pure_flips"]
        ].mean()
        for sk in ["KRT17", "transitional"]:
            for wt in ["cells", "donors"]:
                print(f"\n  State: {sk} | Weighting: {wt}")
                sub = q2_sum[(q2_sum.state == sk) & (q2_sum.weighting == wt)]
                for _, r in sub.iterrows():
                    print(f"    p={r.p:.3f} (nI={int(r.n_I):4d}) | J: Pooled={r.pooled_J:.3f} vs Pure={r.pure_J:.3f} | "
                          f"flips: Pooled={r.pooled_flips:.2f} vs Pure={r.pure_flips:.2f}")


# =============================================================================
# 3. Execute All 4 Lung Reviewer Ablations
# =============================================================================
# (1) Primary + Lung Q1 & Q2
run_lung_experiment("primary_q1_q2", row_mask=None, omit_tf_from_pca=False, omit_transitional_from_pca=False, run_q1_q2=True)

# (2) Lung Q4a: omit_tf_only
run_lung_experiment("q4_omit_tf_only", row_mask=None, omit_tf_from_pca=True, omit_transitional_from_pca=False, run_q1_q2=False)

# (3) Lung Q4b: omit_trans_only
run_lung_experiment("q4_omit_trans_only", row_mask=None, omit_tf_from_pca=False, omit_transitional_from_pca=True, run_q1_q2=False)

# (4) Lung Source-Blocked Full Refit (Sample_Source == Vanderbilt)
if "Sample_Source" in obs_epi.columns:
    vandy_mask = obs_epi["Sample_Source"].astype(str).str.contains("vanderbilt", case=False, na=False).to_numpy()
    print(f"\n[SOURCE-BLOCKED] Vanderbilt matched cells: {int(vandy_mask.sum()):,}")
    if vandy_mask.sum() > 500:
        run_lung_experiment(
            "source_blocked_vanderbilt_refit",
            row_mask=vandy_mask,
            omit_tf_from_pca=False,
            omit_transitional_from_pca=False,
            run_q1_q2=False,
        )
    else:
        print("  WARNING: Sample_Source did not match 'vanderbilt'; check unique values:", obs_epi["Sample_Source"].unique())

zip_target = os.path.join(WORK_ROOT, "stage21_lung_reviewer_ablations")
zip_file = shutil.make_archive(zip_target, "zip", str(OUT_DIR))
print("\n" + "=" * 76)
print(f"[DONE] Stage 21 Lung Reviewer Ablations archived to: {zip_file}")
print("=" * 76)
