"""
Stage 25: v18 Provenance & Reproducibility Audit Script (Turnkey Kaggle CPU, ~30s)

Exports the four raw-H5AD-dependent provenance tables requested during peer review:
  1. stage22_mouse_loao_per_animal.csv     - Per-animal x cell-state OOF mean logits & cell counts
  2. stage22_mouse_animal_inventory.csv    - Unique animal counts per state & overlap count (sham Control mice)
  3. q5_loo_systema.csv                    - Strict leave-one-perturbation-out (LOO) shared mean-shift baseline
                                             computed directly from verified `sample.*` columns with replicate assertions
  4. q5_perturbation_30d_vectors.csv       - Raw empirical & model-predicted 30D perturbation vectors for all 5 TFs

Matches stage14_18_unified_audit.py and stage22_mouse_loao_classifier_cv.py verbatim:
  - 799 uppercased shared gene symbols (Mouse GSE139107 <-> Human KPMP)
  - 18 conserved TFs, row-wise L2 normalization, 30D PCA, balanced L2 logistic regression (C=1.0, seed=42)
  - Exact verified `sample.*` column selectors for GSE226439 (HNF4A-KO, 6 vs 6) and GSE220222 (4 RPTEC siRNAs, 3 vs 3)
"""

import glob
import os
import tempfile
import urllib.request
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SEED = 42
N_PCS = 30
WORK_ROOT = "/kaggle/working" if os.path.exists("/kaggle/working") else "."
OUT_DIR = Path(tempfile.mkdtemp(prefix="stage25_v18_provenance_", dir=WORK_ROOT))
print(f"[INIT] Output directory: {OUT_DIR}")

CANDIDATE_TFS = [
    "HNF4A", "HNF4G", "PPARA", "ESRRG", "ESRRA", "PPARGC1A", "NR1H4", "MAF",
    "GATA3", "KLF15", "NFAT5", "CREB5", "NFKB1", "NFKB2", "RELB", "RELA",
    "KLF6", "GLIS3", "HIVEP2", "RREB1", "SOX9", "SOX4", "JUN", "JUNB",
    "FOS", "FOSL1", "FOSL2", "ATF3", "STAT3", "BACH1", "TEAD1", "WWTR1",
    "SMAD3", "EGR1",
]


def find_input_file(pattern: str) -> str:
    for root in ["/kaggle/input", "/kaggle/working", "."]:
        if os.path.exists(root):
            hits = glob.glob(os.path.join(root, "**", pattern), recursive=True)
            if hits:
                return sorted(hits)[0]
    raise FileNotFoundError(f"Could not locate {pattern}")


def ensure_download(url: str, dest: str) -> str:
    if not os.path.exists(dest):
        print(f"[DL] Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
    return dest


def to_dense_float(X) -> np.ndarray:
    return X.toarray().astype(np.float64) if issparse(X) else np.asarray(X, dtype=np.float64)


def l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def fit_ridge_operator(X_tf: np.ndarray, Z_state: np.ndarray, alpha_ratio: float = 0.05) -> np.ndarray:
    Xc = X_tf - X_tf.mean(axis=0, keepdims=True)
    Zc = Z_state - Z_state.mean(axis=0, keepdims=True)
    XtX = Xc.T @ Xc
    alpha_eff = alpha_ratio * np.mean(np.diag(XtX))
    return np.linalg.solve(XtX + alpha_eff * np.eye(Xc.shape[1]), Xc.T @ Zc).T


def main() -> None:
    # -------------------------------------------------------------------------
    # 1. Load Mouse GSE139107 & Human KPMP to build exact 799-gene intersection
    # -------------------------------------------------------------------------
    mouse_path = find_input_file("mouse_iri_pt_stage1_clean.h5ad")
    kpmp_path = find_input_file("kpmp_pt_stage0_clean.h5ad")
    print(f"[LOAD] Mouse: {mouse_path}")
    print(f"[LOAD] KPMP:  {kpmp_path}")

    ad_m = ad.read_h5ad(mouse_path)
    ad_h = ad.read_h5ad(kpmp_path)

    m_genes = {str(g).upper(): i for i, g in enumerate(ad_m.var_names)}
    h_genes = {str(g).upper(): i for i, g in enumerate(ad_h.var_names)}
    shared_upper = sorted(set(m_genes) & set(h_genes))
    assert len(shared_upper) == 799, f"Expected 799 shared genes, got {len(shared_upper)}"

    m_idx = [m_genes[g] for g in shared_upper]
    shared_tfs = [tf for tf in CANDIDATE_TFS if tf in shared_upper]
    assert len(shared_tfs) == 18, f"Expected 18 shared TFs, got {len(shared_tfs)}"
    tf_idx = [shared_upper.index(tf) for tf in shared_tfs]

    Xm_raw = to_dense_float(ad_m.X[:, m_idx])
    Xm_l2 = l2_normalize_rows(Xm_raw)

    # -------------------------------------------------------------------------
    # 2. Mouse LOAO Per-Animal & Animal-by-State Inventory (Blocker 1.1)
    # -------------------------------------------------------------------------
    m_ct = ad_m.obs["celltype"].astype(str).to_numpy()
    m_grp = ad_m.obs["Group"].astype(str).to_numpy()
    m_rep = ad_m.obs["Replicates"].astype(str).to_numpy()
    animal_id = np.array([f"{g}__{r.split('_')[0]}" for g, r in zip(m_grp, m_rep)])

    is_ctrl = np.isin(m_ct, ["PTS1", "PTS2", "PTS3"]) & (m_grp == "Control")
    is_fr = m_ct == "NewPT2"
    cls_mask = is_ctrl | is_fr
    y_all = np.where(is_fr, 1, np.where(is_ctrl, 0, -1))

    unique_animals = sorted(np.unique(animal_id))
    assert len(unique_animals) == 18, f"Expected 18 biological mice, got {len(unique_animals)}"

    oof_logits = np.full(len(m_ct), np.nan, dtype=np.float64)
    for held_animal in unique_animals:
        tr_all = animal_id != held_animal
        tr_cls = tr_all & cls_mask
        te_cls = (animal_id == held_animal) & cls_mask
        if not np.any(te_cls):
            continue

        mu_tr = Xm_l2[tr_all].mean(axis=0, keepdims=True)
        pca = PCA(n_components=N_PCS, random_state=SEED)
        pca.fit(Xm_l2[tr_all] - mu_tr)

        Z_tr = pca.transform(Xm_l2[tr_cls] - mu_tr)
        Z_te = pca.transform(Xm_l2[te_cls] - mu_tr)

        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED)
        clf.fit(Z_tr, y_all[tr_cls])
        oof_logits[te_cls] = clf.decision_function(Z_te)

    # Export per-animal x state table
    per_animal_rows = []
    for aid in unique_animals:
        grp = aid.split("__")[0]
        for state_name, state_val in [("Control_PTS1_S2_S3", 0), ("NewPT2", 1)]:
            mask = (animal_id == aid) & (y_all == state_val)
            if np.any(mask):
                vals = oof_logits[mask]
                per_animal_rows.append({
                    "animal_id": aid,
                    "group": grp,
                    "state": state_name,
                    "label": state_val,
                    "n_nuclei": int(mask.sum()),
                    "oof_mean_logit": float(np.mean(vals)),
                    "oof_sd_logit": float(np.std(vals, ddof=1)) if mask.sum() > 1 else 0.0,
                    "oof_median_logit": float(np.median(vals)),
                })

    per_animal_df = pd.DataFrame(per_animal_rows)
    per_animal_df.to_csv(OUT_DIR / "stage22_mouse_loao_per_animal.csv", index=False)

    # Export animal inventory summary
    ctrl_animals = set(per_animal_df.loc[per_animal_df["label"] == 0, "animal_id"])
    fr_animals = set(per_animal_df.loc[per_animal_df["label"] == 1, "animal_id"])
    both_animals = sorted(ctrl_animals & fr_animals)
    cell_auc = float(roc_auc_score(y_all[cls_mask], oof_logits[cls_mask]))
    agg_auc = float(roc_auc_score(per_animal_df["label"], per_animal_df["oof_mean_logit"]))

    inv_df = pd.DataFrame([{
        "n_total_biological_animals": len(unique_animals),
        "n_animals_control_PTS1_S2_S3": len(ctrl_animals),
        "n_animals_NewPT2": len(fr_animals),
        "n_animals_contributing_both_states": len(both_animals),
        "animals_contributing_both_states": ",".join(both_animals),
        "n_nuclei_control_PTS1_S2_S3": int(is_ctrl.sum()),
        "n_nuclei_NewPT2": int(is_fr.sum()),
        "n_nuclei_NewPT2_in_control_mice": int(((m_grp == "Control") & is_fr).sum()),
        "oof_cell_roc_auc": cell_auc,
        "animal_by_state_mean_logit_separation_auc": agg_auc,
    }])
    inv_df.to_csv(OUT_DIR / "stage22_mouse_animal_inventory.csv", index=False)
    print(f"[STAGE 22] Cell OOF ROC-AUC={cell_auc:.4f} | Animal-by-state sep={agg_auc:.4f} | Overlap animals={len(both_animals)} ({both_animals})")

    # -------------------------------------------------------------------------
    # 3. Strict LOO-Systema Mean-Shift Provenance on Verified `sample.*` Columns (Blocker 1.3A)
    # -------------------------------------------------------------------------
    mu_m_l2 = Xm_l2.mean(axis=0, keepdims=True)
    pca_l2 = PCA(n_components=N_PCS, random_state=SEED)
    Zm_l2 = pca_l2.fit_transform(Xm_l2 - mu_m_l2)

    Xm_tf_raw = Xm_raw[:, tf_idx]
    Xm_tf_std = (Xm_tf_raw - Xm_tf_raw.mean(axis=0)) / (Xm_tf_raw.std(axis=0) + 1e-8)
    B_mouse_all = fit_ridge_operator(Xm_tf_std, Zm_l2, alpha_ratio=0.05)

    hnf4_path = ensure_download(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE226nnn/GSE226439/suppl/GSE226439_all.gene_counts.tsv.gz",
        os.path.join(WORK_ROOT, "GSE226439_all.gene_counts.tsv.gz"),
    )
    ledru_path = ensure_download(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE220nnn/GSE220222/suppl/GSE220222_all_rnaseq_gene_counts.tsv.gz",
        os.path.join(WORK_ROOT, "GSE220222_all_rnaseq_gene_counts.tsv.gz"),
    )

    def to_log2_cpm_samples_only(df: pd.DataFrame) -> pd.DataFrame:
        gene_col = df.columns[0]
        for cand in ["gene_name", "symbol", "Symbol", "Gene", "external_gene_name"]:
            if cand in df.columns:
                gene_col = cand
                break
        sample_cols = [c for c in df.columns if c.startswith("sample.")]
        assert len(sample_cols) > 0, "No sample.* columns detected!"
        mat = df[sample_cols].copy()
        mat.index = df[gene_col].astype(str).str.upper()
        mat = mat.groupby(mat.index).sum()
        lib = mat.sum(axis=0).replace(0, np.nan)
        return np.log2(mat.div(lib, axis=1) * 1e6 + 1.0)

    log_hnf4 = to_log2_cpm_samples_only(pd.read_csv(hnf4_path, sep="\t"))
    log_ledru = to_log2_cpm_samples_only(pd.read_csv(ledru_path, sep="\t"))

    pert_specs = [
        ("GSE226439_HNF4A_KO", log_hnf4, [c for c in log_hnf4.columns if "an1" in c], [c for c in log_hnf4.columns if "2g4" in c], "HNF4A", 6, 6),
        ("GSE220222_siNFAT5", log_ledru, [c for c in log_ledru.columns if ".nt" in c], [c for c in log_ledru.columns if ".nf" in c], "NFAT5", 3, 3),
        ("GSE220222_siPPARA", log_ledru, [c for c in log_ledru.columns if ".nt" in c], [c for c in log_ledru.columns if ".pp" in c], "PPARA", 3, 3),
        ("GSE220222_siHIVEP2", log_ledru, [c for c in log_ledru.columns if ".nt" in c], [c for c in log_ledru.columns if ".hiv" in c], "HIVEP2", 3, 3),
        ("GSE220222_siCREB5", log_ledru, [c for c in log_ledru.columns if ".nt" in c], [c for c in log_ledru.columns if ".cr" in c], "CREB5", 3, 3),
    ]

    def project_bulk_vec(series_upper: pd.Series) -> np.ndarray:
        vec = np.zeros(len(shared_upper), dtype=np.float64)
        for i, g in enumerate(shared_upper):
            if g in series_upper.index:
                vec[i] = float(series_upper.loc[g])
        v_l2 = vec / (np.linalg.norm(vec) + 1e-8)
        return pca_l2.transform((v_l2 - mu_m_l2.ravel())[None, :])[0]

    def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    emp_shifts, pred_shifts, meta = {}, {}, {}
    vec_rows = []
    for name, mat, c_cols, t_cols, tf, exp_nc, exp_nt in pert_specs:
        assert len(c_cols) == exp_nc, f"{name}: expected {exp_nc} ctrl cols, got {len(c_cols)} ({c_cols})"
        assert len(t_cols) == exp_nt, f"{name}: expected {exp_nt} trt cols, got {len(t_cols)} ({t_cols})"
        z_ctrl = project_bulk_vec(mat[c_cols].mean(axis=1))
        z_trt = project_bulk_vec(mat[t_cols].mean(axis=1))
        dz_emp = z_trt - z_ctrl
        dz_pred = -2.0 * B_mouse_all[:, shared_tfs.index(tf)]
        emp_shifts[tf] = dz_emp
        pred_shifts[tf] = dz_pred
        meta[tf] = (name, sorted(c_cols), sorted(t_cols))

        row_e = {"experiment": name, "TF": tf, "vector_type": "empirical_dz"}
        row_p = {"experiment": name, "TF": tf, "vector_type": "predicted_dz"}
        for pc in range(N_PCS):
            row_e[f"PC{pc+1}"] = float(dz_emp[pc])
            row_p[f"PC{pc+1}"] = float(dz_pred[pc])
        vec_rows.extend([row_e, row_p])

    pd.DataFrame(vec_rows).to_csv(OUT_DIR / "q5_perturbation_30d_vectors.csv", index=False)

    tfs_eval = [s[4] for s in pert_specs]
    full_mean_emp = np.mean([emp_shifts[t] for t in tfs_eval], axis=0)
    full_mean_pred = np.mean([pred_shifts[t] for t in tfs_eval], axis=0)

    q5_rows = []
    for tf in tfs_eval:
        others = [t for t in tfs_eval if t != tf]
        loo_mean_emp = np.mean([emp_shifts[t] for t in others], axis=0)
        loo_mean_pred = np.mean([pred_shifts[t] for t in others], axis=0)

        cos_raw = cos_sim(emp_shifts[tf], pred_shifts[tf])
        cos_loo_ms = cos_sim(emp_shifts[tf], loo_mean_emp)
        cos_full_ms = cos_sim(emp_shifts[tf], full_mean_emp)
        cos_sys_full = cos_sim(emp_shifts[tf] - full_mean_emp, pred_shifts[tf] - full_mean_pred)
        cos_sys_loo = cos_sim(emp_shifts[tf] - loo_mean_emp, pred_shifts[tf] - loo_mean_pred)
        assert abs(cos_sys_full - cos_sys_loo) < 1e-8, f"Algebraic LOO centering invariance check failed: diff={abs(cos_sys_full - cos_sys_loo)}"

        name, c_cols, t_cols = meta[tf]
        q5_rows.append({
            "experiment": name,
            "TF": tf,
            "n_ctrl": len(c_cols),
            "n_trt": len(t_cols),
            "ctrl_cols": ",".join(c_cols),
            "trt_cols": ",".join(t_cols),
            "cos_raw_30D": cos_raw,
            "cos_loo_meanshift_baseline": cos_loo_ms,
            "cos_full_meanshift_baseline": cos_full_ms,
            "cos_systema_centered_full": cos_sys_full,
            "cos_systema_centered_loo": cos_sys_loo,
        })

    q5_df = pd.DataFrame(q5_rows)
    q5_df.to_csv(OUT_DIR / "q5_loo_systema.csv", index=False)
    print(
        f"[Q5 LOO-SYSTEMA] Mean raw={q5_df['cos_raw_30D'].mean():+.4f} | "
        f"Mean LOO mean-shift={q5_df['cos_loo_meanshift_baseline'].mean():+.4f} | "
        f"Mean centered={q5_df['cos_systema_centered_loo'].mean():+.4f}"
    )
    print("[DONE] All four v18 provenance CSVs written to:", OUT_DIR)


if __name__ == "__main__":
    main()
