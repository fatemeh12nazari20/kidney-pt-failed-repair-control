"""
Stage 22: Animal-Level Leave-One-Animal-Out (LOAO) Cross-Validation
for the Exact 799-Gene Murine Failed-Repair Classifier (GSE139107)

Directly answers Dr. Vahid Anari's request:
"I could not find the performance of the original 799-gene classifier on held-out mice.
 It would be useful to report this using animal-level cross-validation, with the same
 model configuration used for the human data."

Matches stage14_18_unified_audit.py / stage21_kidney_reviewer_ablations.py verbatim:
  - 799 uppercased shared gene symbols (Mouse GSE139107 <-> Human KPMP)
  - Row-wise L2 normalization: x_hat = x / (||x||_2 + 1e-8)
  - 30D PCA fitted exclusively on training mice (plus sensitivity check with fixed PCA)
  - Balanced L2 Logistic Regression (C=1.0, class_weight="balanced", max_iter=1000, seed=42)
  - Biological animal ID = (Group, Replicates.split('_')[0]) so technical libraries
    (e.g., 1_1/1_2, 2_1/2_2) from the same mouse never span train and test.

Runtime: ~15-30 seconds on Kaggle CPU.
"""

import glob
import os
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
)

SEED = 42
N_PCS = 30
WORK_ROOT = "/kaggle/working" if os.path.exists("/kaggle/working") else "."
OUT_DIR = Path(tempfile.mkdtemp(prefix="stage22_mouse_loao_", dir=WORK_ROOT))
print(f"[INIT] Output directory: {OUT_DIR}")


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


def main():
    # 1. Load exact Mouse & KPMP files to recover the identical 799 shared symbols
    kpmp_path = find_input_file("kpmp_pt_stage0_clean.h5ad")
    mouse_path = find_input_file("mouse_iri_pt_stage1_clean.h5ad")
    print(f"[LOAD] KPMP : {kpmp_path}")
    print(f"[LOAD] Mouse: {mouse_path}")

    adata_h = ad.read_h5ad(kpmp_path)
    adata_m = ad.read_h5ad(mouse_path)

    h_var_upper = {g.upper(): g for g in adata_h.var_names}
    m_var_upper = {g.upper(): g for g in adata_m.var_names}
    shared_upper = sorted(set(h_var_upper.keys()) & set(m_var_upper.keys()))
    print(f"[GENES] Shared gene symbols: {len(shared_upper)} (expected 799)")

    Xm_raw = to_dense_float(adata_m[:, [m_var_upper[g] for g in shared_upper]].X)
    Xm_l2 = l2_normalize_rows(Xm_raw)

    m_ct = adata_m.obs["celltype"].astype(str).values
    m_grp = adata_m.obs["Group"].astype(str).values
    m_rep = adata_m.obs["Replicates"].astype(str).values
    m_animal_num = np.array([r.split("_")[0] for r in m_rep], dtype=str)
    # Unique biological mouse ID across independent terminal timepoints
    m_bio_id = np.array([f"{g}__M{a}" for g, a in zip(m_grp, m_animal_num)], dtype=str)

    # Exact primary classifier population: Control PTS1/S2/S3 (label 0) vs NewPT2 (label 1)
    is_ctrl = np.isin(m_ct, ["PTS1", "PTS2", "PTS3"]) & (m_grp == "Control")
    is_fr = m_ct == "NewPT2"
    cls_mask = is_ctrl | is_fr
    y_all = is_fr.astype(int)

    # Inspect biological animal composition in the classifier task
    print("\n[COHORT] Biological animals in primary task (Control PTS1/S2/S3 vs NewPT2):")
    animal_rows = []
    for bid in sorted(np.unique(m_bio_id[cls_mask])):
        idx = (m_bio_id == bid) & cls_mask
        n0 = int((y_all[idx] == 0).sum())
        n1 = int((y_all[idx] == 1).sum())
        reps = sorted(set(m_rep[idx]))
        grp_val = bid.split("__")[0]
        print(f"  {bid:15s} | Group={grp_val:8s} | n_ctrl={n0:5d} | n_NewPT2={n1:5d} | reps={reps}")
        animal_rows.append({
            "bio_animal_id": bid,
            "group": grp_val,
            "animal_num": bid.split("__M")[1],
            "replicates": ",".join(reps),
            "n_ctrl": n0,
            "n_newpt2": n1,
            "n_total": n0 + n1,
        })
    bio_info_df = pd.DataFrame(animal_rows)

    # 2. Strict Leave-One-Biological-Animal-Out CV (refitting mean, 30D PCA, and LogisticRegression)
    #    Note: For leak-free preprocessing, PCA is fitted on ALL nuclei of training mice (matching
    #    primary pipeline where PCA sees all GSE139107 nuclei except the held-out mouse).
    #    We also run a stricter variant where PCA sees only training-fold Control/NewPT2 nuclei.
    unique_bio_ids = sorted(np.unique(m_bio_id[cls_mask]))

    def run_loao(pca_scope="all_train_mouse_nuclei"):
        oof_logits = np.full(len(m_bio_id), np.nan, dtype=np.float64)
        oof_probs = np.full(len(m_bio_id), np.nan, dtype=np.float64)

        for bid in unique_bio_ids:
            test_mouse = m_bio_id == bid
            if pca_scope == "all_train_mouse_nuclei":
                pca_train = ~test_mouse
            elif pca_scope == "cls_train_only":
                pca_train = (~test_mouse) & cls_mask
            elif pca_scope == "fixed_full_pca":
                pca_train = np.ones(len(m_bio_id), dtype=bool)
            else:
                raise ValueError(pca_scope)

            cls_train = (~test_mouse) & cls_mask
            cls_test = test_mouse & cls_mask

            mu_tr = Xm_l2[pca_train].mean(axis=0, keepdims=True)
            pca = PCA(n_components=N_PCS, random_state=SEED)
            pca.fit(Xm_l2[pca_train] - mu_tr)

            Z_tr = pca.transform(Xm_l2[cls_train] - mu_tr)
            Z_te = pca.transform(Xm_l2[cls_test] - mu_tr)

            clf = LogisticRegression(
                C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED
            )
            clf.fit(Z_tr, y_all[cls_train])

            oof_logits[cls_test] = clf.decision_function(Z_te)
            oof_probs[cls_test] = clf.predict_proba(Z_te)[:, 1]

        y_true = y_all[cls_mask]
        logits_oof = oof_logits[cls_mask]
        probs_oof = oof_probs[cls_mask]
        pred_oof = (logits_oof > 0).astype(int)

        auc = float(roc_auc_score(y_true, logits_oof))
        ap = float(average_precision_score(y_true, probs_oof))
        bacc = float(balanced_accuracy_score(y_true, pred_oof))
        acc = float(accuracy_score(y_true, pred_oof))

        # Per-animal summary stats
        per_animal = []
        for bid in unique_bio_ids:
            idx = (m_bio_id == bid) & cls_mask
            for label_val, label_name in [(0, "Control_PT"), (1, "NewPT2")]:
                sub = idx & (y_all == label_val)
                if sub.sum() == 0:
                    continue
                lg = oof_logits[sub]
                per_animal.append({
                    "pca_scope": pca_scope,
                    "bio_animal_id": bid,
                    "group": bid.split("__")[0],
                    "class": label_name,
                    "n_nuclei": int(sub.sum()),
                    "mean_logit": float(lg.mean()),
                    "median_logit": float(np.median(lg)),
                    "sd_logit": float(lg.std()),
                    "frac_pred_pos": float((lg > 0).mean()),
                })
        pa_df = pd.DataFrame(per_animal)

        # Animal-level ROC-AUC (Control animals vs NewPT2 animals)
        ctrl_means = pa_df[pa_df["class"] == "Control_PT"]["mean_logit"].values
        fr_means = pa_df[pa_df["class"] == "NewPT2"]["mean_logit"].values
        y_anim = np.concatenate([np.zeros(len(ctrl_means)), np.ones(len(fr_means))])
        s_anim = np.concatenate([ctrl_means, fr_means])
        anim_auc = float(roc_auc_score(y_anim, s_anim))

        # Strict subset: Control vs Day 14 NewPT2 only (zero overlap check)
        d14_fr_means = pa_df[(pa_df["class"] == "NewPT2") & (pa_df["group"] == "14days")]["mean_logit"].values
        d14_gap = float(d14_fr_means.min() - ctrl_means.max()) if len(d14_fr_means) > 0 else np.nan

        return {
            "pca_scope": pca_scope,
            "n_animals": len(unique_bio_ids),
            "n_ctrl_nuclei": int((y_true == 0).sum()),
            "n_newpt2_nuclei": int((y_true == 1).sum()),
            "oof_cell_roc_auc": auc,
            "oof_cell_pr_auc": ap,
            "oof_cell_bal_acc": bacc,
            "oof_cell_acc": acc,
            "oof_animal_mean_roc_auc": anim_auc,
            "ctrl_animal_mean_min": float(ctrl_means.min()),
            "ctrl_animal_mean_max": float(ctrl_means.max()),
            "newpt2_animal_mean_min": float(fr_means.min()),
            "newpt2_animal_mean_max": float(fr_means.max()),
            "d14_vs_ctrl_min_gap": d14_gap,
        }, pa_df

    print("\n[RUN] Executing LOAO CV across 3 PCA scopes...")
    summary_rows = []
    pa_dfs = []
    for scope in ["all_train_mouse_nuclei", "cls_train_only", "fixed_full_pca"]:
        srow, padf = run_loao(scope)
        summary_rows.append(srow)
        pa_dfs.append(padf)
        print(
            f"  Scope={scope:24s} | Cell AUC={srow['oof_cell_roc_auc']:.4f} | "
            f"PR-AUC={srow['oof_cell_pr_auc']:.4f} | BalAcc={srow['oof_cell_bal_acc']:.4f} | "
            f"Animal AUC={srow['oof_animal_mean_roc_auc']:.4f}"
        )

    # 3. Also compute strict held-out animal-level CV for ALL Control vs ALL NewPT2
    #    where one entire animal replicate block (ID 1, 2, 3) is held out across all timepoints
    #    (3-fold replicate-ID CV, mirroring the grouped logic for readers who prefer 3-fold stats).
    fold_rows = []
    for fold_id in sorted(np.unique(m_animal_num[cls_mask])):
        test_fold = m_animal_num == fold_id
        pca_tr = ~test_fold
        cls_tr = (~test_fold) & cls_mask
        cls_te = test_fold & cls_mask

        mu_tr = Xm_l2[pca_tr].mean(axis=0, keepdims=True)
        pca = PCA(n_components=N_PCS, random_state=SEED).fit(Xm_l2[pca_tr] - mu_tr)
        Z_tr = pca.transform(Xm_l2[cls_tr] - mu_tr)
        Z_te = pca.transform(Xm_l2[cls_te] - mu_tr)
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED)
        clf.fit(Z_tr, y_all[cls_tr])
        lg_te = clf.decision_function(Z_te)
        y_te = y_all[cls_te]
        fold_auc = float(roc_auc_score(y_te, lg_te))
        fold_bacc = float(balanced_accuracy_score(y_te, (lg_te > 0).astype(int)))
        fold_rows.append({
            "held_out_animal_num": fold_id,
            "n_test_ctrl": int((y_te == 0).sum()),
            "n_test_newpt2": int((y_te == 1).sum()),
            "fold_roc_auc": fold_auc,
            "fold_bal_acc": fold_bacc,
        })
    fold_df = pd.DataFrame(fold_rows)
    print("\n[3-FOLD REPLICATE-ID CV] (in-fold PCA on all train nuclei):")
    print(fold_df.to_string(index=False))
    print(
        f"  Mean fold ROC-AUC = {fold_df['fold_roc_auc'].mean():.4f} +/- {fold_df['fold_roc_auc'].std(ddof=1):.4f} | "
        f"Mean BalAcc = {fold_df['fold_bal_acc'].mean():.4f} +/- {fold_df['fold_bal_acc'].std(ddof=1):.4f}"
    )

    # Save CSVs
    sum_df = pd.DataFrame(summary_rows)
    all_pa_df = pd.concat(pa_dfs, ignore_index=True)

    sum_df.to_csv(OUT_DIR / "stage22_mouse_loao_cv_summary.csv", index=False)
    all_pa_df.to_csv(OUT_DIR / "stage22_mouse_loao_per_animal.csv", index=False)
    fold_df.to_csv(OUT_DIR / "stage22_mouse_3fold_replicate_cv.csv", index=False)
    bio_info_df.to_csv(OUT_DIR / "stage22_mouse_animal_inventory.csv", index=False)

    print("\n[SAVED] Outputs written to:", OUT_DIR)
    print("\n=== PRIMARY SUMMARY TABLE ===")
    print(sum_df.to_string(index=False))
    print("\n=== PER-ANIMAL OOF LOGITS (all_train_mouse_nuclei) ===")
    print(all_pa_df[all_pa_df["pca_scope"] == "all_train_mouse_nuclei"].to_string(index=False))


if __name__ == "__main__":
    main()