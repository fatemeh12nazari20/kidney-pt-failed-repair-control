# Cross-Species Proximal Tubule Failed-Repair Dynamics and Sparse Optimal Control

**Authors:** Fatemeh Nazari, Zahra Jafarisavari

This repository contains a five-stage computational pipeline analyzing kidney proximal tubule (PT) failed-repair (FR) dynamics across human Kidney Precision Medicine Project (KPMP) single-nucleus RNA-seq data and a mouse ischemia-reperfusion injury (IRI) time-course dataset. The workflow integrates cross-species latent manifold alignment, external human perturbation validation, and physiologically bounded sparse optimal control over transcription factor (TF) regulators.

## Pipeline Overview

Run the notebooks sequentially from `00` to `04`:

| Stage | Notebook | Summary | Primary Output |
| :--- | :--- | :--- | :--- |
| 0 | `00_kpmp_clean.ipynb` | Subsets human KPMP snRNA-seq to proximal tubule nuclei (`87,599` cells), computes depth-adjusted failed-repair (`FR_score`) QC, runs Wilcoxon state comparisons, and applies Harmony integration. | `kpmp_pt_stage0_clean.h5ad` (`87,599 × 2,021`) |
| 1 | `01_mouse_iri_dynamics.ipynb` | Processes the Kirita et al. (2020) mouse IRI time-course (`50,175` PT nuclei across Control, 4h, 12h, 2d, 14d, 6wk), runs 3-seed leave-one-timepoint-out (LOTO) 2-Wasserstein benchmarks (Static, Linear OT, Ridge ODE, MLP ODE, Local kNN ODE), time-shuffled null and Lyapunov stability audits, and phase-to-phase OT fate transition matrices. | `mouse_iri_pt_stage1_clean.h5ad` (`50,175 × 3,019`) |
| 2 | `02_crossspecies_manifold.ipynb` | Maps strict 1-to-1 MGI mouse–human orthologs (`17,610` pairs; `763` shared genes), performs species-only Harmony alignment (`theta=1.0`), evaluates zero-shot Mouse→Human failed-repair transfer (ROC-AUC `0.9808` full / `0.9700` with FR genes purged), donor-level Mann–Whitney U tests (`AKI p=0.00073`, `CKD p=0.00012`), and cross-species kNN mixing (`25.0%`). | `stage2_cross_species_latent.h5ad` (`137,774 × 30`) |
| 3 | `03_perturbation_validation.ipynb` | Evaluates directional concordance across 7 independent human perturbations (Ledru et al., 2024 RPTEC siRNA: `siNFAT5`, `siCREB5`, `siHIVEP2`, `siPPARA`; Yoshimura et al., 2023 kidney organoid knockouts: `HNF4A-KO`, `HNF4G-KO`, `DKO`) using a 5,000 gene-permutation null and organoid dose-response ordering. | Validation statistics (pure `h5py` reader) |
| 4 | `04_sparse_optimal_control.ipynb` | Estimates the `30 × 18` cross-species TF control operator `B` (`r=0.6440`, `17/18` sign-matched), solves exact $k$-sparse physiologically bounded optimal control (`|u_j| <= 2.0 SD`), quantifies the 200-bootstrap lock-in effort penalty (`1.90x`), performs a causal-constrained audit (`CREB5` excluded), benchmarks against 500 random 3-TF nulls, and evaluates donor-level KPMP rescue. | `stage4_control_summary.png` and summary CSVs |

## Data Sources

Large raw and intermediate `.h5ad`, `.tsv.gz`, and `.rpt` files are excluded from version control (see `.gitignore`). Download the public datasets directly from their official repositories:

* **Human KPMP snRNA-seq (`kpmp_snrna.h5ad`):** Download the public KPMP Kidney Tissue Atlas single-nucleus RNA-seq dataset (`304,989` cells × `35,439` genes) from the official KPMP Data Explorer and place it in your local `DATA_DIR` before running Stage 0.
* **Mouse IRI Time-Course (Kirita et al., 2020 — GSE139107):** [NCBI GEO GSE139107 Supplementary Files](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE139nnn/GSE139107/suppl/)
* **Mouse–Human 1-to-1 Orthologs (MGI):** [HOM\_MouseHumanSequence.rpt](https://www.google.com/search?q=https://www.informatics.jax.org/downloads/reports/HOM_MouseHumanSequence.rpt)
* **Human RPTEC siRNA Perturbations (Ledru et al., 2024 — GSE220289 / GSE220222):** [GSE220222 Gene Counts](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE220nnn/GSE220222/suppl/GSE220222_all_rnaseq_gene_counts.tsv.gz) and [Zenodo Record 10444715](https://www.google.com/search?q=https://zenodo.org/api/records/10444715)
* **Human Kidney Organoid HNF4A/HNF4G Knockouts (Yoshimura et al., 2023 — GSE226441 / GSE226439):** [GSE226439 Gene Counts](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE226nnn/GSE226439/suppl/GSE226439_all.gene_counts.tsv.gz)

## Environment & Dependencies

The notebooks were developed in Python 3.13. Core dependencies across stages:

```bash
pip install numpy pandas scipy scikit-learn matplotlib h5py statsmodels scanpy anndata harmonypy POT
```

## Directory Setup

Place downloaded raw data and intermediate `.h5ad` outputs in a local `./data` directory (configured via `DATA_DIR` / `OUT_DIR` at the top of each notebook). Do not commit `.h5ad` or raw count matrices to Git.
