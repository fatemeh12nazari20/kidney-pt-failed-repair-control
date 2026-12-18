# Cell-State Composition Shifts Inferred Reachability and Transcription Factor Rankings in Kidney and Lung Epithelia

Code, verified analysis outputs, publication figures, and manuscript files for:

> **Fatemeh Nazari**$^{1,2}$ and **Zahra Jafarisavari**$^{2}$  
> $^1$ School of Medicine, Tehran Medical Sciences, Islamic Azad University, Tehran, Iran  
> $^2$ Pediatric Urology and Regenerative Medicine Research Center, Gene, Cell & Tissue Research Institute, Tehran University of Medical Sciences, Tehran, Iran  
> Contact: `fatemeh.nazari.a@gmail.com`

---

## Overview

Single-cell studies of epithelial repair frequently estimate transcription factor (TF) regulatory associations from mixtures of differentiated and injured cell states. Across **280,893 epithelial profiles** from six single-cell/single-nucleus datasets (**98 human kidney donors**, **118 human lung donors**, and **two murine kidney injury cohorts**) alongside **five human bulk TF perturbation contrasts**, we derive a closed-form covariance decomposition for sparse bounded directional reachability and audit how cell-state composition, cohort sampling, and representation govern:

1. **Cross-species kidney scoring & donor clinical separation** (Mouse GSE139107 $\to$ Human KPMP, $n=79$ donors; Wilson et al. 2022, $n=11$; Kuppe et al. 2021, $n=8$).
2. **Closed-form mixture-covariance capacity shifts & TF target-ranking instability** (within-population $R^2 = 0.92$--$0.96$; out-of-donor KPMP shape $r = 0.84$--$0.91$, mean ratio $R^2 < 0$).
3. **Cross-organ human lung framework audit** (Natri et al. 2024 / GSE227136; $49{,}808$ alveolar epithelial cells across $118$ donors; 30 stratified 50/50 donor splits across 5 sensitivity runs including strict no-TF/no-Transitional PCA and donor-exclusion audits).
4. **All-five human bulk perturbation contrasts** (GSE226439 & GSE220222) with exact $5!=120$ and within-RPTEC $4!=24$ permutation tests and Systema-inspired shared mean-shift centering.
5. **Controlled $2\times 2$ Sinkhorn Optimal Transport dynamics**, comparing regularized Mahalanobis proximity ($590/600$ moving closer to healthy PT) against linear classifier boundary crossing ($13/596$ initially positive nuclei crossing $\ell \le 0$) and grouped 3-split animal-cohort evaluation.

---

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── .gitignore
├── manuscript/
│   ├── CellSystems_Report_Manuscript_v10_Final.pdf   # Frozen final manuscript (25 pages)
│   └── CellSystems_Report_Manuscript_v10_Final.tex   # Complete LaTeX source
├── figures/
│   ├── Figure1.pdf   # Cross-species KPMP transfer, clinical separation & mouse animals
│   ├── Figure2.pdf   # Closed-form mixture-covariance theory & KPMP OOD generalization
│   ├── Figure3.pdf   # External human kidney validation (Wilson 2022 & Kuppe 2021)
│   ├── Figure4.pdf   # Cross-organ human lung 30-split audit & AT2 donor scores (Natri 2024)
│   ├── Figure5.pdf   # Five human TF perturbation contrasts & permutation specificity
│   ├── Figure6.pdf   # Controlled 2x2 dynamic OT, Mahalanobis vs. crossing & grouped CV
│   └── Figure7.pdf   # TF ranking instability, sign reversals & KPMP within-aPT contrasts
├── code/
│   ├── pipelines/
│   │   ├── stage14_18_unified_audit.py               # KPMP, mixture theory, perturbations & 2x2 OT
│   │   ├── stage19_external_human_validation.py      # Wilson 2022 & Kuppe 2021 external audits
│   │   └── stage20_v9_lung_complete_audit.py         # Natri 2024 5-run leakage-free lung audit
│   ├── figures/
│   │   ├── build_v6_figures.py                       # Figures 1, 2, 5
│   │   ├── build_v9_figures.py                       # Figures 3, 7
│   │   ├── build_fig4_v10.py                         # Figure 4
│   │   └── build_fig6_v10.py                         # Figure 6
│   └── notebooks/                                    # Exploratory & preprocessing notebooks (00–04)
└── results/
    ├── stage14_18_kidney/                            # 26 verified CSV/JSON tables (KPMP, mouse, OT)
    ├── stage19_external_kidney/                      # 7 verified CSV/JSON tables (Wilson & Kuppe)
    └── stage20_lung_v9/                              # 45 verified files (manifest_v9.json, 5 runs)
```

---

## Public Datasets Used

Raw `.h5ad` / count matrices are not redistributed here due to file size; all are publicly available from their original repositories:

| Cohort / Resource | Accession / Repository | Epithelial Profiles |
| :--- | :--- | :--- |
| Kirita et al. (2020) Mouse IRI snRNA-seq | NCBI GEO `GSE139107` | 50,175 PT nuclei |
| Xu et al. (2022) External Mouse IRI snRNA-seq | NCBI GEO `GSE197626` | 49,958 PT nuclei (14 mice) |
| KPMP Human Kidney Biopsy Atlas snRNA-seq | KPMP Data Repository | 87,599 PT nuclei (79 donors) |
| Wilson et al. (2022) Human DKD snRNA-seq | CZ CELLxGENE (`b3e2c6e3-9b05-4da9-8f42-da38a664b45b`) | 11,478 PT nuclei (11 donors) |
| Kuppe et al. (2021) Human CD10+ PT scRNA-seq | Zenodo `4059315` (`Human_CD10plus`) | 31,875 PT cells (8 donors) |
| Natri et al. (2024) Human Lung Fibrosis scRNA-seq | NCBI GEO `GSE227136` / CZ CELLxGENE | 49,808 alveolar cells (118 donors) |
| Yoshimura et al. (2023) & Ledru et al. (2024) Bulk TF Perturbations | NCBI GEO `GSE226439`, `GSE220222` | 5 human perturbation contrasts |

---

## Reproducibility

- All random seeds are fixed (`seed = 42`).
- Exact software versions, hyperparameters, and per-run summaries are serialized in:
  - `results/stage14_18_kidney/model_configuration.json`
  - `results/stage19_external_kidney/stage19_summary.json`
  - `results/stage20_lung_v9/manifest_v9.json` and `results/stage20_lung_v9/all_runs_overview.csv`

---

## Licensing & Figure Credits

- Code in this repository is released under the **MIT License** (see `LICENSE`).
- Schematic icons in Figures 1A and 5A were adapted from **Servier Medical Art** (<https://smart.servier.com/>), licensed under **CC BY 4.0** (<https://creativecommons.org/licenses/by/4.0/>), and **Bioicons** (<https://bioicons.com/>; **CC0**).
