# How Cell-State Composition Reshapes Transcription Factor Rankings and Inferred Reachability in Kidney and Lung Epithelia

**Authors:** Fatemeh Nazari, Vahid Anari, Zahra Jafarisavari  
**Manuscript & Electronic Supplementary Material:** Hosted via bioRxiv preprint and *Journal of the Royal Society Interface* (JRSI) submission.

## Repository Contents (v18 Release)
- `code/` — Unified audit scripts (`stage12_13` through `stage25_v18_provenance_audit.py`), figure builder (`rebuild_all_jrsi_figures.py`), and shared typography/palette module (`style_jrsi.py`).
- `notebooks/` — Upstream preprocessing and discovery notebooks (`00_kpmp_clean.ipynb` through `04_sparse_optimal_control.ipynb`).
- `data/` — Verified exported CSV/NPY/JSON outputs powering all figures and tables, including `data/stage25_provenance/` (`stage22_mouse_loao_per_animal.csv`, `stage22_mouse_animal_inventory.csv`, `q5_loo_systema.csv`, `q5_perturbation_30d_vectors.csv`).
- `figures/` — All 7 publication-ready vector PDF figures (`fig1_v6.pdf` through `fig6_v10.pdf`) regenerated deterministically from `data/` via `code/rebuild_all_jrsi_figures.py`.
- `assets/` — Vector schematic SVG icons (Servier Medical Art CC BY 4.0 & Bioicons CC0).
- `requirements.txt` — Python dependencies for local figure reproduction and full pipeline execution.

## Reproducing All Figures Locally
```bash
pip install -r requirements.txt
python3 code/rebuild_all_jrsi_figures.py
```

## Running the Raw-H5AD Provenance Audit (Kaggle CPU, ~30s)
With `mouse_iri_pt_stage1_clean.h5ad` and `kpmp_pt_stage0_clean.h5ad` attached (publicly available via GSE139107 and KPMP Atlas):
```bash
python3 code/stage25_v18_provenance_audit.py
```
