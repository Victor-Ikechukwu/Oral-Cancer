# Objective 1: images and patient metadata for oral lesions

Code, saved results and manuscript for Studies A (SMART-OM photographs), B (NDB-UFES histopathology) and C (one model for both cohorts). The analysis plan and every change to it are in `PROTOCOL.md`.

## Contents
- `Objective1_Manuscript_ScientificReports_v2.docx`, `Objective1_Supplementary_Information_v2.docx`, `Objective1_Cover_Letter_v2.docx`: current versions
- `code/`: analysis scripts
- `results/`: metrics (`metrics_*.json`), held-out predictions (`oof_*.csv`), raw cross-validation output (`cv/`), logs
- `figures/`: PNG (300 dpi) and PDF
- `manuscript/`: text sources, verified references (`refs.json`), and `trace.csv`, which links each computed value used in the paper to its results file

## Data (both CC BY 4.0, not redistributed here)
- SMART-OM: `code/download_smartom.sh <dir>/data/raw` (doi 10.6084/m9.figshare.31341790.v1)
- NDB-UFES, version 5: download by hand in a browser from doi 10.17632/bbmmm4wgr8.5 and place in `data/raw/ndbufes/`. The site blocks scripts.

## Run order
`W` is this folder. Run from `code/`. Packages are in `requirements.txt` (Python 3.12). Encoder weights must be in the local model cache.
1. SMART-OM: `prepare_smartom.py W`, `build_cohort_smartom.py W`, `extract_features.py W smartom`, `make_bags_A.py W`
2. NDB-UFES: `prepare_ndb.py W`, `make_bags_B.py W`
3. Check the models: `test_models.py`
4. Training: `run_queue.sh <python> W` (about 3 h 10 min in all on a GTX 1060; finished runs are skipped). Optional, in a second window: `gpu_guard.py 90 82 36000` pauses training while the card is hot.
5. Metrics: `analyze.py W <tag>` for tags A, B, B_tier2, A_noconflict, A_clinagree, A_exif; `analyze_3class.py W`; `shortcuts_and_splits.py W`; `shortcuts_B.py W`; `extras.py W`
6. Figures: `figures.py W`
7. Word files, from `manuscript/`: `make_all.sh <python> <python with python-docx>`, then `cover.py W`. Needs Microsoft Office for the equation converter.

### Version 2 (post hoc analyses, see the last sections of `PROTOCOL.md`)
Version 1 results and files are not changed by these steps.
1. `ablate.py W <A|B|B_tier2>`: ablations and published fusion methods (`variants.py`); finished variants are skipped
2. `explain.py W <A|B>`: Grad-CAM, LIME, their checks, Shapley and permutation importance
3. `analyze_v2.py W` writes `results/metrics_v2.json`; `figures_v2.py W method ablation encoders maps maps_median localised checks`
4. From `manuscript/`: `make_refs_v2.py`, then `make_all_v2.sh <python> <python with python-docx>`. Text is in `manuscript/v2/`, and `manuscript/v2/trace.csv` links each value to its results file.

`rerun_metablock.py` was used once, for the correction logged in the protocol. `inspect_smartom.py`, `peek_meta.py` and `audit_smartom.py` were used only to inspect the data.

## Main results (AUROC, 95% CI)
| | Image only | Gated fusion | Difference |
|---|---|---|---|
| Study A, 325 patients | 0.904 (0.861 to 0.942) | 0.932 (0.903 to 0.959) | +0.029 (0.001 to 0.059), P = 0.044 |
| Study B, 77 lesions | 0.945 (0.886 to 0.990) | 0.930 (0.859 to 0.987) | -0.015 (-0.045 to 0.008), P = 0.246 |

There is no external validation. The models are for research only.
