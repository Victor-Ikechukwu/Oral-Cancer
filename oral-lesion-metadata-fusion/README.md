# Adding patient metadata to images for oral lesion classification

Code, analysis plan and results for the study "Adding patient metadata to images gives little or no gain in oral lesion classification across two public cohorts".

- **Study A:** smartphone photographs and metadata (SMART-OM), oral potentially malignant disorder (OPMD) or not
- **Study B:** histopathology and metadata (NDB-UFES), carcinoma or leukoplakia
- **Study C:** one model with shared layers for both cohorts

![Methodology](figures/v2_fig1_methodology.png)

## Main results (AUROC, 95% CI)
| | Images only | Gated fusion | Difference |
|---|---|---|---|
| Study A, 325 patients | 0.904 (0.861 to 0.942) | 0.932 (0.903 to 0.959) | +0.029 (0.001 to 0.059), P = 0.044 |
| Study B, 77 lesions | 0.945 (0.886 to 0.990) | 0.930 (0.859 to 0.987) | -0.015 (-0.045 to 0.008), P = 0.246 |

The gain in Study A was significant in one of three sensitivity analyses. There is no external validation. The models are for research only and must not be used for diagnosis.

## Contents
- `PROTOCOL.md`: analysis plan, with every later change and correction
- `code/`: all scripts
- `results/`: metrics (`metrics_*.json`), held-out predictions (`oof_*.csv`), cross-validation output (`cv/`), and `trace_paper_values.csv`, which links each computed value in the paper to its results file
- `figures/`: figures of the paper and its supplement

Files whose names contain `v2` belong to the post hoc analyses: ablation, published fusion methods and explanations.

## Data
Both datasets are CC BY 4.0 and are not included here.
- **SMART-OM** (doi 10.6084/m9.figshare.31341790.v1): `bash download_smartom.sh ../data/raw`
- **NDB-UFES, version 5** (doi 10.17632/bbmmm4wgr8.5): download `images.zip`, `ndb-ufes.csv` and `data_dictionary.ods` in a browser and place them in `data/raw/ndbufes/`

## Installation
Python 3.12 and an NVIDIA GPU (developed on a GTX 1060, 6 GB).
```
pip install -r requirements.txt
```
The pretrained image encoders are downloaded through `timm` and `huggingface_hub` on first use.

## Reproducing the results
Run from `code/`. `W` stands for the path of this repository.

1. Prepare SMART-OM: `prepare_smartom.py W`, `build_cohort_smartom.py W`, `extract_features.py W smartom`, `make_bags_A.py W`
2. Prepare NDB-UFES: `prepare_ndb.py W`, `make_bags_B.py W`
3. Test the models: `test_models.py`
4. Train: `bash run_queue.sh python W`. Finished runs in `results/cv/` are skipped, so move those files away to train again. `gpu_guard.py 90 82` can run beside it and pauses training while the GPU is hot.
5. Metrics: `analyze.py W <tag>` for A, B, B_tier2, A_noconflict, A_clinagree and A_exif; then `analyze_3class.py W`, `shortcuts_and_splits.py W`, `shortcuts_B.py W`, `extras.py W`
6. Post hoc analyses: `ablate.py W <A|B|B_tier2>`, `explain.py W <A|B>`, `analyze_v2.py W`
7. Figures: `figures.py W`, then `figures_v2.py W method ablation encoders maps maps_median localised checks`

`explain.py` must be run before `analyze_v2.py` and `figures_v2.py`, because its image maps (about 120 MB) are too large to include. `rerun_metablock.py` was used once, for the MetaBlock correction recorded in `PROTOCOL.md`.

The files in `results/cv/` are Python pickles. Only load pickles from sources you trust.

## Image credits
Example images in `figures/` come from SMART-OM and NDB-UFES and are reproduced under CC BY 4.0, cropped and with overlays added.
