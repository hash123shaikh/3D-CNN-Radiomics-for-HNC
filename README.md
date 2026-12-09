# Three-dimensional deep learning and foundation-model features for predicting head and neck cancer outcomes from CT

Code for a three-dimensional whole-disease CNN combined with CT foundation-model (CT-FM) features and clinical variables, compared with the CT convolutional neural network of Mateus et al. (*Sci. Rep.* 13, 18176, 2023), for
distant metastasis (DM), locoregional recurrence (LR) and overall survival (OS) in head and neck cancer. The analysis
uses the raw three-dimensional CT and radiotherapy structure sets of the same 431 patients from five centres. It
covers four parts:

- an audit of the released preprocessed images;
- controlled probes of the published model weights;
- 2D and 3D networks, attention-based multiple-instance learning and foundation-model probes (CT-FM, DINOv2), each with matched controls;
- volume and geometry baselines of all gross disease.

## Data

| Collection | Role | Source |
|---|---|---|
| Head-Neck-PET-CT (HGJ, CHUS, HMR, CHUM) | development | https://doi.org/10.7937/K9/TCIA.2017.8oje5q00 |
| HN1 (MAASTRO Clinic) | external test | https://doi.org/10.7937/tcia.2019.8kap372n |
| Released code, preprocessed images and weights of Mateus et al. | published model | https://github.com/MaastrichtU-CDS/hn_cnn |

Expected layout (paths can be overridden with `HNC_DATA_DIR`, `HNC_HNPET_DIR` and `HNC_MAASTRO_DIR`):

```
data/Head-Neck-PET-CT/Images/<patient>/...            DICOM CT + RTSTRUCT
data/Head-Neck-PET-CT/INFOclinical_HN_Version2_30may2018.xlsx
data/Head-Neck-PET-CT/gtv_primary_rois.csv            primary-GTV structure names (included)
results/patient_manifest.csv                          per-patient manifest: cohort, centre, primary and nodal structures used, endpoint inclusion, labels and CV folds
data/MAASTRO/Images/<patient>/...                     DICOM CT + RTSTRUCT
data/MAASTRO/clinical_data.csv
external/hn_cnn/                                      git clone https://github.com/MaastrichtU-CDS/hn_cnn
```

The patient selection, binary endpoints and the cohort split and cross-validation folds of the original study are in
`splits/`. No patient data are stored in this repository other than derived, de-identified result tables
(`results/`), which refer to the public TCIA patient identifiers.

## Installation

```bash
conda create -n hnc3d python=3.10 && conda activate hnc3d
pip install -r requirements.txt               # or: conda env create -f environment.yml
pip install --no-deps lighter-zoo==0.1.3      # CT-FM feature extractor
```

A CUDA GPU is needed for network training and the foundation-model features. Each 2D run takes about 12 s and each
3D run about 2 min on a single GPU.

## Running

`run_pipeline.sh` runs all steps in order. Each step reads and writes `work/`.

| Step | Script | Output |
|---|---|---|
| 1 | `prep3d.py` | 1 mm CT and primary/nodal label maps (`work/vol/`) |
| 2 | `build_table.py` | endpoints, clinical variables, splits (`work/table.csv`) |
| 3 | `inputs.py`, `inputs_union2d.py` | 2D/3D/bag model inputs, `geometry.csv` |
| 4 | `run_all.sh` (`make_jobs.py`, `train.py`) | all network runs (`work/preds/`) |
| 5 | `baselines.py` | volume, geometry and clinical baselines |
| 6 | `evaluate.py` | external evaluation, `results.csv` |
| 7–8 | `fm_features.py`, `fm_models.py` | CT-FM and DINOv2 embeddings and probes |
| 9 | `geometry2.py`, `audit_released.py` | geometry of all GTVs; area and volume audit of the released data |
| 10 | `published_cnn.py`, `published_nodes.py`, `published_explain.py` | probes of the published CNN |
| 11 | `occlusion3d.py` | occlusion of the 3D whole-disease network |
| 12 | `extent_analysis.py`, `extent_robust.py`, `lr_dissect.py`, `final_checks.py` | extent, LR analysis, paired comparison, leave-one-centre-out, multiplicity |
| 13–14 | `revision_checks.py`, `revision_checks2.py` | rebuild validation, minimum detectable difference, all geometric measures, MIL diagnostics, shape-based audit |
| 15 | `matrix2x2.py`, `matrix_analysis.py` | train × test tumour-definition matrix with retrained networks |
| 16 | `released_interventions.py` | nodes erased from the released images, area-matched control, placebo in the training cohort, paired edits, the seven events |
| 17 | `rebuild_faithful.py` | rebuild of the released images following the released preprocessing code |
| 18 | `oof_edits.py` | controlled edits evaluated on held-out folds and HN1 |
| 19 | `released_interventions2.py` | erasure margins, area- and tip-matched controls, placebo by centre, interaction tests, audit sweep and null, C-index |
| 20 | `train_fixed_epoch.sh`, `fusion_model.py`, `occlusion_fixed.py`, `cox_sensitivity.py`, `round3_checks.py`, `round4_checks.py`, `round5_checks.py`, `round5_loco.py`, `round7_checks.py`, `round8_checks.py`, `round9_checks.py`, `round10_checks.py`, `acquisition_params.py`, `fusion_figures.py`, `fig_architecture.py`, `fig_diagrams.py`, `fig2_architecture.svg` (vector source of Fig. 2, drafted with Gemini and edited; rendered with `cairosvg`) | method paper: fixed-epoch 3D whole-disease CNN (3 seeds), CT-FM + clinical fusion, ablations (2D and 3D, primary only, all GTVs, masks only), penalised Cox sensitivity analysis, leave-one-centre-out validation, competing-risk and training-variance checks, nodal-stage and clinical-baseline variants, Holm-adjusted comparisons, occlusion and figures (`figures/method_paper/`) |
| – | `figures.py`, `ms_figures.py`, `ms_figures2.py` | figures |

The data-handling package `hncdata/` reads the DICOM data and clinical tables and handles the following:

- contour rasterisation;
- assignment of the primary and nodal GTVs;
- the binary endpoint labels.

## Results

`results/` contains every derived table reported in the paper:

- `results.csv`: all model families, designs and losses;
- `published_*.csv`, `png_audit.csv`, `rev_audit_shape.csv` and `rev_rebuild_*.csv`: the published-model probes and image audit;
- `final_*.csv`: paired comparisons, leave-one-centre-out validation and multiplicity;
- `rev_*.csv`: the review checks;
- `matrix2x2_*.csv`, `ri_*.csv`, `ri2_*.csv`, `rf_*.csv` and `oof_edits.csv`: the train × test matrix, the interventions on the released images, the faithful rebuild and the held-out edits;
- `label_mapping_summary.csv`: primary and nodal structure names by centre;
- `fusion_*.csv`: internal and external results, scores and risk groups of the fusion model;
- `preds.tar.gz`: the per-patient predictions of every run.

`figures/` contains the figures.

## Licence

MIT. The data remain subject to the licences of The Cancer Imaging Archive collections and of the released
Mateus et al. repository.

## Trained weights

`weights/m6_whole_ctx__{DM,LR,OS}__cv{1-5}__s{1-3}__bce__last.pt` are the 45 trained three-dimensional whole-disease CNNs
(final epoch of fixed 80-epoch training; `train.CNN3D(3)`), used by `fusion_model.py` and `occlusion_fixed.py`.

## Peer-review rounds

`review_rounds/Round_NN.pdf` contains each internal review round: reviewer verdicts, the author response and the full reviews.
