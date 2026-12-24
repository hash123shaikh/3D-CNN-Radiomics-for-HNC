# Re-evaluating deep learning for predicting head and neck cancer outcome from planning CT

Code, trained weights, derived results and manuscript for a study that **re-evaluates a published CT deep-learning
model for head and neck cancer outcome** and compares it with a **three-dimensional whole-disease CNN**, **features
from a frozen CT foundation model (CT-FM)**, **clinical variables** and **simple tumour-volume baselines**, all on the
same public development and external cohorts.

Endpoints: **distant metastasis (DM) within 2 years**, **locoregional recurrence (LR) within 2 years** and
**overall survival (OS) at 4 years**.

> **Status.** Manuscript in preparation for submission. All analyses are
> exploratory (see [Analysis history](#analysis-history-and-how-to-read-the-results)).

---

## Contents

1. [Why this study](#why-this-study)
2. [What is new (novelty)](#what-is-new-novelty)
3. [Main findings](#main-findings)
4. [Study overview](#study-overview)
5. [The combined model](#the-combined-model)
6. [Data and endpoints](#data-and-endpoints)
7. [Methods in detail](#methods-in-detail)
8. [External results](#external-results), [additional candidate methods](#additional-candidate-methods-protocol-v2)
9. [Repository structure](#repository-structure)
10. [Installation](#installation)
11. [Reproducing the study](#reproducing-the-study)
12. [Result files](#result-files)
13. [Manuscript](#manuscript)
14. [Analysis history and how to read the results](#analysis-history-and-how-to-read-the-results)
15. [Limitations](#limitations)
16. [Licence, data terms and acknowledgements](#licence-data-terms-and-acknowledgements)

---

## Why this study

Every patient treated with radiotherapy for head and neck cancer has a planning CT on which the gross tumour volumes
(GTVs) are drawn. This makes it an attractive source of prognostic information, and many deep-learning models now
report good external results from it. These results are rarely checked independently.

Mateus et al. (*Sci. Rep.* 13, 18176, 2023) re-implemented the single-slice CNN of Diamant et al. and released
their **code, weights and preprocessed images**. They reported an external AUC of **0.89 for distant metastasis**
on the Dutch HN1 cohort. The design leaves out three things that are known to matter:

- the **three-dimensional** shape of the tumour;
- the **involved lymph nodes**, which carry much of the risk of distant spread;
- **clinical context** such as HPV status and nodal stage.

Large radiomics studies and prognostic challenges have also found that image features often add little to
**clinical variables and tumour volume**. This study asks two questions:

1. Does a model that adds the missing pieces (3D, nodes, a foundation model, clinical variables) do better?
2. How should any such model be judged: against earlier image models only, or also against simple baselines,
   and on the same kind of input it was trained on?

## What is new (novelty)

1. **An audit of a released benchmark.** We show that the released external (HN1) test images of the published
   network contain **nodal tumour that its training images do not**. Three independent checks support this:
   released tumour volumes, Dice comparison with rebuilt slices, and direct erasure of nodal pixels with an
   area-matched control. The published DM AUC of 0.89 is therefore **not a like-for-like benchmark**. On
   primary-tumour input, matching its training images, the network reached **0.69 with the nodes erased** and
   **0.53 on rebuilt slices**. An area-matched random erasure leaves it at 0.88.
2. **A head-to-head comparison on identical cohorts and folds.** The published 2D network, a 3D whole-disease CNN,
   a frozen CT foundation model (CT-FM), clinical variables, their fusion and volume baselines are all evaluated
   with the **same patients, cross-validation folds, endpoints and external cohort**.
3. **Ablations that separate the design choices.** We retrain 2D vs 3D, primary only vs all GTVs, and CT + masks
   vs masks only, under one fixed protocol, and add occlusion of the trained networks. This shows **where the
   distant-metastasis signal comes from**: mostly the nodal disease, which nodal stage and volume already capture.
4. **Simple baselines as the reference.** A clinical model with whole-disease volume (AUCs **0.88 / 0.70 / 0.70**)
   was not beaten by any image model. Nodal stage with volume reached 0.88 for DM, and neither CNN added to it.
   Equivalence margins (±0.05) are reported, so null results are labelled *inconclusive* rather than *negative*.
5. **A first look at a CT foundation model for this task.** Frozen CT-FM features reached 0.87 for DM, but they
   largely encoded tumour volume (65% of variance of log volume) and **cohort identity** (AUC 0.82 for telling HN1
   from the development cohort).
6. **Full transparency.** The repository includes per-patient manifests and structure assignments, all 45 trained
   3D networks, every derived result table (more than 3,600 AUC values), the analysis history and eleven rounds of
   internal peer review.

## Main findings

| Question | Answer |
|---|---|
| Are the published network's test images like its training images? | **No.** The HN1 images include nodal tumour (released volume = whole-disease volume, median ratio 1.00). The released Canadian training volumes are close to the primary (1.10). The HN1 images matched all-GTV slices better in **53 of 53** affected patients, against 1 of 70 Canadian patients. |
| What does the published network score on primary-tumour input? | DM **0.69** with nodes erased, **0.53** on rebuilt primary slices. Erasing nodes from the released images gives 0.69, and erasing the same area from the primary gives 0.88. It reaches **0.83 among node-positive patients** on the released images. |
| Is any image model better than clinical variables + volume? | **No.** None of the six Holm-adjusted primary comparisons was significant. |
| Locoregional recurrence | The published network does not discriminate (0.45). Clinical variables alone reach 0.69, and the combined model also 0.69, so the gain is clinical. |
| Overall survival | 3D CNN 0.71 externally (0.64 in cross-validation), published network 0.67, clinical + volume 0.70. |
| Distant metastasis (7 events) | Published network 0.89 on released images, 3D CNN 0.78, CNN + CT-FM 0.89, clinical + volume 0.88, N category + volume 0.88. All intervals are wide. |
| What carries the DM signal? | It depends on the nodal masks, but the mechanism is unidentified. The whole-disease 3D CNN beats the primary-only one (0.78 vs 0.61), a masks-only network reaches 0.87, occluding the nodes drops the CNN to 0.54, and swapping nodal masks between patients drops it to 0.64 within the same N category and 0.52 across all patients. |
| Calibration | All models, including the clinical one, under-estimate LR and OS risk in HN1. Recalibration is needed. |

**Take-home message:** image-based outcome models should be compared with **clinical and volume baselines**, and
their **test images should be checked against their training images**.

## Study overview

![Study overview](figures/method_paper/P2_overview.png)

*Fig. 1. Models were developed on the Canadian Head-Neck-PET-CT cohort and tested on the Dutch HN1 cohort. The
planning CT and GTV contours were prepared as inputs for each model, the released test images of the published
network were audited against its training images, and every model was evaluated by internal five-fold
cross-validation and in the external cohort for three endpoints.*

## The combined model

![Combined model architecture](figures/method_paper/P2_model.png)

*Fig. 2. A 3D CNN on the CT with primary and nodal GTV masks gives one score per patient (15 networks: 5 folds × 3
seeds). A frozen CT foundation model encodes the CT around the whole tumour into 512 features, reduced to 8
principal components. Sixteen coded clinical variables are added, and an L2-regularised logistic regression combines
the three branches. The figure's vector source is [`code/fig2_architecture.svg`](code/fig2_architecture.svg).*

## Data and endpoints

| Collection | Role | Patients (processed) | Source |
|---|---|---|---|
| Head-Neck-PET-CT (HGJ, CHUS, HMR, CHUM; Canada) | development | 294 | https://doi.org/10.7937/K9/TCIA.2017.8oje5q00 |
| HN1 (MAASTRO Clinic; the Netherlands) | external test | 137 | https://doi.org/10.7937/tcia.2019.8kap372n |
| Code, preprocessed images and weights of Mateus et al. | published model | – | https://github.com/MaastrichtU-CDS/hn_cnn |

Patient selection, endpoint definitions, binary labels, the cohort split and the five cross-validation folds follow
Mateus et al. and are stored in [`splits/`](splits). Patients censored before the horizon are excluded from the
binary analyses but kept in the time-to-event analyses. Of 435 patients, 431 had CT and contours that could be
processed.

| Endpoint | Development: events / evaluable | HN1: events / evaluable |
|---|---|---|
| DM, 2 years | 27 / 276 | **7 / 109** |
| LR, 2 years | 30 / 276 | 30 / 121 |
| OS (death), 4 years | 44 / 164 | 45 / 135 |

**No patient images are stored in this repository.** Only derived, de-identified result tables are included, and
they refer to the public TCIA patient identifiers. Download the data from TCIA and place it as follows (paths can be
overridden with `HNC_DATA_DIR`, `HNC_HNPET_DIR` and `HNC_MAASTRO_DIR`):

```
data/Head-Neck-PET-CT/Images/<patient>/...             DICOM CT + RTSTRUCT
data/Head-Neck-PET-CT/INFOclinical_HN_Version2_30may2018.xlsx
data/Head-Neck-PET-CT/gtv_primary_rois.csv             primary-GTV structure names (included in this repo)
data/MAASTRO/Images/<patient>/...                      DICOM CT + RTSTRUCT
data/MAASTRO/clinical_data.csv
external/hn_cnn/                                       git clone https://github.com/MaastrichtU-CDS/hn_cnn
```

[`results/patient_manifest.csv`](results/patient_manifest.csv) lists, for every patient, the cohort, the centre,
the primary and nodal structures used, endpoint inclusion, labels and cross-validation fold.

## Methods in detail

### Image preparation
- CT and RTSTRUCT are read with pydicom and SimpleITK. Contours are rasterised on the CT grid, and CT and masks are
  resampled to **1 mm isotropic** voxels. Scanners were not harmonised further.
- Each GTV is assigned to **primary** or **nodal** tumour from its structure name:
  - **Head-Neck-PET-CT:** primary names come from `gtv_primary_rois.csv`, and nodal names from the collection's
    clinical data;
  - **HN1:** GTV-1 is the primary, and GTV-2 onwards are nodal.
- The **whole gross disease** is the union of all GTVs. Where nodes were not contoured separately, the nodal mask is
  empty.
- The `hncdata/` package handles DICOM loading, contour rasterisation, primary/nodal assignment and endpoint
  labels.

### Audit of the published network's inputs
The released images of Mateus et al. are 180 × 180, 8-bit images of the largest axial tumour slice. We tested
whether they show the primary tumour only, as in training, or primary plus nodes, in four ways:

1. **Volumes:** the tumour volumes released with the images, compared with our primary and whole-disease volumes.
2. **Dice:** each released image compared with slices rebuilt from the primary GTV and from all GTVs, in patients in
   whom nodes change the largest cross-section by more than 10%.
3. **Erasure:** nodal pixels erased from the released HN1 images and the published network re-applied, with an
   area-matched erasure from the primary-tumour edge as control. This needs no reconstruction.
4. **Rebuild:** HN1 slices rebuilt with our reimplementation of the released preprocessing code. It reproduces the
   released Canadian images (median Dice 0.95) and, on all GTVs, the released HN1 images (median Dice 0.92).

### Three-dimensional CNN
| Item | Setting |
|---|---|
| Input | 96 × 96 × 96 crop at 2 mm (192 mm field of view) centred on the whole gross disease |
| Channels | CT windowed to −50…300 HU; primary GTV mask; nodal GTV mask |
| Architecture | 4 × [3×3×3 conv → batch norm → leaky ReLU → max-pool], filters 16/32/32/64 → global average pooling → FC 32 (dropout 0.3) → 1 output (`train.CNN3D`) |
| Loss / optimiser | class-weighted binary cross-entropy; AdamW, lr 1e-3, weight decay 1e-4; batch size 16; mixed precision |
| Augmentation | random flips and shifts |
| Schedule | **fixed 80 epochs, final weights kept** (the held-out fold is never used for model selection) |
| Ensembling | 5 folds × 3 seeds = **15 networks per endpoint**; out-of-fold scores for development, fold-averaged scores for HN1 |

### Foundation-model features
- **CT-FM** is a 3D SegResNet encoder pre-trained without labels on about 148,000 CTs from the NCI Imaging Data
  Commons. It is used **frozen**.
- Input: a 160³ crop at 1 mm centred on the whole gross disease, giving **512 features**, reduced to **8 principal
  components** fitted on the training patients only.
- The archive also hosts both collections used here, so overlap with pre-training (without outcome labels) cannot be
  excluded.

### Clinical variables and fusion
- **16 coded variables:** age, sex, T category, N category, HPV status (positive / negative / unknown),
  oropharyngeal and laryngeal subsite, and concurrent chemotherapy.
- **Combined model:** CNN score + 8 CT-FM components + 16 clinical variables, fitted by L2-regularised logistic
  regression with the strength chosen by inner 5-fold cross-validation (`fusion_model.py`).
- **Comparators fitted in the same way:** clinical; clinical + volume; 3D CNN; CT-FM; CNN + CT-FM; clinical + CNN;
  combined + volume.

### Ablations
All ablations use the same folds, seeds and schedule:
- **2D, primary slice:** the published design retrained in our pipeline;
- **2D, all-GTV slice:** the same field of view, so this pair isolates nodal content;
- **3D, primary only** (64³): its smaller field of view also differs from the whole-disease network;
- **3D, masks only** (no CT): tests whether the CT adds to shape and extent.

The published network is evaluated with its released weights on its released HN1 images and on rebuilt slices.

### Statistics
- **Internal performance:** 5-fold cross-validation, with PCA and regularisation refitted within folds.
  **External performance:** fit on the whole development cohort, then apply to HN1.
- **Discrimination:** AUC with 95% CIs from 4,000 bootstrap resamples; paired bootstrap differences; DeLong
  intervals as a check.
- **Multiple comparisons:** Holm adjustment over the **six primary comparisons**: the combined model against (a) the
  published network and (b) clinical + volume, for each of the three endpoints. All other comparisons are
  descriptive.
- **Equivalence:** a margin of ±0.05 AUC, tested with 90% paired intervals.
- **Further checks:** Harrell's C-index with censored patients kept; penalised Cox models; a competing-risk
  definition; calibration intercept and slope; decision-curve analysis; Kaplan–Meier curves by tertile
  (descriptive); occlusion of the trained networks; leave-one-centre-out validation; node-positive subgroup;
  nodal-stage and clinical-baseline variants.

## External results

External AUC on HN1 (95% CI) and internal cross-validated AUC. DM has 7 events in 109 patients, LR 30 in 121 and OS
45 in 135. Source: [`results/fusion_results.csv`](results/fusion_results.csv).

| Model | DM (external) | LR (external) | OS (external) | Internal CV (DM / LR / OS) |
|---|---|---|---|---|
| Published CNN (Mateus et al.), released images | 0.89 (0.79–0.97) | 0.45 (0.33–0.57) | 0.67 (0.57–0.76) | – |
| Clinical | 0.83 (0.73–0.92) | 0.69 (0.59–0.79) | 0.64 (0.53–0.74) | 0.68 / 0.68 / 0.70 |
| **Clinical + volume** | **0.88 (0.77–0.96)** | **0.70 (0.59–0.80)** | **0.70 (0.59–0.79)** | 0.69 / 0.70 / 0.67 |
| 2D CNN, primary slice (retrained) | 0.65 (0.39–0.89) | 0.38 (0.27–0.50) | 0.67 (0.56–0.76) | 0.72 / 0.49 / 0.62 |
| 2D CNN, all GTVs | 0.77 (0.59–0.93) | 0.59 (0.46–0.72) | 0.70 (0.60–0.79) | 0.69 / 0.42 / 0.68 |
| 3D CNN, primary only | 0.61 (0.37–0.85) | 0.67 (0.55–0.78) | 0.63 (0.53–0.73) | 0.70 / 0.72 / 0.62 |
| 3D CNN, masks only | 0.87 (0.75–0.96) | 0.45 (0.33–0.58) | 0.72 (0.62–0.81) | 0.71 / 0.50 / 0.66 |
| 3D CNN (whole disease) | 0.78 (0.63–0.93) | 0.60 (0.48–0.72) | 0.71 (0.61–0.80) | 0.78 / 0.71 / 0.64 |
| CT-FM | 0.87 (0.78–0.94) | 0.59 (0.47–0.72) | 0.63 (0.52–0.73) | 0.65 / 0.56 / 0.63 |
| 3D CNN + CT-FM | 0.89 (0.80–0.96) | 0.63 (0.50–0.75) | 0.69 (0.58–0.78) | 0.70 / 0.68 / 0.64 |
| Clinical + 3D CNN | 0.75 (0.54–0.94) | 0.66 (0.56–0.76) | 0.65 (0.54–0.75) | 0.75 / 0.72 / 0.70 |
| Combined (3D CNN + CT-FM + clinical) | 0.82 (0.68–0.95) | 0.69 (0.58–0.79) | 0.67 (0.56–0.77) | 0.75 / 0.69 / 0.66 |
| Combined + volume | 0.85 (0.71–0.96) | 0.71 (0.60–0.82) | 0.71 (0.60–0.81) | 0.76 / 0.69 / 0.66 |

Holm-adjusted P values of the combined model:
- **against the published network:** 0.94 (DM), 0.053 (LR) and 1.00 (OS);
- **against clinical + volume:** 0.28, 1.00 and 1.00.

Equivalence (within ±0.05) with clinical + volume is shown only for clinical variables alone for LR, and for the
combined model + volume for OS.

## Additional candidate methods (protocol v2)

Five further methods were compared under [`PROTOCOL_v2.md`](PROTOCOL_v2.md), committed before any of them was trained
but after the first HN1 results were known. The final model of each endpoint was chosen on development data only and
frozen (commit `4c7fb19`) before HN1 was scored once (commit `116ae47`). AUCs:

| Candidate (+ clinical + volume) | DM: internal / HN1 | LR: internal / HN1 | OS: internal / HN1 |
|---|---|---|---|
| Clinical + volume | 0.69 / 0.88 | 0.70 / 0.70 | 0.67 / 0.70 |
| Multi-task 3D CNN | 0.75 / 0.83 **(final)** | 0.72 / 0.72 **(final)** | 0.68 / 0.72 |
| 3D ResNet-18 | 0.66 / 0.86 | 0.71 / 0.72 | 0.68 / 0.66 **(final)** |
| Fine-tuned CT-FM | 0.69 / 0.87 | 0.68 / 0.77 | 0.68 / 0.69 |
| Radiomics | 0.73 / 0.82 | 0.62 / 0.71 | 0.65 / 0.73 |
| Radiomics, ComBat-harmonised | 0.69 / 0.82 | 0.56 / 0.68 | 0.65 / 0.68 |
| **Final model vs clinical + volume, HN1 (95% CI; Holm P)** | −0.05 (−0.12 to +0.02; 0.263) | +0.02 (−0.02 to +0.06; 0.353) | −0.03 (−0.06 to −0.01; 0.005) |

**Reading:** no final model improved on clinical + volume. DM and LR are inconclusive, and for OS the ResNet-18 made the
prediction worse. The best HN1 candidate was never the one chosen in development, so single high HN1 values (for example
fine-tuned CT-FM for LR) are descriptive only.

## Repository structure

```
code/                 all analysis scripts (see the pipeline table below)
  fig2_architecture.svg   vector source of Fig. 2
hncdata/              data package: DICOM loading, contour rasterisation, primary/nodal assignment, endpoint labels
data/                 gtv_primary_rois.csv (structure-name table); place TCIA data here
splits/               cohort membership and 5-fold CV splits per endpoint (from Mateus et al.)
weights/              trained networks (final epoch of 80): 45 whole-disease 3D CNNs, leave-one-centre-out and ablation networks
results/              every derived result table (CSV) and per-patient predictions (preds.tar.gz)
figures/              figures; figures/method_paper/ holds the manuscript figures (P2_*.png)
manuscript/           manuscript source (manuscript.txt), build scripts, Word/PDF, Online Resource 1, cover letter,
                      submission-ready figures (figures/Fig1–Fig9.png)
review_rounds/        Round_01–Round_11.pdf: internal peer-review rounds with responses; Round_12–13: self-review of protocol v2
run_pipeline.sh       runs every step in order
requirements.txt, environment.yml
```

## Installation

```bash
conda create -n hnc3d python=3.10 && conda activate hnc3d
# install PyTorch matching your CUDA first (the study used torch 2.3.1 + CUDA 11.8)
pip install -r requirements.txt               # or: conda env create -f environment.yml
pip install --no-deps lighter-zoo==0.1.3      # CT-FM feature extractor
```

Network training and CT-FM features need a CUDA GPU. Each 2D run takes about 12 s and each 3D run about 2 min on
one GPU. `cairosvg` is only needed to render Fig. 2 from its SVG source.

## Reproducing the study

**Everything:** `bash run_pipeline.sh` from the repository root. It changes into `code/`, and every step reads and writes `work/`.

**Fusion results from the released weights only** (no retraining), once steps 1–3 have produced the inputs:

```bash
cd code
python fusion_model.py        # combined and comparison models -> work/fusion_results.csv
python occlusion_fixed.py     # occlusion of the 15 networks per endpoint
python fusion_figures.py      # ROC, forest, calibration/DCA and Kaplan–Meier figures
python fig_diagrams.py        # Figs. 1 and 2
```

| Step | Script(s) | What it does / output |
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
| 12 | `extent_analysis.py`, `extent_robust.py`, `lr_dissect.py`, `final_checks.py` | extent, LR analysis, paired comparisons, leave-one-centre-out, multiplicity |
| 13–14 | `revision_checks.py`, `revision_checks2.py` | rebuild validation, minimum detectable difference, geometric measures, MIL diagnostics, shape-based audit |
| 15 | `matrix2x2.py`, `matrix_analysis.py` | train × test tumour-definition matrix with retrained networks |
| 16 | `released_interventions.py` | nodes erased from released images, area-matched control, placebo, paired edits |
| 17 | `rebuild_faithful.py` | rebuild of the released images following the released preprocessing code |
| 18 | `oof_edits.py` | controlled edits on held-out folds and HN1 |
| 19 | `released_interventions2.py` | erasure margins, matched controls, placebo by centre, interaction tests, audit sweep and null, C-index |
| 20a | `train_fixed_epoch.sh` | fixed 80-epoch 3D CNN and ablations, 3 seeds |
| 20b | `fusion_model.py` | CT-FM + clinical fusion and all comparison models, Holm adjustment |
| 20c | `occlusion_fixed.py`, `cox_sensitivity.py` | occlusion; penalised Cox sensitivity |
| 20d | `round3_checks.py` … `round11_checks.py`, `round5_loco.py` | review checks: matched contrasts, seed/fold variance, baselines, time-dependent AUC, competing risk, leave-one-centre-out, node-positive subgroup, beyond-volume tests, DeLong, nodal-stage baselines, clinical variants, initial-vs-final protocol, equivalence, AUC count, nodal-mask swap, random-location erasure |
| 20e | `acquisition_params.py` | scanner and slice-thickness table |
| 20f | `fusion_figures.py`, `fig_architecture.py`, `fig_diagrams.py` | manuscript figures (`figures/method_paper/`) |
| 21 | `v2_radiomics.py`, `v2_radmodel.py`, `v2_queue.py` (`v2_train.py`) | protocol v2: radiomics models; 171 network runs |
| 22 | `v2_select.py`, then `v2_final_eval.py` | protocol v2: frozen selection on development data; HN1 test, run once |
| 23 | `v2_figure.py`, `v2_check_text.py` | protocol v2: figure; check of every v2 number in the manuscript |
| – | `figures.py`, `ms_figures.py`, `ms_figures2.py` | figures of the audit analyses (`figures/`) |

## Result files

`results/` contains every derived table reported in the paper and Online Resource 1:

| Files | Content |
|---|---|
| `fusion_results.csv`, `fusion_scores.csv`, `fusion_oof.csv`, `fusion_km.csv` | main internal/external results, per-patient scores, out-of-fold predictions, risk groups |
| `fusion_results_initial.csv`, `r10_initial_vs_final.csv` | results of the initial training protocol against the final one |
| `fusion_ablation_contrasts.csv`, `r3_*.csv`, `r5_training_*.csv` | ablation contrasts, seed/fold variance, training-inclusive intervals |
| `published_*.csv`, `png_audit.csv`, `mateus_mask_audit.csv`, `rev_audit_shape.csv`, `rev_rebuild_*.csv`, `rf_*.csv`, `ri_*.csv`, `ri2_*.csv`, `r9_rebuilt_ci.csv` | audit of the released images and probes of the published network |
| `occlusion_fixed.csv`, `occlusion3d.csv` | occlusion |
| `r4_*.csv`, `r7_*.csv`, `r9_*.csv` | volume, nodal-stage and clinical baselines, CT-FM vs volume, cohort separability, node-positive subgroup |
| `cox_sensitivity.csv`, `r4_td_auc.csv`, `r5_competing.csv`, `r5_censoring.csv` | time-to-event, time-dependent AUC, competing-risk and censoring checks |
| `r5_loco.csv`, `final_*.csv` | leave-one-centre-out, paired comparisons, multiplicity |
| `r11_mask_swap.csv`, `r11_random_erasure.csv` | nodal-mask swap within and across N categories; random-location erasure control |
| `r5_mdd.csv`, `rev_mdd.csv`, `r5_epv.csv`, `r8_delong.csv`, `r10_equivalence.csv`, `r10_auc_count.csv` | detectable differences, events per variable, DeLong intervals, equivalence tests, number of AUCs computed |
| `results.csv`, `matrix2x2_*.csv`, `oof_edits.csv`, `extent_models.csv`, `geometry*.csv` | model families of the audit analyses, train × test matrix, held-out edits, geometry |
| `patient_manifest.csv`, `label_mapping_summary.csv`, `acquisition.csv`, `table.csv` | per-patient manifest, structure names by centre, acquisition parameters, analysis table |
| `preds.tar.gz` | per-patient predictions of every network run of the main analyses |
| `v2_selection*`, `v2_hn1_frozen.csv`, `v2_final_*.csv` | protocol v2: selection, frozen HN1 predictions, HN1 results |
| `v2_preds.tar.gz` | per-patient predictions of the 171 protocol v2 network runs (their weights were not stored) |

**Trained weights.** `weights/m6_whole_ctx__{DM,LR,OS}__cv{1-5}__s{1-3}__bce__last.pt` are the 45 whole-disease 3D
CNNs (`train.CNN3D(3)`). The `...__loco{1-4}__s{1-3}__...` files are the leave-one-centre-out networks. The
`c_mask3d` (masks only), `m5_prim_ctx` (3D, primary only), `m2_masked` (2D, primary slice) and `m2u_masked` (2D,
all-GTV slice) files are the ablation networks.

## Manuscript

`manuscript/` holds the paper in its submission format:

| File | Content |
|---|---|
| `manuscript.txt` | single source of the text, with citations as `[@key]` |
| `build.py` | builds `Manuscript.docx/.pdf`, `Online_Resource_1.pdf` and the numbered figures |
| `refs.py`, `tables_method.py`, `supp_method.py` | references, main tables, and supplementary tables and notes |
| `Cover_Letter.pdf/.docx`, `Novel_Scientific_Points.txt` | submission documents |
| `figures/Fig1–Fig9.png` | submission-ready figures |

Rebuild with `cd manuscript && python build.py`. This needs LibreOffice for the PDF.

`manuscript/latex/` holds a LaTeX version of the paper ("Does deep learning on planning CT improve outcome prediction in head and neck cancer?"), with four tables and nine figures, including a new figure of the planning CT with the primary and nodal GTVs next to the image the published network was given (`code/fig_ct_cases.py`):

| File | Content |
|---|---|
| `main.tex` | the paper |
| `references.tex`, `make_refs.py` | numbered reference list, generated from `../refs.py` in order of citation |
| `figures/` | figures used by `main.tex` |
| `main.pdf` | compiled PDF |

Compile with `cd manuscript/latex && python make_refs.py && tectonic main.tex` (or `xelatex main.tex`; `pdflatex` also works).

Reporting follows **TRIPOD+AI** and **CLAIM 2024** (checklist in Online Resource 1, Note S1).

## Analysis history and how to read the results

- No analysis was pre-registered; only the additional candidates followed a protocol fixed before training. **HN1 results were reported from the first version of the study.** The fixed-epoch
  protocol, the primary-only network, the six primary comparisons and all ablations were specified afterwards.
  Online Resource 1, Tables S17–S18 list when each analysis was added, with commits.
- The change from best-validation-epoch selection with one seed to fixed 80 epochs with three seeds **lowered** the
  CNN's results (HN1 DM 0.85 → 0.78, LR 0.66 → 0.60, OS 0.74 → 0.71). It therefore did not favour the proposed
  model.
- The result files contain **more than 3,600 AUC values**. No comparison is confirmatory, and **all results are
  exploratory**.
- `review_rounds/` holds eleven rounds of internal review (three independent reviewers per round), with the response
  and changes for each round.

## Limitations

- **One external cohort, with only 7 DM events.** DM estimates are imprecise, and the smallest differences
  detectable with 80% power were 0.13–0.35.
- **Nodal contouring differed between centres.** In HN1 a separate nodal contour is close to an indicator of nodal
  stage, so our networks face a smaller version of the train–test difference we describe.
- **Clinical data were incomplete or shifted.** HPV status was unknown in 34–95% of development patients by
  centre, and chemotherapy was more frequent in development than in HN1.
- **One configuration per network.** No network was tuned, including the protocol v2 candidates; only the last stage
  of CT-FM was fine-tuned.
- **Structure-name assignment** of primary and nodal GTVs was not independently verified.
- **No harmonisation.** Scanners and slice thickness differ between cohorts and were not harmonised beyond
  resampling.
- **The audit depends on a reimplementation.** It uses our reimplementation of the released preprocessing, and
  confirmation from the original authors was not obtained.

## Licence, data terms and acknowledgements

- **Code:** MIT licence (see `LICENSE`).
- **Data:** subject to the licences of The Cancer Imaging Archive collections (Head-Neck-PET-CT, HN1) and of the
  released Mateus et al. repository.
- **Acknowledgements:** thanks to the investigators who made Head-Neck-PET-CT and HN1 public through TCIA, the
  developers of CT-FM, and Mateus et al. for releasing their code, images and weights.
- **AI use:** a large language model (Claude, Anthropic) helped write analysis code and draft text, and
  ran the protocol v2 scripts as an agent under a plan approved by the author. Gemini
  (Google) drafted the vector source of Fig. 2. All code, results and text were checked by the author.

If you use this code, please cite the accompanying article (reference to be added on publication).
