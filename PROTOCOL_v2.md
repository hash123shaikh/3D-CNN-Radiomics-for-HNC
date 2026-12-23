# Protocol v2: four additional methods (locked before any run)

Written and committed before any v2 model was trained. All settings below are fixed; none is tuned on HN1.
Cohorts, endpoints, binary labels, Mateus CV folds and the HN1 patient selection are unchanged from v1.

## Sealing of HN1
- Training and selection scripts (`v2_train.py`, `v2_radiomics.py`, `v2_select.py`) never read HN1 outcomes.
  They save HN1 predictions but print and store no HN1 metric.
- HN1 outcomes are read only by `v2_final_eval.py`, run once, after `work/v2/selection.json` (the frozen choice of
  final model per endpoint) has been written and committed.
- Every candidate's HN1 result is reported, whatever it shows.

## Candidates
All CNN candidates: 5 Mateus CV folds x seeds 1, 2, 3, fixed number of epochs, final epoch kept (no validation-based
selection), predictions in the v1 format (`work/preds/<variant>__<task>__cv<k>__s<seed>__bce__last.csv`).

| ID | Variant name | Method | Fixed settings |
|---|---|---|---|
| C1 | `v2mt` | Multi-task 3D CNN: v1 3D CNN on the whole-disease input (`m6_whole_ctx`), three BCE heads (DM, LR, OS) on one shared encoder. Loss = sum over endpoints of class-weighted BCE, each masked to patients included for that endpoint. For task t, fold k: every patient in fold k of task t is excluded from training for all heads. | 80 epochs, AdamW lr 1e-3, wd 1e-4, batch 16, v1 augmentation |
| C2 | `v2res` | MONAI 3D ResNet-18 (33 M parameters, random init) on `m6_whole_ctx`, single task, heavy augmentation: flips, random rotation +-15 deg about each axis, scaling 0.85-1.15, translation +-8 voxels, CT intensity scale 0.9-1.1 and shift +-0.05, Gaussian noise sd 0.02 | 80 epochs, AdamW lr 3e-4, wd 1e-2, batch 8, cosine schedule |
| C3 | `v2ctfm` | Fine-tuned CT-FM (SegResEncoder, `project-lighter/ct_fm_feature_extractor`): 1 mm CT 128^3 crop around the whole-disease centroid, HU [-1024, 2048] -> [0, 1]. Stages 0-3 frozen, stage 4 fine-tuned. Head: concatenation of global and whole-disease-mask average pooling of stage 4 (1024-d) -> dropout 0.3 -> linear. Augmentation: flips, translation +-8 voxels. | 30 epochs, AdamW lr 1e-5 (stage 4) and 1e-3 (head), wd 1e-2, batch 4 |
| C4 | `v2rad` | PyRadiomics 3.x on the 1 mm CT: shape, first-order, GLCM, GLRLM, GLSZM, GLDM, NGTDM of the original image and LoG (sigma 1 and 3 mm), bin width 25 HU, for the primary GTV and the whole-disease GTV. Model: elastic-net logistic regression on standardised radiomics + clinical + log volume, C in {0.01, 0.03, 0.1, 0.3, 1} and l1_ratio in {0.2, 0.5, 0.8} chosen by inner 5-fold CV (AUC). | as stated |
| C5 | `v2radc` | C4 with ComBat harmonisation (neuroCombat, parametric) of the radiomic features by centre (HGJ, CHUS, HMR, CHUM, MAASTRO), fitted on the features of all patients without outcomes. | as stated |

C1-C3 enter the endpoint model exactly as the v1 CNN does in `fusion_model.py` (out-of-fold z-scored score, mean
over seeds), stacked with clinical variables + log whole-disease volume by L2 logistic regression (C by inner CV).
So every candidate is "image information + clinical + volume", compared with "clinical + volume".

## Development evaluation (selection)
- Score: out-of-fold AUC over the 5 Mateus folds on the Canadian cohort (binary labels), per endpoint.
- Leave-one-centre-out AUC (4 Canadian centres, CNN seed 1) is reported for information and not used for selection.

## Pre-specified final model and primary comparison
- For each endpoint, the final model is the candidate (C1-C5, each with clinical + volume) with the highest
  development CV AUC; ties (difference < 0.005) go to the candidate with fewer parameters (C4 < C5 < C1 < C3 < C2).
  The choice is made even if no candidate beats clinical + volume in development.
- Primary comparison, per endpoint: final model vs clinical + volume on HN1, paired bootstrap (4,000 resamples)
  AUC difference with 95% CI and two-sided P, Holm-adjusted over the 3 endpoints. Equivalence margin +-0.05:
  CI inside +-0.05 = equivalent; CI excluding 0 = different; otherwise inconclusive.
- Secondary: HN1 AUC of every candidate, C-index, calibration intercept and slope, Brier score.
- All analyses remain exploratory: HN1 has been used in v1, and DM has 7 HN1 events.
