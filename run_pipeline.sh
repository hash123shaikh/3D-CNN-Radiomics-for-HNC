#!/bin/bash
# Full pipeline, in order. Each step reads and writes ./work. GPU steps: run_all.sh, fm_features.py, occlusion3d.py.
set -e
cd "$(dirname "$0")/code"
python prep3d.py --n_jobs 8            # 1   raw DICOM -> 1 mm CT + primary/nodal label map (work/vol)
python build_table.py                  # 2   endpoints, clinical variables, Mateus splits (work/table.csv)
python inputs.py --n_jobs 12           # 3   2D/3D/bag model inputs + geometry.csv
python inputs_union2d.py               # 3b  largest slice of all GTVs
bash run_all.sh                        # 4   train all networks (work/preds)
python baselines.py                    # 5   volume, geometry and clinical baselines
python fm_features.py ctfm             # 7   CT-FM embeddings
python fm_features.py dino             # 7   DINOv2 embeddings
python fm_models.py                    # 8   foundation-model probes
python evaluate.py                     # 6   external evaluation -> work/results.csv
python geometry2.py                    # 9   convention-independent geometry of all GTVs
python audit_released.py               # 9b  area/volume audit of the released preprocessed data
python extent_analysis.py              #     extent models, risk groups, decision curves
python extent_robust.py
python lr_dissect.py                   #     locoregional recurrence dissection
python published_cnn.py                # 10  probes of the published CNN (needs external/hn_cnn)
python published_nodes.py              #     published CNN on rebuilt HN1 slices
python published_explain.py
python occlusion3d.py                  # 11  occlusion of the 3D whole-disease network
python final_checks.py                 # 12  paired comparison, leave-one-centre-out, multiplicity
python revision_checks.py              # 13  rebuild validation, minimum detectable difference, all geometry, MIL
python revision_checks2.py             # 14  shape-based audit of the released images
python released_interventions.py       # 16  edits of the released images, placebo in Canada, the seven events
python matrix2x2.py                    # 15  train x test tumour-definition matrix (GPU)
python matrix_analysis.py
python rebuild_faithful.py             # 17  faithful rebuild with the released preprocessing code; validation and contrast
python oof_edits.py                    # 18  controlled edits on held-out folds (GPU)
python released_interventions2.py      # 19  erasure margins, tip/area controls, placebo by centre, interaction, audit sweep, C-index
bash train_fixed_epoch.sh              # 20a fixed-epoch 3D/2D networks, 3 seeds (GPU)
python fusion_model.py                 # 20  proposed model: 3D CNN + CT-FM + clinical fusion; comparators, ablations, Holm
python occlusion_fixed.py              # 20b occlusion with the same 15 networks per endpoint (GPU)
python cox_sensitivity.py             # 20c time-to-event sensitivity analysis (penalised Cox, C-index)
python round3_checks.py              # 20d seed/fold variability, matched-input contrast, crop truncation, nodal-contour subgroups
python round4_checks.py              # 20e simple baselines, CT-FM sensitivity, time-dependent AUC, leave-events-out
python acquisition_params.py          # 20f CT acquisition parameters by centre (DICOM headers)
python round5_checks.py             # 20g training-inclusive CIs, censoring, competing risk, events per variable
python round5_loco.py               # 20h leave-one-centre-out validation (needs the loco networks from train_fixed_epoch.sh)
python round7_checks.py             # 20i node-positive subgroup, information beyond volume, cohort separability, development exclusions
python round8_checks.py             # 20j per-patient manifest (structures, inclusion, folds) and DeLong intervals
python round9_checks.py             # 20k nodal-stage and nodal-contour baselines, clinical baseline variants, rebuilt-slice intervals
python round10_checks.py            # 20l initial vs final HN1 AUCs, equivalence intervals (margin 0.05), AUC count
python round11_checks.py             # 20n nodal-mask swap (3D and masks-only CNN), random-location erasure control
python fig_diagrams.py              # 20m study-overview and combined-model diagrams (Figs. 1 and 2; Fig. 2 rendered from fig2_architecture.svg, needs cairosvg)
python fusion_figures.py; python fig_architecture.py
python figures.py; python ms_figures.py; python ms_figures2.py
