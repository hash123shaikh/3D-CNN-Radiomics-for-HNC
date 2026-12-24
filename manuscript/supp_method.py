import json
"""Supplementary Information of the method paper: detailed results and TRIPOD+AI / CLAIM 2024 checklists."""
from pathlib import Path
import pandas as pd
from tables_method import ORDER, NAME
import v2_tables as V2T

W = Path(__file__).resolve().parents[1] / 'work'
f2 = lambda x: f'{x:.2f}'; f3 = lambda x: f'{x:.3f}'


def extra_refs():
    return []


def calib_table():
    R = pd.read_csv(W / 'fusion_results.csv')
    rows = [['Endpoint', 'Model', 'External AUC (95% CI)', 'Brier score', 'Calibration intercept', 'Calibration slope', 'Mean predicted risk', 'Observed risk', 'Events / n']]
    for t in ['DM', 'LR', 'OS']:
        for m in ORDER[1:]:
            x = R[(R.task == t) & (R.model == m)].iloc[0]
            rows.append([t, NAME.get(m, m), f'{x.external_auc:.3f} ({x.lo:.2f}–{x.hi:.2f})', f3(x.brier), f2(x.calib_intercept), f2(x.calib_slope), f3(x.mean_pred), f3(x.observed), f'{int(x.events)} / {int(x.n)}'])
    return rows


def cindex_table():
    R = pd.read_csv(W / 'fusion_results.csv')
    rows = [['Model', 'DM', 'LR', 'OS']]
    for m in ORDER:
        rows.append([NAME.get(m, m)] + [f3(R[(R.task == t) & (R.model == m)].external_cindex.iloc[0]) for t in ['DM', 'LR', 'OS']])
    return rows


def ablation_table():
    A = pd.read_csv(W / 'fusion_ablation_contrasts.csv')
    rows = [['Endpoint', 'Model', 'Compared with', 'Difference in AUC (95% CI)', 'P']]
    for _, r in A.iterrows():
        rows.append([r.task, NAME.get(r.model, r.model), NAME.get(r.versus, r.versus), f'{r.d:+.2f} ({r.lo:+.2f} to {r.hi:+.2f})', f'{r.p:.2g}'])
    return rows


def cox_table():
    C = pd.read_csv(W / 'cox_sensitivity.csv')
    rows = [['Endpoint', 'Model', 'C-index (95% CI)', 'Difference vs clinical + volume (95% CI)', 'Events / n']]
    for _, r in C.iterrows():
        rows.append([r.task, NAME.get(r.model, r.model), f'{r.cindex:.2f} ({r.lo:.2f}–{r.hi:.2f})',
                     '–' if r.model == 'Clinical + volume' else f'{r.d_vs_clinvol:+.2f} ({r.d_lo:+.2f} to {r.d_hi:+.2f})', f'{int(r.events)} / {int(r.n)}'])
    return rows


def robust_table():
    V = pd.read_csv(W / 'r3_seed_fold.csv'); M = pd.read_csv(W / 'r3_matched_contrast.csv'); N = pd.read_csv(W / 'r3_nodal_subgroup.csv')
    rows = [['Endpoint', 'Analysis', 'Value']]
    for t in ['DM', 'LR', 'OS']:
        for k, lab in [('seed', 'Seeds (five-fold ensemble each): AUC range'), ('fold', 'Folds (three-seed ensemble each): AUC range')]:
            v = V[(V.task == t) & V.unit.str.startswith(k)].auc
            rows.append([t, lab, f'{v.min():.2f}–{v.max():.2f} (mean {v.mean():.2f})'])
        m = M[M.task == t].iloc[0]
        rows.append([t, '3D CNN minus published network on matched input', f'{m.auc_3d:.2f} vs {m.auc_matched_published:.2f}; {m.d:+.2f} ({m.lo:+.2f} to {m.hi:+.2f})'])
        for _, r in N[N.task == t].iterrows():
            g = 'with' if r.separate_nodal_gtv else 'without'
            a = 'n/a (no events)' if pd.isna(r.auc_3d) else f'3D CNN {r.auc_3d:.2f}; clinical + volume {r.auc_clinvol:.2f}'
            rows.append([t, f'HN1 patients {g} a separate nodal GTV ({int(r.events)} / {int(r.n)})', a])
    return rows


def flow_table():
    T = pd.read_csv(W / 'table.csv', index_col=0); T = T.loc[json.load(open(W / 'inputs' / 'ids.json'))]
    rows = [['Cohort', 'Step', 'Distant metastasis (2 y)', 'Locoregional recurrence (2 y)', 'Overall survival (4 y)']]
    for coh, sel in [('Development (HGJ, CHUS, HMR, CHUM)', T.dataset != 'MAASTRO'), ('External test (HN1)', T.dataset == 'MAASTRO')]:
        D = T[sel]; n = len(D)
        rows.append([coh, 'Patients with processable CT and contours', str(n), str(n), str(n)])
        rows.append(['', 'Excluded from binary analysis (censored before horizon)'] + [str(int(n - D[f'{e}_incl'].sum())) for e in ['DM', 'LR', 'OS']])
        rows.append(['', 'Evaluable for binary analysis'] + [str(int(D[f'{e}_incl'].sum())) for e in ['DM', 'LR', 'OS']])
        rows.append(['', 'Events within horizon'] + [str(int(D.loc[D[f'{e}_incl'].astype(bool), f'{e}_label'].sum())) for e in ['DM', 'LR', 'OS']])
    return rows


def base_table():
    B = pd.read_csv(W / 'r4_baselines.csv')
    rows = [['Endpoint', 'Model', 'External AUC (95% CI)', 'Difference vs clinical + volume (95% CI)']]
    for _, r in B.iterrows():
        rows.append([r.task, r.model, f'{r.external_auc:.2f} ({r.lo:.2f}–{r.hi:.2f})', f'{r.d_vs_clinvol:+.2f} ({r.dc_lo:+.2f} to {r.dc_hi:+.2f})'])
    C = pd.read_csv(W / 'r4_ctfm_volume.csv')
    for _, r in C.iterrows():
        rows.append(['All', f'CT-FM {r.embedding} embedding (8 components): variance of log volume explained', f'R² {r.r2_logvol:.2f} (log nodal volume {r.r2_lognodal:.2f})', '–'])
    return rows


def td_table():
    D = pd.read_csv(W / 'r4_td_auc.csv'); E = pd.read_csv(W / 'r4_dm_leave_events_out.csv')
    rows = [['Endpoint', 'Model', 'Analysis', 'Value']]
    for _, r in D.iterrows():
        rows.append([r.task, NAME.get(r.model, r.model), f'Time-dependent AUC at the horizon, all {int(r.n)} patients ({int(r.events_by_horizon)} events)', f'{r.td_auc:.2f}'])
    for _, r in E.iterrows():
        rows.append(['DM', NAME.get(r.model, r.model), f'AUC range with any {int(r.removed)} event{"s" if r.removed > 1 else ""} removed (full {r.full:.2f})', f'{r["min"]:.2f}–{r["max"]:.2f}'])
    return rows


def acq_table():
    A = pd.read_csv(W / 'acquisition.csv', dtype=str).fillna('')
    rows = [['Centre', 'n', 'Manufacturer (n)', 'Slice thickness, mm (n)', 'Tube voltage, kVp (n)', 'In-plane pixel, mm (median)']]
    def cnt(s, f=lambda x: x):
        v = s.map(lambda x: f(x) if x not in ('', 'None', 'nan') else 'not recorded').value_counts()
        return '; '.join(f'{k} ({n})' for k, n in v.items())
    num = lambda x: f'{float(x):g}'
    for c in ['HGJ', 'CHUS', 'HMR', 'CHUM', 'HN1']:
        D = A[A.centre == c]
        rows.append([c, str(len(D)), cnt(D.manufacturer, lambda x: x.replace('GE MEDICAL SYSTEMS', 'GE').replace('SIEMENS', 'Siemens').replace('CMS, Inc.', 'CMS')),
                     cnt(D.slice_mm, num), cnt(D.kvp, num), f'{pd.to_numeric(D.pixel_mm).median():.2f}'])
    return rows


def r5_table():
    A = pd.read_csv(W / 'r5_training_ci.csv'); Cn = pd.read_csv(W / 'r5_training_contrasts.csv'); CR = pd.read_csv(W / 'r5_competing.csv'); E = pd.read_csv(W / 'r5_censoring.csv')
    rows = [['Endpoint', 'Model or contrast', 'Analysis', 'Value']]
    for _, r in A.iterrows():
        rows.append([r.task, NAME.get(r.model, r.model), 'AUC (95% CI, patients and training seeds resampled)', f'{r.auc:.2f} ({r.lo_patient_and_training:.2f}–{r.hi_patient_and_training:.2f})'])
    for _, r in Cn.iterrows():
        rows.append([r.task, f'{NAME.get(r.model, r.model)} vs {NAME.get(r.versus, r.versus)}', 'Difference (95% CI, patients and training seeds resampled)', f'{r.d:+.2f} ({r.lo:+.2f} to {r.hi:+.2f})'])
    for _, r in E.iterrows():
        rows.append([r.task, 'Patients excluded from the binary analysis', 'n; median follow-up, months; node-positive excluded vs included', f'{int(r.n_excluded)}; {r.median_followup_excluded:.0f}; {r.n_pos_excluded:.0%} vs {r.n_pos_included:.0%}'])
    for _, r in CR.iterrows():
        rows.append([r.task, NAME.get(r.model, r.model), f'AUC with deaths without the event as non-cases ({int(r.events)} / {int(r.n)}), binary AUC in brackets', f'{r.auc:.2f} ({r.lo:.2f}–{r.hi:.2f}) [{r.auc_binary:.2f}]'])
    M = pd.read_csv(W / 'r5_mdd.csv')
    for _, r in M[M.task == 'DM'].iterrows():
        rows.append([r.task, f'{NAME.get(r.model, r.model)} vs {NAME.get(r.versus, r.versus)}', 'Minimal detectable difference, 80% power (2.8 × bootstrap SE)', f'{r.mdd80:.2f}'])
    L = pd.read_csv(W / 'r5_loco.csv')
    for _, r in L.iterrows():
        if r.analysis.startswith('Development'):
            rows.append([r.task, r.model, f'Leave-one-centre-out, development, within-centre AUC over held-out centres ({int(r.events)} / {int(r.n)})', f'{r.auc:.2f} ({r.lo:.2f}–{r.hi:.2f})'])
        elif r.analysis.startswith('Held-out'):
            rows.append([r.task, r.model, f'Leave-one-centre-out, {r.analysis.lower().replace("held-out centre", "held-out centre")} ({int(r.events)} / {int(r.n)})', f'{r.auc:.2f}'])
        else:
            rows.append([r.task, r.model, 'HN1, mean score of the 12 leave-one-centre-out networks', f'{r.auc:.2f}'])
    NP = pd.read_csv(W / 'r7_node_positive.csv')
    for _, r in NP.iterrows():
        rows.append([r.task, NAME.get(r.model, r.model), f'HN1 node-positive patients only ({int(r.events)} / {int(r.n)})', f'{r.auc:.2f} ({r.lo:.2f}–{r.hi:.2f})'])
    BV = pd.read_csv(W / 'r7_beyond_volume.csv')
    for _, r in BV[BV.model != 'Volume'].iterrows():
        rows.append([r.task, f'Log volume + {r.model.split(" + ")[1]} vs log volume', 'HN1 AUC; difference (95% CI)', f'{r.auc:.2f}; {r.d_vs_volume:+.2f} ({r.lo:+.2f} to {r.hi:+.2f})'])
    for _, r in pd.read_csv(W / 'r7_cohort_separability.csv').iterrows():
        rows.append(['—', r.features, 'Cross-validated AUC separating HN1 from development', f'{r.auc_hn1_vs_development:.2f}'])
    DL = pd.read_csv(W / 'r8_delong.csv')
    for _, r in DL[DL.task == 'DM'].iterrows():
        rows.append([r.task, NAME.get(r.model, r.model), '95% CI: DeLong (logit scale) vs percentile bootstrap', f'{r.auc:.2f}: {r.delong_lo:.2f}–{r.delong_hi:.2f} vs {r.boot_lo:.2f}–{r.boot_hi:.2f}'])
    for _, r in pd.read_csv(W / 'r7_excluded_dev.csv').iterrows():
        rows.append([r.task, f'Development patients {r.group.lower()} in the binary analysis', 'n; node-positive; T3–T4; median volume, ml; median age; deaths at any time during follow-up; by centre',
                     f'{int(r.n)}; {r.node_positive:.0%}; {r.t34:.0%}; {r.median_volume_ml:.0f}; {r.median_age:.0f}; {int(r.deaths)}; {r.centres}'])
    for _, r in pd.read_csv(W / 'r9_rebuilt_ci.csv').iterrows():
        rows.append([r.task, f'Published network on rebuilt {"primary-tumour" if r.rebuilt == "primary" else "all-GTV"} slices', 'AUC (95% CI), HN1',
                     f'{r.auc:.2f} ({r.lo:.2f}–{r.hi:.2f})'])
    for _, r in pd.read_csv(W / 'r9_nodal_baselines.csv').iterrows():
        v = f'{r.auc:.2f} ({r.lo:.2f}–{r.hi:.2f})'
        if pd.notna(r.get('d_vs_ncat_vol')): v += f'; vs N category + volume {r.d_vs_ncat_vol:+.2f} ({r.d_lo:+.2f} to {r.d_hi:+.2f})'
        rows.append([r.task, r.model, f'{r.subset} ({int(r.events)} / {int(r.n)}), AUC (95% CI)', v])
    for _, r in pd.read_csv(W / 'r9_dev_stage_baselines.csv').iterrows():
        rows.append([r.task, r.model, 'Development, within centres (single variable, no fitting)', f'{r.within_centre_auc:.2f} ({r.lo:.2f}–{r.hi:.2f})'])
    for _, r in pd.read_csv(W / 'r9_clinical_variants.csv').iterrows():
        rows.append([r.task, r.model, f'HN1 AUC (95% CI); development {int(r.events_dev)} / {int(r.n_dev)}, HN1 {int(r.events_hn1)} / {int(r.n_hn1)}', f'{r.auc:.2f} ({r.lo:.2f}–{r.hi:.2f})'])
    return rows


def r10_table():
    A = pd.read_csv(W / 'r10_initial_vs_final.csv'); B = pd.read_csv(W / 'r10_equivalence.csv')
    rows = [['Endpoint', 'Model', 'Analysis', 'Value']]
    for _, r in A[A.model != 'Published CNN (Mateus et al.)'].iterrows():
        rows.append([r.task, NAME.get(r.model, r.model), 'Internal CV AUC, initial → final; HN1 AUC, initial → final',
                     f'{r.internal_cv_auc_initial:.2f} → {r.internal_cv_auc_final:.2f}; {r.external_auc_initial:.2f} → {r.external_auc_final:.2f}'])
    for _, r in B.iterrows():
        v = f'{r.d:+.2f} ({r.lo90:+.2f} to {r.hi90:+.2f})'
        v += '; equivalent' if r.equivalent else ('; not inferior, equivalence not shown' if r.inferior_excluded else '; inconclusive or inferior')
        rows.append([r.task, f'{NAME.get(r.model, r.model)} vs clinical + volume', 'HN1 AUC difference (90% CI); margin ±0.05', v])
    return rows


def r11_table():
    A = pd.read_csv(W / 'r11_mask_swap.csv'); B = pd.read_csv(W / 'r11_random_erasure.csv')
    NET = {'m6_whole_ctx': 'Three-dimensional CNN', 'c_mask3d': 'Masks-only CNN'}
    INP = {'intact': 'Own nodal mask', 'swap_same_N': 'Nodal mask of a patient with the same N category', 'swap_any': 'Nodal mask of any other patient'}
    rows = [['Endpoint', 'Network or input', 'HN1 AUC (range over 20 repetitions)', 'Difference from intact (95% CI)']]
    for _, r in A.iterrows():
        rng_ = '' if r.input == 'intact' else f' ({r.auc_rep_lo:.2f}–{r.auc_rep_hi:.2f})'
        d = '–' if r.input == 'intact' else f'{r.d_vs_intact:+.2f} ({r.d_lo:+.2f} to {r.d_hi:+.2f})'
        rows.append([r.task, f'{NET[r.network]}: {INP[r.input]}', f'{r.auc:.2f}{rng_}', d])
    for _, r in B.iterrows():
        rng_ = '' if pd.isna(r.auc_rep_lo) else f' ({r.auc_rep_lo:.2f}–{r.auc_rep_hi:.2f})'
        rows.append([r.task, f'Published CNN, released images: {r.input}', f'{r.auc:.2f}{rng_}', f'{r.d:+.2f} ({r.lo:+.2f} to {r.hi:+.2f})'])
    return rows


def history_table():
    rows = [['Revision (commit)', 'Analyses added']]
    for c, a in [('Initial submission (77e571b)', 'Published network on released images; image audit (volumes, slice matching, node erasure, faithful rebuild, commit 7adc9da); three-dimensional CNN, CT-FM, clinical and combined models; calibration, decision curves, tertile Kaplan–Meier curves; occlusion'),
                 ('1 (f00e472)', 'Fixed-epoch CNN with three seeds; primary-only three-dimensional CNN; Holm adjustment of six primary comparisons; calibration slope'),
                 ('2 (5b23ef7)', 'Two-dimensional all-GTV and three-dimensional masks-only networks; ablation contrasts; penalised Cox models'),
                 ('3 (5260a7c)', 'Seed and fold variability; paired intervals for the matched-input contrasts; subgroups by nodal contouring'),
                 ('4 (26f923b)', 'Volume and stage baselines; CT-FM component and pooling variants; IPCW time-dependent AUC; leave-events-out; acquisition table'),
                 ('5 (abac5d3)', 'Training-inclusive intervals; competing-risk definition; leave-one-centre-out networks; detectable differences'),
                 ('6 (39adeed)', 'Score orientation in Table S14 (no new analysis)'),
                 ('7 (bff46e8)', 'Within-centre leave-one-centre-out AUC; volume models across centres; node-positive subgroup; CT-FM and CNN beyond volume; cohort separability; development exclusions'),
                 ('8 (ae713d1)', 'Per-patient manifest; DeLong intervals'),
                 ('9 (0a5d8f6)', 'N category and nodal-contour baselines; N category with volume plus each network; clinical baseline without chemotherapy and with known HPV status; stand-alone intervals for the rebuilt-slice AUCs'),
                 ('10 (bbe2105)', 'Initial against final HN1 AUCs; equivalence intervals against a margin of 0.05; count of AUC values computed'),
                 ('11 (tagged v1.0-revision)', 'Nodal-mask swap within and across N categories; random-location erasure control for the published network'),
                 ('Additional candidates (protocol a1f0f56, selection 4c7fb19, HN1 results 116ae47)', 'Five candidate methods with a selection rule and one comparison per endpoint, all fixed before their training but after the HN1 results above were known')]:
        rows.append([c, a])
    return rows


def km_table():
    K = pd.read_csv(W / 'fusion_km.csv')
    rows = [['Endpoint', 'Cut-points fixed in development (predicted risk)', 'HN1 patients per group with development cut-points (low / intermediate / high)']]
    for _, r in K.iterrows():
        rows.append([r.task, f'{r.canada_cut_low:.3f}, {r.canada_cut_high:.3f}',
                     f'{int(r.n_low_canada_cuts)} / {int(r.n_mid_canada_cuts)} / {int(r.n_high_canada_cuts)}'])
    return rows


def settings_table():
    return [['Component', 'Setting'],
            ['3D CNN input', '96³ voxels at 2 mm; channels: CT (−50 to 300 HU, scaled to [0, 1]), primary GTV mask, nodal GTV mask; centred on the whole gross disease'],
            ['3D CNN architecture', '4 × [Conv 3×3×3, BatchNorm, LeakyReLU (0.01), MaxPool 2³]; 16, 32, 32, 64 filters; global average pooling; FC 32, dropout 0.3; FC 1'],
            ['3D CNN training', 'Weighted binary cross-entropy; AdamW, lr 10⁻³, weight decay 10⁻⁴; batch 16; 80 epochs; mixed precision; flips and shifts ≤ 3 voxels; fixed 80 epochs, final weights kept (no selection on the held-out fold); seeds 1–3 per fold (15 networks per endpoint)'],
            ['CT-FM', 'project-lighter/ct_fm_feature_extractor (SegResNet encoder), frozen; 160³ crop at 1 mm; HU −1,024 to 2,048 scaled to [0, 1]; global average of last feature map (512); PCA to 8 components fitted on training patients'],
            ['Clinical variables', 'Age; sex; T1–T4; N0–N3; HPV positive / negative / unknown; oropharynx; larynx; concurrent chemotherapy (16 coded variables)'],
            ['Fusion', 'Standardisation; L2 logistic regression; C ∈ {0.01, 0.03, 0.1, 0.3, 1, 3, 10} by inner stratified 5-fold CV (AUC)'],
            ['Evaluation', 'Internal: 5-fold CV over the development cohort (original folds); external: HN1; bootstrap 4,000 resamples'],
            ['Software', 'Python 3.10; PyTorch 2.3.1 (CUDA 11.8); MONAI 1.3.2; scikit-learn 1.5.1; lifelines 0.29.0; NumPy 1.26.4; SciPy 1.13.1'],
            ['Code', 'https://github.com/hash123shaikh/3D-CNN-Radiomics-for-HNC (fusion_model.py, train.py, fm_features.py, fusion_figures.py, fig_architecture.py)']]


def audit_table():
    S = pd.read_csv(W / 'rev_audit_shape.csv', index_col=0); S = S[S.differs]
    M = pd.read_csv(W / 'mateus_mask_audit.csv', index_col=0); M = M[M.vol_nodal > 0]
    rows = [['Centre', 'Patients audited', 'Closer to all-GTV slice', 'Median Dice, primary / all-GTV', 'Patients with nodal GTV', 'Released / our primary volume (median)', 'Released / our whole-disease volume (median)']]
    for c in ['HGJ', 'CHUS', 'HMR', 'CHUM', 'HN1']:
        g = S[S.centre == c]; m = M[M.centre == c]
        rows.append([c, str(len(g)), str(int((g.dice_all > g.dice_primary).sum())), f'{g.dice_primary.median():.2f} / {g.dice_all.median():.2f}',
                     str(len(m)), f2((m.their_cm3 / m.vol_primary).median()), f2((m.their_cm3 / m.vol_whole).median())])
    return rows


def erase_table():
    R = pd.read_csv(W / 'ri2_paired.csv'); C = pd.read_csv(W / 'rf_contrast.csv')
    nm = {'nodes_d2': 'nodes erased', 'area_control': 'same area erased from primary boundary'}
    rows = [['Endpoint', 'Input', 'AUC', 'Reference AUC', 'Difference (95% CI)']]
    for t in ['DM', 'LR', 'OS']:
        for k in ['nodes_d2', 'area_control']:
            x = R[(R.analysis == 'HN1 released image') & (R.task == t) & (R.input == k)].iloc[0]
            rows.append([t, nm[k], f3(x.auc), f'{x.auc_ref:.3f} (released)', f'{x.delta:+.3f} ({x.lo:+.3f} to {x.hi:+.3f})'])
        c = C[C.task == t].iloc[0]
        rows.append([t, 'rebuilt slices: primary GTV vs all GTVs', f3(c.auc_primary), f'{c.auc_all:.3f} (all GTVs)', f'{-c.delta:+.3f} ({-c.hi:+.3f} to {-c.lo:+.3f})'])
    return rows


TRIPOD = [
    ('Title and abstract', None),
    ('1', 'Title', 'Yes', 'Title (deep learning, CT, outcome prediction, head and neck cancer)'),
    ('2', 'Abstract', 'Yes', 'Unstructured abstract (journal format)'),
    ('Introduction', None),
    ('3a', 'Healthcare context and rationale', 'Yes', 'Introduction, paragraphs 1–2'),
    ('3b', 'Target population, intended purpose and users', 'Partly', 'Introduction; research model, users not specified'),
    ('3c', 'Known health inequalities', 'No', 'Not addressed'),
    ('4', 'Objectives', 'Yes', 'Introduction, last paragraph'),
    ('Methods', None),
    ('5a', 'Data sources and representativeness', 'Yes', 'Materials and methods, Data and endpoints; Table 1'),
    ('5b', 'Dates of data collection and follow-up', 'No', 'Given in the collection reports'),
    ('6a', 'Setting, number and location of centres', 'Yes', 'Data and endpoints; Table 1; Table S10'),
    ('6b', 'Eligibility criteria', 'Yes', 'Data and endpoints; Table 1; Table S10'),
    ('6c', 'Treatments received and their handling', 'Partly', 'Concurrent chemotherapy as a predictor; Table 1'),
    ('7', 'Data pre-processing and quality checking', 'Yes', 'Image processing; 3D CNN; Foundation-model features'),
    ('8a', 'Outcome definition and time horizon', 'Yes', 'Data and endpoints'),
    ('8b', 'Qualifications of outcome assessors', 'n/a', 'Outcomes from the clinical records of the collections'),
    ('8c', 'Blinding of outcome assessment', 'Partly', 'Recorded independently of this study'),
    ('9a', 'Choice of initial predictors', 'Yes', 'Introduction; Clinical variables and fusion'),
    ('9b', 'Definition of predictors', 'Yes', 'Methods; Tables S4 and S20'),
    ('9c', 'Qualifications of predictor assessors', 'Partly', 'GTVs by the treating centres; experience not documented'),
    ('10', 'Sample size', 'Yes', 'Fixed by the public collections; events in Data and endpoints and Table 1'),
    ('11', 'Missing data', 'Partly', 'Four patients without processable images excluded; HPV unknown as a category'),
    ('12a', 'Use and partitioning of data', 'Yes', 'Evaluation'),
    ('12b', 'Handling of predictors', 'Yes', 'Clinical variables and fusion (standardisation, PCA)'),
    ('12c', 'Model type, building steps, tuning, internal validation', 'Yes', 'Methods; Table S4'),
    ('12d', 'Heterogeneity across clusters', 'Partly', 'Calibration shift between cohorts; leave-one-centre-out validation within development (Table S14)'),
    ('12e', 'Performance measures and model comparison', 'Yes', 'Evaluation'),
    ('12f', 'Model updating', 'n/a', 'Not performed; need for recalibration discussed'),
    ('12g', 'Calculation of predictions in evaluation', 'Yes', '3D CNN (fold-model averaging); Clinical variables and fusion'),
    ('13', 'Class imbalance', 'Yes', 'Weighted loss (3D CNN)'),
    ('14', 'Fairness', 'No', 'Not assessed'),
    ('15', 'Model output and thresholds', 'Yes', 'Predicted risk; tertiles for stratification (Fig. 8)'),
    ('16', 'Differences between development and evaluation data', 'Yes', 'Table 1; Calibration and clinical utility'),
    ('Open science', None),
    ('17', 'Ethical approval', 'Yes', 'Statements and Declarations (ethics approval)'),
    ('18a', 'Funding', 'Yes', 'Funding'),
    ('18b', 'Conflicts of interest', 'Yes', 'Competing interests'),
    ('18c', 'Protocol', 'Partly', 'Additional candidate methods only (PROTOCOL_v2.md in the code repository, committed before training); none for the earlier analyses'),
    ('18d', 'Registration', 'No', 'Not registered'),
    ('18e', 'Data sharing', 'Yes', 'Data availability'),
    ('18f', 'Code sharing', 'Yes', 'Code availability'),
    ('19', 'Patient and public involvement', 'No', 'None'),
    ('Results', None),
    ('20a', 'Flow of participants', 'Yes', 'Data and endpoints; Table S10 (participant flow)'),
    ('20b', 'Characteristics of participants', 'Yes', 'Table 1'),
    ('20c', 'Comparison of development and evaluation data', 'Yes', 'Table 1'),
    ('21', 'Participants and events in each analysis', 'Yes', 'Data and endpoints; Table S1'),
    ('22', 'Full model specification', 'Yes', 'Methods; Table S4; code repository with trained weights'),
    ('23a', 'Performance with confidence intervals', 'Yes', 'Tables 2 and 3; Figs. 4–6 and 9; Tables S1, S2, S6–S9, S11 and S12'),
    ('23b', 'Heterogeneity in performance across clusters', 'Partly', 'Development versus external cohort; within-centre leave-one-centre-out AUCs (Table S14)'),
    ('24', 'Model updating results', 'n/a', 'No updating performed'),
    ('Discussion', None),
    ('25', 'Interpretation', 'Yes', 'Discussion, paragraphs 1–3'),
    ('26', 'Limitations', 'Yes', 'Discussion, last paragraph'),
    ('27a', 'Handling of poor-quality or missing input data', 'Partly', 'Discussion (contouring practice)'),
    ('27b', 'User interaction and required expertise', 'Partly', 'Requires radiotherapy GTV contours'),
    ('27c', 'Next steps for future research', 'Yes', 'Discussion; Conclusion'),
]

CLAIM = [
    ('Title and abstract', None),
    ('1', 'Identification as an AI study, with category of technology', 'Yes', 'Title; Abstract'),
    ('2', 'Summary of design, methods, results and conclusions', 'Yes', 'Unstructured abstract (journal format)'),
    ('Introduction', None),
    ('3', 'Background, intended use and role of the AI approach', 'Yes', 'Introduction'),
    ('4', 'Aims, objectives and hypotheses', 'Yes', 'Introduction, last paragraph'),
    ('Methods', None),
    ('5', 'Prospective or retrospective study', 'Yes', 'Data and endpoints (retrospective)'),
    ('6', 'Study goal', 'Yes', 'Introduction'),
    ('7', 'Data sources', 'Yes', 'Data and endpoints; Data availability'),
    ('8', 'Inclusion and exclusion criteria', 'Yes', 'Data and endpoints; Table 1; Table S10'),
    ('9', 'Data pre-processing', 'Yes', 'Image processing; 3D CNN; Foundation-model features'),
    ('10', 'Selection of data subsets', 'Yes', '3D CNN (whole-disease crop); Foundation-model features'),
    ('11', 'De-identification methods', 'Yes', 'De-identified by the archive'),
    ('12', 'Handling of missing data', 'Partly', 'HPV unknown as a category; four exclusions'),
    ('13', 'Image acquisition protocol', 'Partly', 'Image processing; Table S13 (scanner, slice thickness, tube voltage); collection reports'),
    ('14', 'Definition of the reference standard', 'Yes', 'Statements and Declarations (ethics approval)'),
    ('15', 'Rationale for the reference standard', 'Yes', 'Endpoints of the published model'),
    ('16', 'Source of reference standard annotations', 'Yes', 'Clinical follow-up of the collections'),
    ('17', 'Annotation of the test set', 'Yes', 'Image processing'),
    ('18', 'Inter- and intrarater variability', 'No', 'One contour set per patient'),
    ('19', 'Assignment of data to partitions', 'Yes', 'Evaluation'),
    ('20', 'Level at which partitions are disjoint', 'Yes', 'Patient level within the development cohort (five-fold and leave-one-centre-out cross-validation); patient and centre level between development and external test'),
    ('21', 'Intended sample size', 'Partly', 'Fixed by the collections'),
    ('22', 'Detailed description of the model', 'Yes', 'Figs. 1 and 2; Methods; Table S4'),
    ('23', 'Software libraries, frameworks and packages', 'Yes', 'Evaluation (software); Table S4'),
    ('24', 'Initialisation of model parameters', 'Partly', 'Random initialisation (seeds 1–3); CT-FM pre-trained, frozen in the main analysis and with its last stage fine-tuned as an additional candidate'),
    ('25', 'Details of the training approach', 'Yes', '3D CNN (training)'),
    ('26', 'Method of selecting the final model', 'Yes', 'Fixed final epoch (no selection); inner CV for fusion; additional candidates selected by development AUC (Additional candidate methods)'),
    ('27', 'Ensembling techniques', 'Yes', 'Averaging of five fold models'),
    ('28', 'Metrics of model performance', 'Yes', 'Evaluation'),
    ('29', 'Statistical measures of significance and uncertainty', 'Yes', 'Evaluation (bootstrap)'),
    ('30', 'Robustness or sensitivity analysis', 'Partly', 'Comparators, matched-input analysis and additional candidate methods; no hyperparameter sensitivity'),
    ('31', 'Methods for explainability or interpretability', 'Yes', 'Occlusion (Fig. 6b)'),
    ('32', 'Evaluation on internal data', 'Yes', 'Internal validation; Table 2'),
    ('33', 'Testing on external data', 'Yes', 'HN1'),
    ('34', 'Clinical trial registration', 'n/a', 'Not a clinical trial'),
    ('Results', None),
    ('35', 'Numbers of patients included and excluded', 'Yes', 'Data and endpoints; Table 1; Table S10'),
    ('36', 'Characteristics of cases in each partition', 'Yes', 'Table 1'),
    ('37', 'Performance metrics with statistical uncertainty', 'Yes', 'Tables 2 and 3; Figs. 4–6 and 9; Tables S1, S2, S6–S9, S11 and S12'),
    ('38', 'Estimates of diagnostic performance', 'Partly', 'Risk groups (Fig. 8); no sensitivity or specificity at a threshold'),
    ('39', 'Failure analysis of incorrectly classified cases', 'Partly', 'Occlusion; calibration shift'),
    ('Discussion', None),
    ('40', 'Study limitations', 'Yes', 'Discussion, last paragraph'),
    ('41', 'Implications for practice', 'Yes', 'Discussion, paragraph 3; Conclusion'),
    ('Other information', None),
    ('42', 'Protocol or additional technical details', 'Yes', 'Online Resource 1; PROTOCOL_v2.md in the code repository (additional candidates)'),
    ('43', 'Availability of software, model and data', 'Yes', 'Data, code and trained weights of the main networks public; weights of the additional candidates not stored'),
    ('44', 'Sources of funding and role of funders', 'Yes', 'Funding (none)'),
]


def checklist_rows(items):
    rows = [['Item', 'Topic', 'Reported', 'Location / comment']]
    for it in items:
        rows.append([f'*{it[0]}*', '', '', ''] if it[1] is None else list(it))
    return rows


def counts(items):
    c = pd.Series([i[2] for i in items if i[1] is not None]).value_counts()
    return {k: int(c.get(k, 0)) for k in ['Yes', 'Partly', 'No', 'n/a']}


def blocks(order):
    ct, cc = counts(TRIPOD), counts(CLAIM)
    return [
        ('table', 'Table S1', 'External discrimination and calibration in HN1 of all models fitted in the development cohort.', calib_table(),
         'Brier score and mean predicted risk use the predicted probabilities of each model; the published network outputs are not calibrated probabilities for HN1 and are omitted. Calibration intercept and slope from logistic recalibration of the outcome on the logit of predicted risk (ideal 0 and 1).'),
        ('table', 'Table S2', "External Harrell's C-index in HN1 (time to event, censored patients kept).", cindex_table(), None),
        ('table', 'Table S3', 'Risk groups of the combined model.', km_table(),
         'Fig. 8 uses outcome-blind tertiles of predicted risk within HN1, because the development cut-points produced unbalanced groups in HN1.'),
        ('table', 'Table S4', 'Model settings and software.', settings_table(), None),
        ('table', 'Table S5', 'Audit of the released images of the published network: patients in whom nodal tumour changes the largest axial cross-section by more than 10%, and released tumour volumes in patients with separately contoured nodes.', audit_table(), None),
        ('table', 'Table S6', 'Published network (released weights) in HN1: released images with nodes or the same area of primary tumour erased, and slices rebuilt with the released preprocessing code.', erase_table(),
         'Paired differences with 95% bootstrap confidence intervals (4,000 resamples).'),
        ('table', 'Table S7', 'Paired external AUC differences in HN1 that isolate one design choice each (descriptive; not adjusted for multiplicity).', ablation_table(),
         'Differences with 95% bootstrap confidence intervals (4,000 resamples) and two-sided bootstrap P values.'),
        ('table', 'Table S8', "Time-to-event sensitivity analysis: penalised Cox models fitted on all development patients with follow-up (censored patients kept) and evaluated in HN1 by Harrell's C-index.", cox_table(),
         'Differences against the Cox clinical model with whole-disease volume, with 95% bootstrap confidence intervals (2,000 resamples).'),
        ('table', 'Table S9', 'Robustness of the three-dimensional CNN in HN1: variability between seeds and folds, contrast with the published network on matched input, and subgroups by nodal contouring (descriptive).', robust_table(),
         'Matched input: HN1 slices of the primary tumour rebuilt with the released preprocessing code; difference with 95% bootstrap confidence interval (4,000 resamples). Subgroup values are events / n.'),
        ('table', 'Table S10', 'Participant flow. Of 435 patients in the two collections, 4 had CT or contours that could not be processed and were excluded before analysis; all remaining patients were kept in the time-to-event analyses.', flow_table(), None),
        ('table', 'Table S11', 'Simple baselines and CT-FM sensitivity analyses in HN1 (exploratory; fitted in the development cohort as in the main analysis).', base_table(),
         'Volumes are log-transformed; stage is T and N category with HPV status. Differences are paired bootstrap estimates (4,000 resamples).'),
        ('table', 'Table S12', 'Time-dependent AUC with censored patients kept, and dependence of the distant metastasis AUCs on single events (HN1).', td_table(),
         'Time-dependent AUC: cumulative/dynamic AUC at 24 or 48 months with inverse probability of censoring weights (scikit-survival).'),
        ('table', 'Table S13', 'CT acquisition parameters by centre, from the DICOM headers of the planning CT.', acq_table(),
         'All images were resampled to 1 mm isotropic voxels before cropping; no further harmonisation was applied.'),
        ('table', 'Table S14', 'Uncertainty including training variability, patients excluded from the binary analyses, a competing-risk definition of the endpoints (HN1), leave-one-centre-out validation, a node-positive subgroup, information beyond volume, cohort separability, nodal-stage baselines and clinical baseline variants.', r5_table(),
         'Two-level bootstrap (2,000 resamples): HN1 patients, and for each cross-validation fold the three training seeds, resampled with replacement. Competing-risk definition: patients who died without the event before the horizon counted as non-cases. Leave-one-centre-out: each development centre was held out in turn and the networks (3 seeds) were trained on the other three centres, with the same fixed 80-epoch schedule; the clinical + volume model was refitted in the same splits. Development discrimination is the within-centre (stratified) AUC: concordant case–control pairs among pairs from the same held-out centre, with a bootstrap stratified by centre. All analyses in this table are exploratory and were added during revision.'),
        ('table', 'Table S17', 'Order in which the analyses were added. HN1 results were already reported at the initial submission, so the training protocol, the primary-only network, the Holm family of six comparisons and every later analysis were specified after the HN1 results had been seen; no analysis is confirmatory. Commits refer to the code repository.', history_table(), None),
        ('table', 'Table S18', 'HN1 results at the initial submission (epoch chosen by validation-fold AUC, one seed) against the final results (fixed 80 epochs, three seeds), and equivalence intervals of every model against the clinical model with whole-disease volume (exploratory).', r10_table(),
         'Equivalence: the 90% paired bootstrap interval (4,000 resamples) lies within ±0.05 (two one-sided tests at the 5% level). "Not inferior": the lower limit exceeds −0.05. Models without a neural network did not change between versions.'),
        ('table', 'Table S19', 'Nodal-mask swap and random-location erasure (HN1, exploratory). The 15 networks per endpoint were re-scored with each patient\'s nodal mask replaced by that of another HN1 patient, keeping the patient\'s own CT and primary mask; the published network was re-scored with an area-matched compact blob erased at a random position in the primary tumour.', r11_table(),
         'Swaps and blobs repeated 20 times; AUC averaged over repetitions, with the paired difference bootstrapped (4,000 resamples) on repetition-averaged scores. The blob control could be applied only where the primary tumour was larger than the erased nodal tumour (36 of 59 patients; 2 of 5 events); elsewhere the image was left unchanged, as for the area-matched control of Table S6. Swapped masks are out of register with the CT.'),
        ('table', 'Table S20', 'Settings of the additional candidate methods, fixed in the protocol before training.', V2T.settings(),
         'Every candidate was combined with the clinical variables and log whole-disease volume. The three networks used the five folds and three seeds of the main CNN; the final epoch was kept.'),
        ('table', 'Table S21', "Additional candidate methods in HN1: Harrell's C-index (all 137 patients, censored patients kept), calibration and Brier score. Asterisks mark the final model of each endpoint.", V2T.secondary(),
         'Descriptive. Events / n refer to the binary analyses (calibration and Brier score). Calibration intercept and slope as in Table S1 (ideal 0 and 1).'),
        ('table', 'Table S22', 'Additional candidate methods: leave-one-centre-out AUC in each held-out development centre (for information only; not used for selection).', V2T.loco(),
         'One seed per network. For the networks the image score alone was evaluated, and for the radiomic models the full model with clinical variables and volume, so the two groups are not directly comparable. Some centres have very few events.'),
        ('h2', 'Note S1: Reporting guidelines'),
        ('p', f'The study was reported following TRIPOD+AI (Collins et al., 2024) and CLAIM 2024 (Tejani et al., 2024). Of the TRIPOD+AI items, {ct["Yes"]} were reported, '
              f'{ct["Partly"]} partly reported, {ct["No"]} not reported and {ct["n/a"]} not applicable; of the CLAIM 2024 items, {cc["Yes"]}, {cc["Partly"]}, {cc["No"]} and {cc["n/a"]}. '
              'Items not met concern mainly imaging protocol details, contour variability, the absence of registration and of a protocol for the main analyses, and fairness.'),
        ('h2', 'Note S2: Additional robustness analyses'),
        ('p', 'In the time-to-event sensitivity analysis (Table S8), the penalised Cox models gave HN1 C-indices of 0.82, 0.74 and 0.69 for the clinical variables with volume and 0.81, 0.73 and 0.67 for the combined inputs for distant metastasis, locoregional recurrence and overall survival. The CNN alone gave 0.78, 0.59 and 0.69, lower than the clinical model with volume for locoregional recurrence (difference −0.15, −0.27 to −0.02). Time-dependent AUCs at the horizon with inverse probability of censoring weighting differed from the binary AUCs by at most 0.01 (Table S12); this is expected, because the weighting re-uses the same patients and assumes censoring independent of risk, so it is not an independent check. That assumption does not hold for distant metastasis in HN1: all 28 patients excluded from that analysis had died before two years (median 12 months), and they were more often node-positive (79% against 51%). Counting patients who died without the event as known non-cases (a competing-risk definition) lowered the distant metastasis AUCs by 0.02 to 0.06 for all main models (published network 0.88, clinical model with volume 0.83, three-dimensional CNN 0.73, masks-only network 0.82, combined model 0.76) and changed the locoregional recurrence AUCs by at most 0.03 (Table S14), without changing their order.'),
        ('p', "In cross-validation over the development cohort, the combined model reached AUCs of 0.75 for distant metastasis, 0.69 for locoregional recurrence and 0.66 for overall survival, and the clinical model with volume 0.69, 0.70 and 0.67 (Table 2). Because the networks were trained for a fixed number of epochs without selection on the held-out fold, these out-of-fold estimates are not biased by model selection. Training variability was large for distant metastasis: the external AUC of the three-dimensional CNN ranged from 0.65 to 0.87 between the three seeds (each a five-fold ensemble) and from 0.70 to 0.86 between the five folds (each a three-seed ensemble), against 0.57 to 0.62 and 0.57 to 0.63 for locoregional recurrence and 0.69 to 0.71 and 0.63 to 0.76 for overall survival (Table S9). Bootstrap intervals that resample both the HN1 patients and the training seeds within each fold were therefore computed for the CNNs (Table S14): for distant metastasis the three-dimensional CNN gave 0.57 to 0.94 instead of 0.63 to 0.93, and none of the ablation contrasts other than nodal against primary-only input (0.17, 0.02 to 0.38) excluded zero. With 27 to 44 development events, the fusion models had about one to two events per candidate predictor; L2 regularisation limits overfitting but does not remove it. In an exploratory leave-one-centre-out analysis of the development cohort, in which each Canadian centre was held out in turn and discrimination was measured within the held-out centres, the three-dimensional CNN reached AUCs of 0.71 (0.59 to 0.81), 0.71 and 0.60, the masks-only network 0.66, 0.51 and 0.62, and the clinical model with volume 0.71, 0.71 and 0.71 for distant metastasis, locoregional recurrence and overall survival (Table S14). For distant metastasis, whole-disease volume alone reached 0.77 (0.67 to 0.85) in this analysis, but nodal volume alone only 0.47 (0.39 to 0.57), against 0.88 for nodal volume in HN1. Networks trained without one centre still reached 0.83 (three-dimensional CNN) and 0.86 (masks only) for distant metastasis in HN1. Nodal volume and the masks-only network therefore discriminated distant metastasis in HN1, where nodal contours tracked nodal stage, but not across development centres, whose nodal contouring differed. Holding nodal stage fixed, among the 55 node-positive HN1 patients with seven distant metastases, the three-dimensional CNN reached 0.72 (0.53 to 0.90), the masks-only network 0.77, the clinical model with volume 0.74 and the published network 0.83. The published network, given its released images with nodal tumour, therefore discriminated beyond nodal stage; this does not conflict with the audit, which concerns whether those images match the network's training input, not whether they carry prognostic information. Added to a logistic model of log whole-disease volume, the CT-FM components changed the external AUC by 0.03 (−0.02 to 0.10), −0.05 and −0.01 and the three-dimensional CNN score by 0.02 (−0.03 to 0.07), 0.03 and 0.02 for the three endpoints. The CT-FM components separated HN1 from the development cohort with a cross-validated AUC of 0.82 (log volume 0.59), so they carry acquisition or cohort information in addition to tumour size. In the development cohort, the 18 patients excluded from the distant metastasis analysis were older (median 73 against 63 years) and less often node-positive (61% against 82%) than those included (Table S14). The clinical model discriminated distant metastasis better in HN1 (0.83) than in cross-validation (0.68). HN1 has more advanced nodal disease and only seven distant metastases, whose confidence interval (0.73 to 0.92) is wide; the difference is therefore compatible with case mix and chance and does not indicate leakage, as the HN1 data were not used in fitting."),
        ('p', "Kaplan–Meier curves by tertile of the combined model's predicted risk within HN1 are shown descriptively in Fig. 8 of the main text; because the tertiles were set in the test cohort, they do not show that the model separates risk groups. Because the Kaplan–Meier analysis kept all 137 patients and their whole follow-up, it counted 8 distant metastases, 34 locoregional recurrences and 74 deaths, more than the binary endpoints: there were 0, 3 and 5 distant metastases in the low, intermediate and high groups, 6, 11 and 17 locoregional recurrences and 18, 22 and 34 deaths. With cut-points fixed in the development cohort, the groups were unbalanced in HN1 (for locoregional recurrence, only 3 patients fell into the low-risk group), again reflecting the shift in baseline risk (Table S3)."),
        ('table', 'Table S15', 'TRIPOD+AI checklist. Reported: Yes, Partly, No or n/a (not applicable).', checklist_rows(TRIPOD), None),
        ('table', 'Table S16', 'CLAIM 2024 checklist.', checklist_rows(CLAIM), None),
    ]
