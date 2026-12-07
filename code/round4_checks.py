"""
Checks added in revision 4 (all fitted on the development cohort and applied once to HN1, as in fusion_model.py).
  A. Simple baselines: whole-disease, primary and nodal volume alone; stage (T, N) + HPV; stage + HPV + volume.
  B. CT-FM sensitivity: global pooling with 4 or 16 principal components; tumour-mask pooling with 8 components.
  C. How much of the CT-FM embedding is explained by tumour volume (development cohort).
  D. Time-dependent (cumulative/dynamic, inverse-probability-of-censoring weighted) AUC at the horizon in all 137 HN1
     patients, censored patients kept, for the main models.
  E. Dependence of the 7-event distant metastasis AUCs on single patients: range of AUC with any one or any two events removed.
  python round4_checks.py -> ../work/r4_*.csv
"""
import itertools
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sksurv.metrics import cumulative_dynamic_auc
from sksurv.util import Surv
import fusion_model as FMOD
from fusion_model import T, G, dev, te, W, fit, fauc, bauc
from evaluate import fauc

rng = np.random.default_rng(41)
STAGE = [c for c in T.columns if c.startswith(('clin_t_', 'clin_n_', 'clin_hpv_'))]
HOR = {'DM': 24, 'LR': 24, 'OS': 48}
fmm = np.load(W / 'fm_ctfm_whole_mask.npz', allow_pickle=True); FMM = pd.DataFrame(fmm['X'], index=fmm['ids']).loc[T.index]


def X_of(kind):
    X = pd.DataFrame(index=T.index)
    if 'vol' in kind: X['logvol'] = np.log(G.loc[T.index, 'vol_whole'])
    if 'pvol' in kind: X['logpvol'] = np.log1p(G.loc[T.index, 'vol_primary'])
    if 'nvol' in kind: X['lognvol'] = np.log1p(G.loc[T.index, 'vol_nodal'])
    if 'stage' in kind: X[STAGE] = T[STAGE]
    return X


BASE = {'Whole-disease volume': ['vol'], 'Primary volume': ['pvol'], 'Nodal volume': ['nvol'], 'Stage + HPV': ['stage'],
        'Stage + HPV + volume': ['stage', 'vol']}
S = pd.read_csv(W / 'fusion_scores.csv', index_col=0)
rows = []
for task in ['DM', 'LR', 'OS']:
    d_inc = [p for p in dev if T.at[p, f'{task}_incl']]; y_d = T.loc[d_inc, f'{task}_label'].values
    t_inc = [p for p in te if T.at[p, f'{task}_incl']]; y_t = T.loc[t_inc, f'{task}_label'].values
    bi = rng.integers(0, len(y_t), (4000, len(y_t)))
    bc, okc = bauc(y_t, S.loc[t_inc, f'{task}|Clinical + volume'].values, bi)
    def add(name, s, group):
        b, ok = bauc(y_t, s, bi); dd = (b - bc)[ok & okc]
        rows.append(dict(task=task, group=group, model=name, external_auc=fauc(y_t, s), lo=np.percentile(b[ok], 2.5), hi=np.percentile(b[ok], 97.5),
                         d_vs_clinvol=fauc(y_t, s) - fauc(y_t, S.loc[t_inc, f'{task}|Clinical + volume'].values),
                         dc_lo=np.percentile(dd, 2.5), dc_hi=np.percentile(dd, 97.5)))
    for name, kind in BASE.items():
        X = X_of(kind); m = fit(X.loc[d_inc], y_d); add(name, m.predict_proba(X.loc[t_inc])[:, 1], 'baseline')
    for name, src, k in [('CT-FM, global, 4 components', FMOD.FM, 4), ('CT-FM, global, 16 components', FMOD.FM, 16), ('CT-FM, tumour-mask pooled, 8 components', FMM, 8)]:
        pca = PCA(k, random_state=0).fit(src.loc[d_inc]); Z = pd.DataFrame(pca.transform(src), index=T.index)
        m = fit(Z.loc[d_inc], y_d); add(name, m.predict_proba(Z.loc[t_inc])[:, 1], 'CT-FM sensitivity')
B = pd.DataFrame(rows); B.to_csv(W / 'r4_baselines.csv', index=False); print(B.round(3).to_string(index=False))

# C. CT-FM and volume
rows = []
for name, src in [('global', FMOD.FM), ('tumour-mask pooled', FMM)]:
    Z = PCA(8, random_state=0).fit_transform(src.loc[dev]); lv = np.log(G.loc[dev, 'vol_whole']).values; ln = np.log1p(G.loc[dev, 'vol_nodal']).values
    rows.append(dict(embedding=name, r2_logvol=LinearRegression().fit(Z, lv).score(Z, lv), r2_lognodal=LinearRegression().fit(Z, ln).score(Z, ln),
                     max_abs_spearman_pc_logvol=max(abs(pd.Series(Z[:, j]).corr(pd.Series(lv), method='spearman')) for j in range(8))))
C = pd.DataFrame(rows); C.to_csv(W / 'r4_ctfm_volume.csv', index=False); print(C.round(3).to_string(index=False))

# D. IPCW time-dependent AUC at the horizon, all HN1 patients
rows = []
MAIN = ['Published CNN (Mateus et al.)', 'Clinical + volume', '3D CNN', 'Proposed (3D CNN + CT-FM + clinical)']
for task in ['DM', 'LR', 'OS']:
    fu = [p for p in te if pd.notna(T.at[p, f'{task}_time']) and T.at[p, f'{task}_time'] > 0]
    y = Surv.from_arrays(T.loc[fu, f'{task}_event'].astype(bool).values, T.loc[fu, f'{task}_time'].values.astype(float))
    for mdl in MAIN:
        a, _ = cumulative_dynamic_auc(y, y, S.loc[fu, f'{task}|{mdl}'].values, [HOR[task] - 1e-6])
        rows.append(dict(task=task, model=mdl, td_auc=float(a[0]), n=len(fu), events_by_horizon=int(((T.loc[fu, f'{task}_time'] <= HOR[task]) & (T.loc[fu, f'{task}_event'] == 1)).sum())))
D = pd.DataFrame(rows); D.to_csv(W / 'r4_td_auc.csv', index=False); print(D.round(3).to_string(index=False))

# E. leave-events-out for DM
rows = []
t_inc = [p for p in te if T.at[p, 'DM_incl']]; y = T.loc[t_inc, 'DM_label'].values; ev = np.where(y == 1)[0]
for mdl in MAIN + ['3D CNN, masks only', 'CT-FM', '3D CNN + CT-FM']:
    s = S.loc[t_inc, f'DM|{mdl}'].values
    for k in (1, 2):
        aucs = [fauc(np.delete(y, list(c)), np.delete(s, list(c))) for c in itertools.combinations(ev, k)]
        rows.append(dict(model=mdl, removed=k, full=fauc(y, s), min=min(aucs), max=max(aucs)))
E = pd.DataFrame(rows); E.to_csv(W / 'r4_dm_leave_events_out.csv', index=False); print(E.round(3).to_string(index=False))
