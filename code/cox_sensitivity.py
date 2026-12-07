"""
Sensitivity analysis with time-to-event models (reviewer request): penalised Cox regression fitted on all development
patients with follow-up (censored patients kept), applied once to HN1; Harrell's C-index with 95% bootstrap CI and paired
differences against the Cox clinical + volume model.
Models: stage + HPV + volume (T, N, HPV, log whole-disease volume); clinical + volume; 3D CNN; proposed (3D CNN + CT-FM + clinical).
The CNN feature and CT-FM components are those of fusion_model.py; for HN1 the risk is averaged over the five fold features.
  python cox_sensitivity.py -> ../work/cox_sensitivity.csv
"""
import numpy as np, pandas as pd
from lifelines import CoxPHFitter
from sklearn.decomposition import PCA
import fusion_model as F
from train import cindex

rng = np.random.default_rng(31)
STAGE = [c for c in F.CLIN if c.startswith(('clin_t_', 'clin_n_', 'clin_hpv_'))]
MODELS = {'Stage + HPV + volume': (['clin', 'vol'], STAGE), 'Clinical + volume': (['clin', 'vol'], None), '3D CNN': (['cnn'], None),
          'Proposed (3D CNN + CT-FM + clinical)': (['cnn', 'fm', 'clin'], None)}


def fit_predict(X, dev, te, t, e, folds_X):
    mu, sd = X.loc[dev].mean(), X.loc[dev].std().replace(0, 1)
    Z = lambda A: (A - mu) / sd
    keep = [c for c in X.columns if X.loc[dev, c].std() > 0]
    d = Z(X.loc[dev, keep]).assign(T=t, E=e)
    m = CoxPHFitter(penalizer=0.1, l1_ratio=0.0).fit(d, 'T', 'E')
    return np.mean([m.predict_partial_hazard(Z(A.loc[te, keep])).values for A in folds_X], 0)


rows = []
for task in ['DM', 'LR', 'OS']:
    F.CNNF[(task, 'm6_whole_ctx')] = F.cnn_feature(task, 'm6_whole_ctx')
    dev = [p for p in F.dev if pd.notna(F.T.at[p, f'{task}_time'])]; te = [p for p in F.te if pd.notna(F.T.at[p, f'{task}_time'])]
    t, e = F.T.loc[dev, f'{task}_time'].values, F.T.loc[dev, f'{task}_event'].values
    tt, et = F.T.loc[te, f'{task}_time'].values, F.T.loc[te, f'{task}_event'].values
    bi = rng.integers(0, len(te), (2000, len(te))); risks = {}
    for name, (cols, sub) in MODELS.items():
        pca = PCA(8, random_state=0).fit(F.FM.loc[dev]) if 'fm' in cols else None
        fm_t = pca.transform(F.FM) if pca is not None else None
        Xk = [F.design(task, cols, fm_t, k) for k in range(1, 6)] if 'cnn' in cols else [F.design(task, cols, fm_t)]
        if sub is not None: Xk = [X[sub + ['logvol']] for X in Xk]
        Xd = F.design(task, cols, fm_t) if sub is None else F.design(task, cols, fm_t)[sub + ['logvol']]
        risks[name] = fit_predict(Xd, dev, te, t, e, Xk)
    boot = {n: np.array([cindex(tt[i], et[i], r[i]) for i in bi]) for n, r in risks.items()}
    for n, r in risks.items():
        d = boot[n] - boot['Clinical + volume']
        rows.append(dict(task=task, model=n, cindex=cindex(tt, et, r), lo=np.nanpercentile(boot[n], 2.5), hi=np.nanpercentile(boot[n], 97.5),
                         d_vs_clinvol=cindex(tt, et, r) - cindex(tt, et, risks['Clinical + volume']),
                         d_lo=np.nanpercentile(d, 2.5), d_hi=np.nanpercentile(d, 97.5), events=int(et.sum()), n=len(te)))
    print(pd.DataFrame(rows).round(3).tail(len(MODELS)).to_string(index=False), flush=True)
pd.DataFrame(rows).to_csv(F.W / 'cox_sensitivity.csv', index=False)
