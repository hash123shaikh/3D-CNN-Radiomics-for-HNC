"""
Checks added in revision 7 (exploratory).
  A. Node-positive patients only (HN1): AUC of each model's external score, holding nodal stage fixed.
  B. (Leave-one-centre-out volume models: moved to round5_loco.py, within-centre AUC.)
  C. Information beyond volume: logistic models of log volume alone, and log volume plus the CT-FM components or the
     3D CNN score, fitted in development and tested in HN1 (paired bootstrap difference against volume alone).
  D. Cohort separability: cross-validated AUC with which the CT-FM components (and, for reference, log volume and
     the clinical variables) separate HN1 from the development cohort.
  E. Development patients excluded from the binary analyses (censored before the horizon) against those included.
  python round7_checks.py -> ../work/r7_*.csv
"""
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from train import CENTRES
from fusion_model import T, G, FM, dev, te, W, fit, CLIN, cnn_feature
from evaluate import fauc

rng = np.random.default_rng(71)
S = pd.read_csv(W / 'fusion_scores.csv', index_col=0)
LV = np.log(G.loc[T.index, 'vol_whole'])
NB = 2000


def boot_ci(y, s):
    b = []
    for _ in range(NB):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max(): b.append(fauc(y[i], s[i]))
    return np.percentile(b, [2.5, 97.5])


# A. node-positive only
rows = []
npos = [p for p in te if T.at[p, 'clin_n_n0'] == 0]
for t in ['DM', 'LR', 'OS']:
    inc = [p for p in npos if T.at[p, f'{t}_incl']]; y = T.loc[inc, f'{t}_label'].values.astype(int)
    for col in [c for c in S.columns if c.startswith(t + '|')]:
        s = S.loc[inc, col].values; lo, hi = boot_ci(y, s)
        rows.append(dict(task=t, model=col.split('|', 1)[1], auc=fauc(y, s), lo=lo, hi=hi, events=int(y.sum()), n=len(y)))
A = pd.DataFrame(rows); A.to_csv(W / 'r7_node_positive.csv', index=False); print(A.round(3).to_string(index=False))

# C. beyond volume
rows = []
for t in ['DM', 'LR', 'OS']:
    d_inc = [p for p in dev if T.at[p, f'{t}_incl']]; t_inc = [p for p in te if T.at[p, f'{t}_incl']]
    yd = T.loc[d_inc, f'{t}_label'].values; yt = T.loc[t_inc, f'{t}_label'].values.astype(int)
    pca = PCA(8, random_state=0).fit(FM.loc[d_inc]); Z = pd.DataFrame(pca.transform(FM), index=T.index).add_prefix('fm')
    d_cnn, t_cnn = cnn_feature(t, 'm6_whole_ctx')
    cnn = pd.concat([d_cnn, pd.concat(t_cnn.values(), axis=1).mean(1)]).rename('cnn')
    sets = {'Volume': LV.rename('logvol').to_frame(), 'Volume + CT-FM': pd.concat([LV.rename('logvol'), Z], axis=1),
            'Volume + 3D CNN': pd.concat([LV.rename('logvol'), cnn], axis=1)}
    sc = {}
    for name, X in sets.items():
        X = X.loc[d_inc + t_inc].dropna()
        m = fit(X.loc[d_inc], yd); sc[name] = m.predict_proba(X.loc[t_inc])[:, 1]
    for name in sets:
        d = []
        for _ in range(NB):
            i = rng.integers(0, len(yt), len(yt))
            if yt[i].min() != yt[i].max(): d.append(fauc(yt[i], sc[name][i]) - fauc(yt[i], sc['Volume'][i]))
        d = np.array(d)
        rows.append(dict(task=t, model=name, auc=fauc(yt, sc[name]), d_vs_volume=fauc(yt, sc[name]) - fauc(yt, sc['Volume']),
                         lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
C = pd.DataFrame(rows); C.to_csv(W / 'r7_beyond_volume.csv', index=False); print(C.round(3).to_string(index=False))

# D. cohort separability
allp = list(dev) + list(te); yc = np.r_[np.zeros(len(dev)), np.ones(len(te))].astype(int)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
rows = []
for name, X in [('CT-FM components (8)', None), ('Log volume', LV.loc[allp].to_frame().values), ('Clinical variables', T.loc[allp, CLIN].values)]:
    if X is None:
        pipe = make_pipeline(StandardScaler(), PCA(8, random_state=0), LogisticRegression(max_iter=5000)); X = FM.loc[allp].values
    else:
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    p = cross_val_predict(pipe, X, yc, cv=cv, method='predict_proba')[:, 1]
    rows.append(dict(features=name, auc_hn1_vs_development=fauc(yc, p)))
D = pd.DataFrame(rows); D.to_csv(W / 'r7_cohort_separability.csv', index=False); print(D.round(3).to_string(index=False))

# E. excluded vs included (development)
rows = []
for t in ['DM', 'LR', 'OS']:
    for grp, ids in [('Included', [p for p in dev if T.at[p, f'{t}_incl']]), ('Excluded', [p for p in dev if not T.at[p, f'{t}_incl']])]:
        if not ids: continue
        rows.append(dict(task=t, group=grp, n=len(ids), node_positive=(1 - T.loc[ids, 'clin_n_n0']).mean(), t34=T.loc[ids, ['clin_t_t3', 'clin_t_t4']].sum(1).mean(),
                         median_volume_ml=np.exp(LV.loc[ids]).median(),
                         median_age=T.loc[ids, 'clin_age'].median(), median_followup=T.loc[ids, f'{t}_time'].median(),
                         deaths=int(T.loc[ids, 'OS_event'].sum()),
                         centres='; '.join(f'{c} {int((T.loc[ids, "centre"] == c).sum())}' for c in CENTRES)))
E = pd.DataFrame(rows); E.to_csv(W / 'r7_excluded_dev.csv', index=False); print(E.round(2).to_string(index=False))
