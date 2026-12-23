"""
Protocol v2, candidates C4 (v2rad) and C5 (v2radc = C4 after ComBat by centre): elastic-net logistic regression on
standardised radiomics + clinical + log whole-disease volume; C and l1_ratio chosen by inner 5-fold CV (AUC).
HN1 is sealed: HN1 outcome columns are blanked on loading; HN1 predictions are saved, no HN1 metric is computed.
  python v2_radmodel.py -> ../work/v2/rad_{oof,hn1,dev_auc}.csv
"""
import zlib, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from train import W, split

GRID = {'logisticregression__C': [.01, .03, .1, .3, 1], 'logisticregression__l1_ratio': [.2, .5, .8]}
TASKS = ['DM', 'LR', 'OS']


def load():
    T = pd.read_csv(W / 'table.csv', index_col=0); G = pd.read_csv(W / 'geometry.csv', index_col=0)
    T = T.loc[T.index.intersection(G.index)]
    hid = [f'{t}_{c}' for t in TASKS for c in ('label', 'event', 'time')]
    T[hid] = T[hid].astype(float); T.loc[T.dataset == 'MAASTRO', hid] = np.nan
    R = pd.read_csv(W / 'v2' / 'radiomics.csv', index_col=0).loc[T.index]; R = R.loc[:, R.std() > 1e-12]
    from neuroCombat import neuroCombat
    centre = T.centre.where(T.dataset == 'HNPET', 'MAASTRO')
    assert centre.nunique() == 5, centre.unique()
    H = neuroCombat(dat=R.T.values, covars=pd.DataFrame({'centre': centre.values}), batch_col='centre')['data'].T
    C = pd.DataFrame(H, R.index, R.columns); assert np.isfinite(C.values).all() and np.isfinite(R.values).all()
    base = T[[c for c in T if c.startswith('clin_')]].assign(logvol=np.log(G.loc[T.index, 'vol_whole']))
    return T, {'v2rad': R.join(base), 'v2radc': C.join(base)}


def one(X, T, task, tr, ev):
    warnings.filterwarnings('ignore')
    m = make_pipeline(StandardScaler(), LogisticRegression(penalty='elasticnet', solver='saga', max_iter=3000, tol=1e-3, random_state=0))
    g = GridSearchCV(m, GRID, cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring='roc_auc')
    g.fit(X.loc[tr], T.loc[tr, f'{task}_label'].astype(int))
    lr = g.best_estimator_[-1]
    return pd.Series(g.predict_proba(X.loc[ev])[:, 1], ev), g.best_params_, int(lr.n_iter_[0])


if __name__ == '__main__':
    T, XS = load(); te = list(T.index[T.dataset == 'MAASTRO']); plan = []
    for v in XS:
        for t in TASKS:
            plan += [(v, t, 'cv', k, *split(T, t, 'cv', k, 'bce')) for k in range(1, 6)]
            plan += [(v, t, 'loco', k, *split(T, t, 'loco', k, 'bce')) for k in range(1, 5)]
            d = [p for p in T.index[T.dataset == 'HNPET'] if T.at[p, f'{t}_incl']]; plan.append((v, t, 'full', 0, d, te))
    res = Parallel(n_jobs=10, verbose=1)(delayed(one)(XS[v], T, t, tr, ev) for v, t, _, _, tr, ev in plan)
    oof, hn1, rows = {}, {}, []
    for v in XS:
        for t in TASKS:
            sel = {d: [(p, r) for p, r in zip(plan, res) if p[:3] == (v, t, d)] for d in ('cv', 'loco', 'full')}
            s = pd.concat([r[0] for _, r in sel['cv']]); assert s.index.is_unique; oof[f'{t}|{v}'] = s
            hn1[f'{t}|{v}'] = sel['full'][0][1][0]
            row = dict(task=t, model=v, n=len(s), events=int(T.loc[s.index, f'{t}_label'].sum()), cv_auc=roc_auc_score(T.loc[s.index, f'{t}_label'], s))
            for p, r in sel['loco']:
                y = T.loc[p[5], f'{t}_label']; row[f'loco{p[3]}_auc'] = roc_auc_score(y, r[0]) if y.nunique() == 2 else np.nan
            row['max_n_iter'] = max(r[2] for d in sel.values() for _, r in d); rows.append(row)
    pd.DataFrame(oof).to_csv(W / 'v2' / 'rad_oof.csv'); pd.DataFrame(hn1).to_csv(W / 'v2' / 'rad_hn1.csv')
    D = pd.DataFrame(rows); D.to_csv(W / 'v2' / 'rad_dev_auc.csv', index=False); print(D.round(3).to_string(index=False))
