"""
Step 5. Non-image baselines with the same splits and prediction format as train.py.
Feature sets (log-transformed sizes, standardised on the training patients):
  area        log largest-slice primary area (what the Mateus PNG silhouette encodes)
  vprim       log primary GTV volume
  vwhole      log primary+nodal volume
  vboth       log primary + log nodal(+1) volumes
  geom        vboth + n_slices + nodal components + spread
  clin        harmonised clinical variables (age, sex, HPV, T, N, subsite, chemo)
  clin_vwhole clin + vwhole
  clin_geom   clin + geom
Loss bce: L2 logistic regression (C=1) on Mateus labels; cox: Cox regression (lifelines, penaliser 0.1),
all patients with follow-up.
  python baselines.py
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from lifelines import CoxPHFitter
from train import split, W

T = pd.read_csv(W / 'table.csv', index_col=0)
G = pd.read_csv(W / 'geometry.csv', index_col=0)
T = T.loc[T.index.intersection(G.index)]
G = G.loc[T.index]
F = pd.DataFrame(index=T.index)
F['area'] = np.log(G.area_max)
F['vprim'] = np.log(G.vol_primary)
F['vnod'] = np.log1p(G.vol_nodal)
F['vwhole'] = np.log(G.vol_whole)
F['nsl'] = G.n_slices
F['ncc'] = G.n_nodal_cc
F['spread'] = G.spread_mm
clin = [c for c in T.columns if c.startswith('clin_')]
F[clin] = T[clin].fillna(T[clin].median())
SETS = {'area': ['area'], 'vprim': ['vprim'], 'vwhole': ['vwhole'], 'vboth': ['vprim', 'vnod'],
        'geom': ['vprim', 'vnod', 'nsl', 'ncc', 'spread'], 'clin': clin,
        'clin_vwhole': clin + ['vwhole'], 'clin_geom': clin + ['vprim', 'vnod', 'nsl', 'ncc', 'spread']}
DESIGNS = [('cohort', [0]), ('cv', [1, 2, 3, 4, 5]), ('loco', [1, 2, 3, 4])]
te = list(T.index[T.dataset == 'MAASTRO'])
(W / 'preds').mkdir(exist_ok=True)
for name, cols in SETS.items():
    for task in ['LR', 'DM', 'OS']:
        for design, folds in DESIGNS:
            for fold in folds:
                for loss in ['bce', 'cox']:
                    out = W / 'preds' / f'base_{name}__{task}__{design}{fold}__s1__{loss}.csv'
                    if out.exists():
                        continue
                    tr, va = split(T, task, design, fold, loss)
                    X = F[cols].astype(float)
                    mu, sd = X.loc[tr].mean(), X.loc[tr].std().replace(0, 1)
                    Z = (X - mu) / sd
                    if loss == 'bce':
                        m = LogisticRegression(C=1.0, max_iter=2000).fit(Z.loc[tr], T.loc[tr, f'{task}_label'])
                        s = m.decision_function(Z)
                    else:
                        d = Z.loc[tr].copy(); d['T'] = T.loc[tr, f'{task}_time']; d['E'] = T.loc[tr, f'{task}_event']
                        m = CoxPHFitter(penalizer=0.1).fit(d, 'T', 'E')
                        s = m.predict_log_partial_hazard(Z).values
                    part = {p: 'train' for p in tr}; part.update({p: 'val' for p in va}); part.update({p: 'test' for p in te})
                    pd.DataFrame({'patient_id': T.index, 'score': s,
                                  'part': [part.get(p, 'none') for p in T.index]}).to_csv(out, index=False)
print('baselines done')
