"""
Step 8. Linear probes on frozen foundation-model embeddings, same splits/prediction format as train.py.
PCA (fit on training patients, 16 components) -> L2 logistic regression (bce) or penalised Cox (cox).
Also '<fm>+vwhole': embedding PCs + log whole-tumour volume.
  python fm_models.py
"""
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from lifelines import CoxPHFitter
from train import split, W

T = pd.read_csv(W / 'table.csv', index_col=0)
G = pd.read_csv(W / 'geometry.csv', index_col=0)
T = T.loc[T.index.intersection(G.index)]
te = list(T.index[T.dataset == 'MAASTRO'])
DESIGNS = [('cohort', [0]), ('cv', [1, 2, 3, 4, 5]), ('loco', [1, 2, 3, 4])]
for f in sorted(W.glob('fm_*.npz')):
    d = np.load(f); name = f.stem
    X = pd.DataFrame(d['X'], index=d['ids']).loc[T.index]
    for with_vol in [False, True]:
        tag = name + ('+vwhole' if with_vol else '')
        for task in ['LR', 'DM', 'OS']:
            for design, folds in DESIGNS:
                for fold in folds:
                    for loss in ['bce', 'cox']:
                        out = W / 'preds' / f'{tag}__{task}__{design}{fold}__s1__{loss}.csv'
                        if out.exists():
                            continue
                        tr, va = split(T, task, design, fold, loss)
                        mu, sd = X.loc[tr].mean(), X.loc[tr].std().replace(0, 1)
                        pca = PCA(16, random_state=0).fit((X.loc[tr] - mu) / sd)
                        Z = pd.DataFrame(pca.transform((X - mu) / sd), index=T.index)
                        Z = Z / Z.loc[tr].std()
                        if with_vol:
                            v = np.log(G.loc[T.index, 'vol_whole'])
                            Z['vol'] = (v - v.loc[tr].mean()) / v.loc[tr].std()
                        Z.columns = [str(c) for c in Z.columns]
                        if loss == 'bce':
                            s = LogisticRegression(C=0.1, max_iter=3000).fit(Z.loc[tr], T.loc[tr, f'{task}_label']).decision_function(Z)
                        else:
                            dd = Z.loc[tr].copy(); dd['T'] = T.loc[tr, f'{task}_time']; dd['E'] = T.loc[tr, f'{task}_event']
                            s = CoxPHFitter(penalizer=0.5).fit(dd, 'T', 'E').predict_log_partial_hazard(Z).values
                        part = {p: 'train' for p in tr}; part.update({p: 'val' for p in va}); part.update({p: 'test' for p in te})
                        pd.DataFrame({'patient_id': T.index, 'score': s,
                                      'part': [part.get(p, 'none') for p in T.index]}).to_csv(out, index=False)
    print('fm probes done', name, flush=True)
