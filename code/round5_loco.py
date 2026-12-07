"""
Leave-one-centre-out validation within the development cohort (revision 5).
Networks (3D whole-disease, 3D masks only; seeds 1-3; fixed 80 epochs, final epoch) trained on three Canadian centres and
applied to the fourth. Scores are averaged over seeds and z-scored within each held-out centre. The clinical model with
whole-disease volume is fitted the same way. Reported: pooled AUC over the four held-out centres, AUC per centre,
and the HN1 AUC of the 12-network leave-one-centre-out ensemble.
  python round5_loco.py -> ../work/r5_loco.csv
"""
import numpy as np, pandas as pd
from train import CENTRES
from fusion_model import T, G, dev, te, W, fit, CLIN
from evaluate import fauc, bauc

rng = np.random.default_rng(52)
rows = []
for t in ['DM', 'LR', 'OS']:
    d_inc = [p for p in dev if T.at[p, f'{t}_incl']]
    oof = {}
    for name, v in [('3D CNN', 'm6_whole_ctx'), ('3D CNN, masks only', 'c_mask3d')]:
        o, ext = pd.Series(dtype=float), []
        for f, c in enumerate(CENTRES, 1):
            P = pd.concat([pd.read_csv(W / 'preds' / f'{v}__{t}__loco{f}__s{s}__bce__last.csv', index_col=0).score for s in (1, 2, 3)], axis=1).mean(1)
            va = [p for p in d_inc if T.at[p, 'centre'] == c]; mu, sd = P[va].mean(), P[va].std()
            o = pd.concat([o, (P[va] - mu) / sd]); ext.append((P[te] - mu) / sd)
        oof[name] = o; e = pd.concat(ext, axis=1).mean(1)
        t_inc = [p for p in te if T.at[p, f'{t}_incl']]
        rows.append(dict(task=t, model=name, analysis='HN1, leave-one-centre-out ensemble', auc=fauc(T.loc[t_inc, f'{t}_label'].values, e[t_inc].values)))
    X = pd.DataFrame(T[CLIN]); X['logvol'] = np.log(G.loc[T.index, 'vol_whole'])
    o = pd.Series(dtype=float)
    for c in CENTRES:
        tr = [p for p in d_inc if T.at[p, 'centre'] != c]; va = [p for p in d_inc if T.at[p, 'centre'] == c]
        m = fit(X.loc[tr], T.loc[tr, f'{t}_label'].values); s = pd.Series(m.predict_proba(X.loc[va])[:, 1], index=va)
        o = pd.concat([o, (s - s.mean()) / s.std()])
    oof['Clinical + volume'] = o
    for name, o in oof.items():
        y = T.loc[o.index, f'{t}_label'].values; bi = rng.integers(0, len(y), (2000, len(y))); b, ok = bauc(y, o.values, bi)
        rows.append(dict(task=t, model=name, analysis='Development, pooled over held-out centres', auc=fauc(y, o.values),
                         lo=np.percentile(b[ok], 2.5), hi=np.percentile(b[ok], 97.5), events=int(y.sum()), n=len(y)))
        for c in CENTRES:
            ii = [p for p in o.index if T.at[p, 'centre'] == c]; yc = T.loc[ii, f'{t}_label'].values
            rows.append(dict(task=t, model=name, analysis=f'Held-out centre {c}', auc=fauc(yc, o[ii].values) if 0 < yc.sum() < len(yc) else np.nan, events=int(yc.sum()), n=len(yc)))
R = pd.DataFrame(rows); R.to_csv(W / 'r5_loco.csv', index=False); print(R.round(3).to_string(index=False))
