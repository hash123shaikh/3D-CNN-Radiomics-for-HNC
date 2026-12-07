"""
Leave-one-centre-out validation within the development cohort (revision 5).
Networks (3D whole-disease, 3D masks only; seeds 1-3; fixed 80 epochs, final epoch) trained on three Canadian centres and
applied to the fourth. Scores are averaged over seeds. The clinical model with whole-disease volume, and logistic models
of nodal and of whole-disease volume alone, are fitted the same way. Reported: within-centre (stratified) AUC over the
four held-out centres, i.e. the share of concordant case-control pairs among pairs from the same held-out centre, which
needs no rescaling of scores across centres; AUC per centre; and the HN1 AUC of the 12-network LOCO ensemble.
(Revision 5 pooled scores z-scored within each centre; revision 7 replaced this by the stratified AUC.)
  python round5_loco.py -> ../work/r5_loco.csv
"""
import numpy as np, pandas as pd
from train import CENTRES
from fusion_model import T, G, dev, te, W, fit, CLIN
from evaluate import fauc


def sauc(y, s, g):
    """Within-centre AUC: concordant (ties 1/2) case-control pairs over all case-control pairs from the same centre."""
    num = den = 0.0
    for c in np.unique(g):
        yc, sc = y[g == c], s[g == c]; a, b = sc[yc == 1], sc[yc == 0]
        if len(a) and len(b):
            num += (a[:, None] > b[None]).sum() + 0.5 * (a[:, None] == b[None]).sum(); den += len(a) * len(b)
    return num / den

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
            o = pd.concat([o, P[va]]); ext.append((P[te] - mu) / sd)
        oof[name] = o; e = pd.concat(ext, axis=1).mean(1)
        t_inc = [p for p in te if T.at[p, f'{t}_incl']]
        rows.append(dict(task=t, model=name, analysis='HN1, leave-one-centre-out ensemble', auc=fauc(T.loc[t_inc, f'{t}_label'].values, e[t_inc].values)))
    LV = np.log(G.loc[T.index, 'vol_whole']).rename('logvol'); LN = np.log1p(G.loc[T.index, 'vol_nodal']).rename('lognvol')
    for name, X in [('Clinical + volume', pd.concat([T[CLIN], LV], axis=1)), ('Whole-disease volume', LV.to_frame()), ('Nodal volume', LN.to_frame())]:
        o = pd.Series(dtype=float)
        for c in CENTRES:
            tr = [p for p in d_inc if T.at[p, 'centre'] != c]; va = [p for p in d_inc if T.at[p, 'centre'] == c]
            m = fit(X.loc[tr], T.loc[tr, f'{t}_label'].values); o = pd.concat([o, pd.Series(m.predict_proba(X.loc[va])[:, 1], index=va)])
        oof[name] = o
    for name, o in oof.items():
        y = T.loc[o.index, f'{t}_label'].values.astype(int); g = T.loc[o.index, 'centre'].values; sv = o.values
        b = []
        for _ in range(2000):   # bootstrap stratified by centre
            i = np.concatenate([rng.choice(np.where(g == c)[0], (g == c).sum()) for c in CENTRES]); b.append(sauc(y[i], sv[i], g[i]))
        rows.append(dict(task=t, model=name, analysis='Development, within held-out centres', auc=sauc(y, sv, g),
                         lo=np.nanpercentile(b, 2.5), hi=np.nanpercentile(b, 97.5), events=int(y.sum()), n=len(y)))
        for c in CENTRES:
            ii = [p for p in o.index if T.at[p, 'centre'] == c]; yc = T.loc[ii, f'{t}_label'].values
            rows.append(dict(task=t, model=name, analysis=f'Held-out centre {c}', auc=fauc(yc, o[ii].values) if 0 < yc.sum() < len(yc) else np.nan, events=int(yc.sum()), n=len(yc)))
R = pd.DataFrame(rows); R.to_csv(W / 'r5_loco.csv', index=False); print(R.round(3).to_string(index=False))
