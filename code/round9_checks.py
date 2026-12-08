"""
Checks added in revision 9 (exploratory).
  A. Nodal-stage and nodal-contour baselines in HN1: AUC of the N category, of a nodal-contour indicator and of
     N category + log volume (fitted in development); and whether the masks-only or 3D CNN score adds to
     N category + log volume (paired bootstrap difference), in all HN1 patients and in node-positive patients.
  B. The same single-variable baselines in development, as within-centre AUCs (leave-one-centre-out has no
     fitted parameters for a single variable, so the raw value is used).
  C. Clinical baseline variants: clinical + volume without the chemotherapy variable, and clinical + volume
     restricted to patients with known HPV status in both cohorts.
  python round9_checks.py -> ../work/r9_*.csv
"""
import numpy as np, pandas as pd
from fusion_model import T, G, dev, te, W, fit, CLIN, cnn_feature
from evaluate import fauc


def sauc(y, s, g):
    """Within-centre AUC (as in round5_loco.py): concordant case-control pairs from the same centre."""
    num = den = 0.0
    for c in np.unique(g):
        yc, sc = y[g == c], s[g == c]; a, b = sc[yc == 1], sc[yc == 0]
        if len(a) and len(b):
            num += (a[:, None] > b[None]).sum() + 0.5 * (a[:, None] == b[None]).sum(); den += len(a) * len(b)
    return num / den


rng = np.random.default_rng(91); NB = 2000
LV = np.log(G.loc[T.index, 'vol_whole']).rename('logvol')
NCAT = (T.clin_n_n1 + 2 * T.clin_n_n2 + 3 * T.clin_n_n3).rename('ncat')
NCONT = (G.loc[T.index, 'vol_nodal'] > 0).astype(int).rename('nodal_contour')


def boot(y, a, b=None):
    out = []
    for _ in range(NB):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max(): out.append(fauc(y[i], a[i]) - (fauc(y[i], b[i]) if b is not None else 0))
    return np.percentile(out, [2.5, 97.5])


rowsA, rowsB, rowsC = [], [], []
for t in ['DM', 'LR', 'OS']:
    d_inc = [p for p in dev if T.at[p, f'{t}_incl']]; t_inc = [p for p in te if T.at[p, f'{t}_incl']]
    yd = T.loc[d_inc, f'{t}_label'].values.astype(int)
    sc = {}
    for v, name in [('c_mask3d', 'masks only'), ('m6_whole_ctx', '3D CNN')]:
        dc, tc = cnn_feature(t, v); sc[name] = pd.concat([dc, pd.concat(tc.values(), axis=1).mean(1)])
    X0 = pd.concat([NCAT, LV], axis=1)
    sets = {'N category': NCAT.to_frame(), 'Nodal contour present': NCONT.to_frame(), 'N category + volume': X0,
            'N category + volume + masks-only CNN': pd.concat([X0, sc['masks only'].rename('cnn')], axis=1),
            'N category + volume + 3D CNN': pd.concat([X0, sc['3D CNN'].rename('cnn')], axis=1)}
    pred = {n: pd.Series(fit(X.loc[d_inc], yd).predict_proba(X.loc[te])[:, 1], index=te) for n, X in sets.items()}
    for sub, ids in [('All HN1', t_inc), ('Node-positive HN1', [p for p in t_inc if T.at[p, 'clin_n_n0'] == 0])]:
        y = T.loc[ids, f'{t}_label'].values.astype(int)
        for n in sets:
            if sub != 'All HN1' and n in ('N category', 'Nodal contour present'): continue
            s = pred[n].loc[ids].values; lo, hi = boot(y, s)
            r = dict(task=t, subset=sub, model=n, n=len(y), events=int(y.sum()), auc=fauc(y, s), lo=lo, hi=hi)
            if '+ masks' in n or '+ 3D' in n:
                b = pred['N category + volume'].loc[ids].values; r['d_vs_ncat_vol'] = fauc(y, s) - fauc(y, b)
                r['d_lo'], r['d_hi'] = boot(y, s, b)
            rowsA.append(r)
    # B. development, within centre
    g = T.loc[d_inc, 'centre'].values
    for n, s in [('N category', NCAT), ('Nodal contour present', NCONT), ('Log whole-disease volume', LV)]:
        v = s.loc[d_inc].values.astype(float); bs = []
        for _ in range(NB):
            i = np.concatenate([rng.choice(np.where(g == c)[0], (g == c).sum()) for c in np.unique(g)])
            bs.append(sauc(yd[i], v[i], g[i]))
        rowsB.append(dict(task=t, model=n, within_centre_auc=sauc(yd, v, g), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                          n=len(yd), events=int(yd.sum())))
    # C. clinical baseline variants
    yt = T.loc[t_inc, f'{t}_label'].values.astype(int)
    noch = [c for c in CLIN if c != 'clin_concurrent_chemo']
    for n, cols, dd, tt in [('Clinical + volume', CLIN, d_inc, t_inc), ('Clinical + volume, no chemotherapy', noch, d_inc, t_inc),
                            ('Clinical + volume, known HPV only', CLIN, [p for p in d_inc if T.at[p, 'clin_hpv_unknown'] == 0],
                             [p for p in t_inc if T.at[p, 'clin_hpv_unknown'] == 0])]:
        X = pd.concat([T[cols], LV], axis=1); yy = T.loc[dd, f'{t}_label'].values.astype(int); y2 = T.loc[tt, f'{t}_label'].values.astype(int)
        s = fit(X.loc[dd], yy).predict_proba(X.loc[tt])[:, 1]; lo, hi = boot(y2, s)
        rowsC.append(dict(task=t, model=n, n_dev=len(dd), events_dev=int(yy.sum()), n_hn1=len(tt), events_hn1=int(y2.sum()), auc=fauc(y2, s), lo=lo, hi=hi))
for nm, R in [('r9_nodal_baselines', rowsA), ('r9_dev_stage_baselines', rowsB), ('r9_clinical_variants', rowsC)]:
    D = pd.DataFrame(R); D.to_csv(W / f'{nm}.csv', index=False); print(nm); print(D.round(3).to_string(index=False))

# D. stand-alone CIs of the published network on rebuilt HN1 slices (faithful rebuild, dilation 1 as in rf_contrast.csv)
from rebuild_faithful import build_faithful, released, score
from evaluate import bauc
hn = [p for p in te if released(p) is not None]; rowsD = []
for t in ['DM', 'LR', 'OS']:
    inc = [p for p in hn if T.at[p, f'{t}_incl']]; y = T.loc[inc, f'{t}_label'].values.astype(int)
    bi = rng.integers(0, len(y), (4000, len(y)))
    for which in ['primary', 'all']:
        s = np.asarray(score([build_faithful(p, which, 1) for p in inc], t)); A, ok = bauc(y, s, bi)
        rowsD.append(dict(task=t, rebuilt=which, n=len(y), events=int(y.sum()), auc=fauc(y, s), lo=np.percentile(A[ok], 2.5), hi=np.percentile(A[ok], 97.5)))
D = pd.DataFrame(rowsD); D.to_csv(W / 'r9_rebuilt_ci.csv', index=False); print(D.round(3).to_string(index=False))
