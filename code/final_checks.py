"""
Step 12. Remaining checks (no further external cohort is available).
 (a) Paired bootstrap on HN1: the published Mateus CNN (released weights, released PNGs) vs our models, same patients.
 (b) Internal-external validation of the extent (Feret) model: leave-one-centre-out over all five centres
     (HGJ, CHUS, HMR, CHUM, HN1), Cox on DM time, compared with N stage and whole-disease volume.
 (c) Multiplicity: Benjamini-Hochberg and Holm adjustment of the incremental-value p-values (p_add) of all
     image/foundation models in results.csv, per endpoint.
  python final_checks.py -> ../work/final_paired.csv, final_loco_extent.csv, final_multiplicity.csv
"""
import numpy as np, pandas as pd, torch, pathlib
from PIL import Image
from lifelines import CoxPHFitter
from statsmodels.stats.multitest import multipletests
from evaluate import fauc, bauc
from train import W, cindex
import published_cnn as PC

rng = np.random.default_rng(12)
T = pd.read_csv(W / 'table.csv', index_col=0)
G = pd.read_csv(W / 'geometry.csv', index_col=0).join(pd.read_csv(W / 'geometry2.csv', index_col=0))
T = T.loc[T.index.intersection(G.index)]; G = G.loc[T.index]


def ens(model, task, design, loss='bce', ids=None):
    fs = list((W / 'preds').glob(f'{model}__{task}__{design}*__{loss}.csv'))
    S = pd.concat([pd.read_csv(f, index_col=0).loc[ids, 'score'] for f in fs], axis=1)
    return ((S - S.mean()) / S.std()).mean(1)


# (a) paired comparison with the published model
ids = [p for p in T.index[T.dataset == 'MAASTRO'] if (PC.R / 'pre-processed' / 'maastro_c' / f'{p}.png').exists()]
img = np.stack([np.array(Image.open(PC.R / 'pre-processed' / 'maastro_c' / f'{p}.png')) for p in ids]).astype(np.float32) / 255
ck = {'DM': 'model_dm_689.pth.tar', 'OS': 'model_os_1341.pth.tar', 'LR': 'model_lrf_2340.pth.tar'}
X = pd.DataFrame(index=T.index); X['feret'] = G.feret / 10
X['N'] = T.clin_n_n1 + 2 * T.clin_n_n2 + 3 * T.clin_n_n3
dev = T.index[T.dataset == 'HNPET']
d = X.loc[dev, ['feret']].assign(t=T.loc[dev, 'DM_time'], e=T.loc[dev, 'DM_event']).dropna()
feret_risk = CoxPHFitter(penalizer=.01).fit(d, 't', 'e').predict_log_partial_hazard(X.loc[ids, ['feret']])
comp = {'DM': [('whole-disease volume', 'base_vwhole', 'cv'), ('clinical + volume', 'base_clin_vwhole', 'cv'),
               ('3D all-GTV masks CNN', 'm6_whole_mask', 'cv')],
        'OS': [('whole-disease volume', 'base_vwhole', 'cv'), ('clinical + volume', 'base_clin_vwhole', 'cv'),
               ('3D all-GTV + context CNN', 'm6_whole_ctx', 'cv')],
        'LR': [('whole-disease volume', 'base_vwhole', 'cv'), ('clinical', 'base_clin', 'cv'),
               ('clinical + volume', 'base_clin_vwhole', 'cv')]}
rows = []
for task in ['DM', 'OS', 'LR']:
    m = PC.load(ck[task])
    with torch.no_grad():
        pub = pd.Series(m(torch.tensor(img)[:, None]).numpy(), index=ids)
    inc = [p for p in ids if T.at[p, f'{task}_incl']]; y = T.loc[inc, f'{task}_label'].values
    bi = rng.integers(0, len(y), (4000, len(y)))
    bp, ok0 = bauc(y, pub[inc].values, bi)
    cands = [(n, ens(mo, task, de, ids=ids)) for n, mo, de in comp[task]]
    if task == 'DM':
        cands.insert(0, ('Feret extent (all GTVs)', feret_risk))
    for name, s in cands:
        bs, ok = bauc(y, s[inc].values, bi); dd = (bs - bp)[ok & ok0]
        rows.append(dict(task=task, model=name, auc=fauc(y, s[inc].values), published_auc=fauc(y, pub[inc].values),
                         delta=fauc(y, s[inc].values) - fauc(y, pub[inc].values), lo=np.percentile(dd, 2.5),
                         hi=np.percentile(dd, 97.5), p_two_sided=min(1, 2 * min((dd <= 0).mean(), (dd >= 0).mean())),
                         n=len(y), events=int(y.sum())))
P = pd.DataFrame(rows); P.to_csv(W / 'final_paired.csv', index=False); print(P.round(3).to_string(index=False))

# (b) leave-one-centre-out, five centres, DM
X['lwhole'] = np.log(G.vol_whole); X['Tst'] = T.clin_t_t2 + 2 * T.clin_t_t3 + 3 * T.clin_t_t4
MODELS = {'N stage': ['N'], 'whole volume': ['lwhole'], 'Feret extent': ['feret'], 'T+N+volume': ['Tst', 'N', 'lwhole'],
          'T+N+volume+Feret': ['Tst', 'N', 'lwhole', 'feret']}
rows = []; pooled = {k: [] for k in MODELS}
for c in ['HGJ', 'CHUS', 'HMR', 'CHUM', 'HN1']:
    tr = T.index[T.centre != c]; te = T.index[T.centre == c]
    fu = [p for p in te if pd.notna(T.at[p, 'DM_time'])]
    inc = [p for p in te if T.at[p, 'DM_incl']]; y = T.loc[inc, 'DM_label'].values
    for k, cols in MODELS.items():
        d = X.loc[tr, cols].assign(t=T.loc[tr, 'DM_time'], e=T.loc[tr, 'DM_event'], s=T.loc[tr, 'centre']).dropna()
        f = CoxPHFitter(penalizer=.01).fit(d, 't', 'e', strata=['s'])
        r = f.predict_log_partial_hazard(X.loc[te, cols])
        pooled[k].append(pd.DataFrame({'r': r[fu], 't': T.loc[fu, 'DM_time'], 'e': T.loc[fu, 'DM_event'], 'c': c}))
        rows.append(dict(held_out=c, model=k, n=len(fu), events=int(T.loc[fu, 'DM_event'].sum()),
                         cindex=cindex(T.loc[fu, 'DM_time'], T.loc[fu, 'DM_event'], r[fu]),
                         auc2y=fauc(y, r[inc].values) if 0 < y.sum() < len(y) else np.nan))
L = pd.DataFrame(rows)
# pooled out-of-centre C-index (within-centre comparable pairs only) with centre-cluster bootstrap
for k in MODELS:
    D = pd.concat(pooled[k]); cs = D.c.unique()
    def cw(Dx):
        num = den = 0
        for _, g in Dx.groupby('c'):
            t, e, r = g.t.values, g.e.values, g.r.values
            for i in np.where(e == 1)[0]:
                j = t > t[i]; den += j.sum(); num += (r[i] > r[j]).sum() + .5 * (r[i] == r[j]).sum()
        return num / den
    bs = [cw(pd.concat([D[D.c == cc].assign(c=f'{cc}{i}') for i, cc in enumerate(rng.choice(cs, len(cs)))])) for _ in range(300)]
    L = pd.concat([L, pd.DataFrame([dict(held_out='pooled (within-centre pairs)', model=k, n=len(D), events=int(D.e.sum()),
                                         cindex=cw(D), cidx_lo=np.percentile(bs, 2.5), cidx_hi=np.percentile(bs, 97.5))])])
L.to_csv(W / 'final_loco_extent.csv', index=False); print(L.round(3).to_string(index=False))

# (c) multiplicity
R = pd.read_csv(W / 'results.csv'); R = R[~R.model.str.startswith('base_')].copy()
out = []
for t, g in R.groupby('task'):
    g = g.dropna(subset=['p_add']).copy()
    g['p_bh'] = multipletests(g.p_add, method='fdr_bh')[1]; g['p_holm'] = multipletests(g.p_add, method='holm')[1]
    out.append(g)
M = pd.concat(out)[['model', 'task', 'design', 'loss', 'auc_ens', 'p_add', 'b_add', 'p_bh', 'p_holm']]
M.to_csv(W / 'final_multiplicity.csv', index=False)
print('tests per task', M.groupby('task').size().to_dict())
print(M.sort_values('p_add').groupby('task').head(4).round(4).to_string(index=False))
