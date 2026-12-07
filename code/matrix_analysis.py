"""
Step 15b. Analysis of the train x test tumour-definition matrix (matrix2x2.py).
 External (HN1): ensemble of 10 runs per cell (scores z-scored within run and test definition), AUC with bootstrap CI;
   run-level mean and SD; paired effect of the test definition (all GTVs minus primary) for each training definition,
   with bootstrap CI and exact sign-flip permutation P; share of runs in which the effect is positive.
 Internal (Canada): out-of-fold predictions of the five CV folds (each patient predicted once) give the same 2 x 2
   matrix in the development cohort, with 27 distant metastases.
  python matrix_analysis.py -> ../work/matrix2x2_summary.csv
"""
import numpy as np, pandas as pd
from scipy.stats import rankdata
from evaluate import fauc, bauc
from train import W

rng = np.random.default_rng(15)
T = pd.read_csv(W / 'table.csv', index_col=0)
Z = np.load(W / 'matrix2x2_scores.npz', allow_pickle=True); te = list(Z['te_ids'])
R = pd.read_csv(W / 'matrix2x2_runs.csv')
z = lambda s: (s - s.mean()) / (s.std() + 1e-9)


def perm_p(y, a, b, P=20000):
    sw = rng.random((P, len(y))) < .5; pa = np.where(sw, b, a); pb = np.where(sw, a, b)
    def A(S):
        r = rankdata(S, axis=1); n1 = y.sum(); return (r[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
    return (np.abs(A(pb) - A(pa)) >= abs(fauc(y, b) - fauc(y, a)) - 1e-12).mean()


rows = []
for arch in ['ours', 'published']:
    for task in ['DM', 'OS', 'LR']:
        inc = np.array([i for i, p in enumerate(te) if T.at[p, f'{task}_incl']]); y = T.loc[[te[i] for i in inc], f'{task}_label'].values
        bi = rng.integers(0, len(y), (4000, len(y)))
        ens = {}
        for tr in ['primary', 'all']:
            keys = [k[:-len('|te_primary')] for k in Z.files if k.startswith(f'{arch}|{tr}|{task}|') and k.endswith('|te_primary')]
            for td in ['primary', 'all']:
                ens[(tr, td)] = np.mean([z(Z[f'{k}|te_{td}']) for k in keys], 0)[inc]
            # internal out-of-fold (CV folds only)
            oof = {}
            for td in ['primary', 'all']:
                s = {}
                for k in keys:
                    if '|cv' in k:
                        ids = Z[f'{k}|va_ids']; v = z(Z[f'{k}|va_{td}'])
                        s.update(dict(zip(ids, v)))
                oof[td] = pd.Series(s)
            ci = [p for p in oof['primary'].index if T.at[p, f'{task}_incl']]; yc = T.loc[ci, f'{task}_label'].values
            bic = rng.integers(0, len(yc), (4000, len(yc)))
            for td in ['primary', 'all']:
                e = ens[(tr, td)]; b, ok = bauc(y, e, bi)
                rr = R[(R.arch == arch) & (R.task == task) & (R.train == tr)][f'test_{td}']
                bc, okc = bauc(yc, oof[td].loc[ci].values, bic)
                rows.append(dict(arch=arch, task=task, train=tr, test=td, hn1_auc=fauc(y, e), hn1_lo=np.percentile(b[ok], 2.5),
                                 hn1_hi=np.percentile(b[ok], 97.5), run_mean=rr.mean(), run_sd=rr.std(),
                                 canada_oof_auc=fauc(yc, oof[td].loc[ci].values), canada_lo=np.percentile(bc[okc], 2.5),
                                 canada_hi=np.percentile(bc[okc], 97.5), hn1_events=int(y.sum()), canada_events=int(yc.sum())))
            # paired effect of adding nodes at test time, for this training definition
            a, b2 = ens[(tr, 'primary')], ens[(tr, 'all')]
            A1, ok = bauc(y, a, bi); B1, _ = bauc(y, b2, bi); d = (B1 - A1)[ok]
            rr = R[(R.arch == arch) & (R.task == task) & (R.train == tr)]
            ac, bc_ = oof['primary'].loc[ci].values, oof['all'].loc[ci].values
            Ac, okc = bauc(yc, ac, bic); Bc, _ = bauc(yc, bc_, bic); dc = (Bc - Ac)[okc]
            rows.append(dict(arch=arch, task=task, train=tr, test='all minus primary', hn1_auc=fauc(y, b2) - fauc(y, a),
                             hn1_lo=np.percentile(d, 2.5), hn1_hi=np.percentile(d, 97.5), hn1_perm_p=perm_p(y, a, b2),
                             runs_positive=(rr.test_all > rr.test_primary).mean(),
                             canada_oof_auc=fauc(yc, bc_) - fauc(yc, ac), canada_lo=np.percentile(dc, 2.5), canada_hi=np.percentile(dc, 97.5),
                             canada_perm_p=perm_p(yc, ac, bc_)))
S = pd.DataFrame(rows); S.to_csv(W / 'matrix2x2_summary.csv', index=False)
pd.set_option('display.width', 250); print(S.round(3).to_string(index=False))
