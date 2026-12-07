"""
Step 6. Evaluate every prediction set in work/preds on the external HN1 cohort.

For each (model, task, design, loss):
  auc_mean   mean test AUC over runs (folds x seeds; Mateus reports this for CV)
  auc_ens    AUC of the ensemble (mean of per-run z-scored test scores), with 95% bootstrap CI
  cidx_ens   Harrell's C-index of the ensemble on all HN1 patients with follow-up (censored kept)
  rho_vol    Spearman correlation of the ensemble score with log whole-tumour volume (size dependence)
  p_add      likelihood-ratio p-value on HN1 for adding the ensemble score to log whole-tumour volume
             (logistic regression on the Mateus labels): does the image carry signal beyond size?
  d_auc_vol  paired bootstrap Delta-AUC (ensemble - whole-volume baseline of the same design), 95% CI
  python evaluate.py   -> ../work/results.csv
"""
import re
from collections import defaultdict
import numpy as np, pandas as pd
from scipy.stats import spearmanr, chi2
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm
from train import W, cindex
from scipy.stats import rankdata


def fauc(y, s):
    """AUC via Mann-Whitney ranks (ties averaged) = roc_auc_score."""
    y = np.asarray(y); r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def bauc(y, s, idx):
    """Bootstrap AUCs for an index matrix (B x n), vectorised."""
    Y = y[idx]; S = s[idx]; R = rankdata(S, axis=1)
    n1 = Y.sum(1); n0 = Y.shape[1] - n1; ok = (n1 > 0) & (n0 > 0)
    a = ((R * Y).sum(1) - n1 * (n1 + 1) / 2) / np.where(ok, n1 * n0, 1)
    return a, ok

RNG = np.random.default_rng(7)
T = pd.read_csv(W / 'table.csv', index_col=0)
G = pd.read_csv(W / 'geometry.csv', index_col=0)
te_all = [p for p in T.index[T.dataset == 'MAASTRO'] if p in G.index]
logv = np.log(G.vol_whole)


def z(s):
    return (s - s.mean()) / (s.std() + 1e-9)


def load_groups():
    g = defaultdict(list)
    for f in (W / 'preds').glob('*.csv'):
        m = re.match(r'(.+?)__(LR|DM|OS)__(cohort|cv|loco)(\d+)__s(\d+)__(bce|cox)\.csv', f.name)
        if m:
            g[(m[1], m[2], m[3], m[6])].append(f)
    return g


def boot_idx(n, B=1000):
    return RNG.integers(0, n, (B, n))


def main():
    groups = load_groups()
    ens = {}
    for k, files in groups.items():
        S = pd.concat([z(pd.read_csv(f, index_col=0).loc[te_all, 'score']).rename(f.stem) for f in files], axis=1)
        ens[k] = (S, S.mean(1))
    rows = []
    for (model, task, design, loss), (S, e) in ens.items():
        inc = [p for p in te_all if T.at[p, f'{task}_incl']]
        y = T.loc[inc, f'{task}_label'].values
        runs = [fauc(y, S.loc[inc, c].values) for c in S.columns]
        auc = fauc(y, e.loc[inc].values)
        bi = boot_idx(len(inc))
        ev = e.loc[inc].values
        ba, ok = bauc(y, ev, bi); bs = ba[ok]
        fu = [p for p in te_all if pd.notna(T.at[p, f'{task}_time'])]
        ci = cindex(T.loc[fu, f'{task}_time'], T.loc[fu, f'{task}_event'], e.loc[fu])
        rho = spearmanr(e.loc[inc], logv.loc[inc]).correlation
        # LR test: label ~ logvol  vs  label ~ logvol + score   (on HN1)
        X0 = sm.add_constant(logv.loc[inc].values)
        X1 = np.column_stack([X0, z(e.loc[inc]).values])
        try:
            l0 = sm.Logit(y, X0).fit(disp=0).llf; f1 = sm.Logit(y, X1).fit(disp=0); l1 = f1.llf
            p_add = chi2.sf(2 * (l1 - l0), 1); b_add = f1.params[-1]
        except Exception:
            p_add = b_add = np.nan
        base = ens.get(('base_vwhole', task, design, 'bce'))
        if base is not None and model != 'base_vwhole':
            bv = base[1].loc[inc].values
            bb, _ = bauc(y, bv, bi); d = (ba - bb)[ok]
            dauc = (auc - fauc(y, bv), *np.percentile(d, [2.5, 97.5]))
        else:
            dauc = (np.nan, np.nan, np.nan)
        rows.append(dict(model=model, task=task, design=design, loss=loss, n_runs=S.shape[1],
                         auc_mean=np.mean(runs), auc_min=np.min(runs), auc_max=np.max(runs),
                         auc_ens=auc, auc_lo=np.percentile(bs, 2.5), auc_hi=np.percentile(bs, 97.5),
                         cidx_ens=ci, rho_vol=rho, p_add=p_add, b_add=b_add,
                         d_auc_vol=dauc[0], d_lo=dauc[1], d_hi=dauc[2], n=len(inc), events=int(y.sum())))
    R = pd.DataFrame(rows).sort_values(['task', 'design', 'loss', 'auc_ens'], ascending=[True, True, True, False])
    R.to_csv(W / 'results.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
    print(R.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
