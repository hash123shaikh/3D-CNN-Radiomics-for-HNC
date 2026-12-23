"""
Protocol v2, final test on HN1 (PROTOCOL_v2.md). The only v2 script that reads HN1 outcomes. Run once.
It refuses to run unless selection.json, the frozen HN1 predictions and this script are committed in git unchanged,
and refuses to run again once results exist. It fits nothing.
  Primary    per endpoint: final model vs clinical + volume, paired bootstrap (4,000 resamples) AUC difference, 95% CI,
             two-sided P, Holm-adjusted over 3 endpoints; equivalence margin +-0.05.
  Secondary  every candidate and clinical + volume: AUC, C-index, calibration intercept and slope, Brier score.
  python v2_final_eval.py --dry-run   random made-up outcomes, nothing saved: tests the code without opening HN1
  python v2_final_eval.py             -> ../work/v2/final_{primary,secondary}.csv, copied to results/v2_final_*
"""
import argparse, json, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy.stats import rankdata
from train import W, cindex
from v2_select import BASE, FILES, REPO, SIMPLEST_FIRST, TASKS, V2, sha

B = 4000; MARGIN = 0.05; SEED = 2
OUT = ['final_primary.csv', 'final_secondary.csv']


def check_frozen():
    """Selection, frozen predictions and this script must equal the versions committed at HEAD."""
    pairs = [(V2 / f, f'results/v2_{f}') for f in FILES] + [(Path(__file__), 'code/v2_final_eval.py')]
    for p, g in pairs:
        r = subprocess.run(['git', '-C', str(REPO), 'show', f'HEAD:./{g}'], capture_output=True)
        if r.returncode: sys.exit(f'refused: {g} is not committed')
        if r.stdout != p.read_bytes(): sys.exit(f'refused: {p} differs from the committed {g}')
    S = json.load(open(V2 / 'selection.json'))
    if sha(V2 / 'hn1_frozen.csv') != S['hn1_frozen_sha256']: sys.exit('refused: frozen HN1 predictions do not match selection.json')
    return S


def outcomes(dry):
    T = pd.read_csv(W / 'table.csv', index_col=0); T = T[T.dataset == 'MAASTRO']
    if dry:                                                            # made-up outcomes; real values are overwritten unread
        g = np.random.default_rng(0)
        for t in TASKS:
            T[f'{t}_time'] = g.uniform(1, 90, len(T)); T[f'{t}_event'] = g.integers(0, 2, len(T)); T[f'{t}_label'] = (g.random(len(T)) < .25).astype(int)
    return T


def bauc(y, s, idx):
    """Bootstrap AUCs (ties averaged) for a B x n index matrix; ok marks resamples with both classes."""
    Y = y[idx]; R = rankdata(s[idx], axis=1); n1 = Y.sum(1); n0 = Y.shape[1] - n1; ok = (n1 > 0) & (n0 > 0)
    return ((R * Y).sum(1) - n1 * (n1 + 1) / 2) / np.where(ok, n1 * n0, 1), ok


def auc(y, s): return float(bauc(y, s, np.arange(len(y))[None])[0][0])


def pboot(d): return min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / len(d))      # as in fusion_model.py


def holm(p):
    p = np.asarray(p, float); adj = np.empty_like(p); run = 0
    for r, i in enumerate(np.argsort(p)): run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
    return adj


def calib(y, s):
    s = np.clip(s, 1e-6, 1 - 1e-6); lp = np.log(s / (1 - s)); f = sm.families.Binomial()
    return sm.GLM(y, np.ones((len(y), 1)), family=f, offset=lp).fit().params[0], sm.GLM(y, sm.add_constant(lp), family=f).fit().params[1]


def verdict(lo, hi):
    """Protocol wording; a CI can satisfy both rules, and then both are reported."""
    r = (['equivalent'] if -MARGIN < lo and hi < MARGIN else []) + (['different'] if lo > 0 or hi < 0 else [])
    return ' and '.join(r) or 'inconclusive'


def evaluate(T, H, final, models):
    """T: HN1 outcomes. H: HN1 predictions, columns '<task>|<model>'. final: {task: model} compared with BASE."""
    prim, sec = [], []
    for t in final:
        inc = T.index[T[f'{t}_incl'].astype(bool)]; y = T.loc[inc, f'{t}_label'].astype(int).values
        fu = T.index[T[f'{t}_time'].notna() & T[f'{t}_event'].notna()]
        idx = np.random.default_rng(SEED).integers(0, len(y), (B, len(y))); bs = {}
        for m in models:
            s = H.loc[inc, f'{t}|{m}'].values; b, ok = bs[m] = bauc(y, s, idx); ic, sl = calib(y, s)
            sec.append(dict(task=t, model=m, final=m == final[t], n=len(y), events=int(y.sum()), auc=auc(y, s), lo=np.percentile(b[ok], 2.5), hi=np.percentile(b[ok], 97.5),
                            cindex=cindex(T.loc[fu, f'{t}_time'], T.loc[fu, f'{t}_event'], H.loc[fu, f'{t}|{m}']), n_cindex=len(fu),
                            calib_intercept=ic, calib_slope=sl, brier=np.mean((s - y) ** 2)))
        (bf, ok), (bb, _) = bs[final[t]], bs[BASE]; d = (bf - bb)[ok]; lo, hi = np.percentile(d, [2.5, 97.5])
        a1, a0 = (auc(y, H.loc[inc, f'{t}|{m}'].values) for m in (final[t], BASE))
        prim.append(dict(task=t, final=final[t], n=len(y), events=int(y.sum()), auc_final=a1, auc_clinvol=a0, d_auc=a1 - a0, lo=lo, hi=hi,
                         p=pboot(d), valid_resamples=int(ok.sum()), verdict=verdict(lo, hi)))
    P = pd.DataFrame(prim); P.insert(P.columns.get_loc('p') + 1, 'p_holm', holm(P.p))
    return P, pd.DataFrame(sec)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dry-run', action='store_true'); a = ap.parse_args()
    if not a.dry_run and any((d / f).exists() for d, pre in ((V2, ''), (REPO / 'results', 'v2_')) for f in [pre + o for o in OUT]):
        sys.exit('refused: the final test has already been run')
    S = json.load(open(V2 / 'selection.json')) if a.dry_run else check_frozen()
    H = pd.read_csv(V2 / 'hn1_frozen.csv', index_col=0); T = outcomes(a.dry_run).loc[H.index]
    P, Q = evaluate(T, H, S['final'], [BASE] + sorted(SIMPLEST_FIRST))
    if a.dry_run: print('DRY RUN: outcomes are made up, these numbers mean nothing')
    else:
        for D, f in zip((P, Q), OUT): D.to_csv(V2 / f, index=False); shutil.copy2(V2 / f, REPO / 'results' / f'v2_{f}')
    pd.set_option('display.width', 250); print(P.round(4).to_string(index=False)); print(Q.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
