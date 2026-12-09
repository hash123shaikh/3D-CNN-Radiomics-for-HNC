"""
Revision 10 (exploratory).
  A. HN1 AUCs reported at initial submission (validation-fold epoch selection, one seed; results/fusion_results_initial.csv,
     taken from the initial commit 77e571b) against the current fixed-epoch, three-seed results -> ../work/r10_initial_vs_final.csv
  B. Equivalence check against a margin of 0.05: 90% paired bootstrap interval of the external AUC difference of every
     model against the clinical model with whole-disease volume (two one-sided tests at 5%) -> ../work/r10_equivalence.csv
  C. Number of external AUC values in the released result files, as a measure of the analyses performed -> ../work/r10_auc_count.csv
  python round10_checks.py
"""
import numpy as np, pandas as pd
from fusion_model import T, te, W
from evaluate import fauc

# A
I = pd.read_csv(W / 'fusion_results_initial.csv'); F = pd.read_csv(W / 'fusion_results.csv')
A = I[['task', 'model', 'internal_cv_auc', 'external_auc']].merge(F[['task', 'model', 'internal_cv_auc', 'external_auc']],
                                                                 on=['task', 'model'], suffixes=('_initial', '_final'))
A['external_change'] = A.external_auc_final - A.external_auc_initial
A.to_csv(W / 'r10_initial_vs_final.csv', index=False); print(A.round(3).to_string(index=False))

# B
S = pd.read_csv(W / 'fusion_scores.csv', index_col=0); rng = np.random.default_rng(101); NB = 4000; MARGIN = 0.05
rows = []
for t in ['DM', 'LR', 'OS']:
    inc = [p for p in te if T.at[p, f'{t}_incl']]; y = T.loc[inc, f'{t}_label'].values.astype(int)
    ref = S.loc[inc, f'{t}|Clinical + volume'].values
    idx = [i for i in (rng.integers(0, len(y), len(y)) for _ in range(NB)) if y[i].min() != y[i].max()]
    for col in [c for c in S.columns if c.startswith(t + '|') and c != f'{t}|Clinical + volume']:
        s = S.loc[inc, col].values
        d = np.array([fauc(y[i], s[i]) - fauc(y[i], ref[i]) for i in idx])
        lo, hi = np.percentile(d, [5, 95])
        rows.append(dict(task=t, model=col.split('|', 1)[1], d=fauc(y, s) - fauc(y, ref), lo90=lo, hi90=hi,
                         equivalent=bool(lo > -MARGIN and hi < MARGIN), inferior_excluded=bool(lo > -MARGIN)))
B = pd.DataFrame(rows); B.to_csv(W / 'r10_equivalence.csv', index=False); print(B.round(3).to_string(index=False))

# C
n = 0; per = []
for f in sorted(W.glob('*.csv')):
    try: D = pd.read_csv(f)
    except Exception: continue
    c = [k for k in D.columns if 'auc' in k.lower() and not any(x in k.lower() for x in ['lo', 'hi', 'diff', 'change', 'd_'])]
    k = int(D[c].notna().sum().sum()) if c else 0
    if k: per.append(dict(file=f.name, auc_values=k)); n += k
C = pd.DataFrame(per); C.loc[len(C)] = dict(file='TOTAL', auc_values=n); C.to_csv(W / 'r10_auc_count.csv', index=False)
print('total AUC values in result files:', n)
