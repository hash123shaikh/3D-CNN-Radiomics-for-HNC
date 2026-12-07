"""
Revision 8: reproducibility manifest and DeLong intervals.
  A. Per-patient manifest of the 431 analysed patients: cohort, centre, primary and nodal structure names used,
     endpoint inclusion, binary label and cross-validation fold per endpoint -> ../work/patient_manifest.csv
  B. DeLong 95% CI (logit-transformed) of the external AUC of every Table 2 model, as a check on the percentile
     bootstrap with seven distant metastasis events -> ../work/r8_delong.csv
  python round8_checks.py
"""
import numpy as np, pandas as pd
from scipy.stats import norm
from fusion_model import T, te, W
from evaluate import fauc

# A. manifest
V = W / 'vol'; rows = []
for p in T.index:
    z = np.load(V / f'{p}.npz', allow_pickle=True)
    r = dict(patient_id=p, dataset=T.at[p, 'dataset'], centre=T.at[p, 'centre'], role='external test' if p in te else 'development',
             primary_structure=str(z['primary']), nodal_structures=str(z['nodal']), n_nodal_structures=int(z['n_nodal']))
    for t in ['DM', 'LR', 'OS']:
        r[f'{t}_included'] = bool(T.at[p, f'{t}_incl']); r[f'{t}_label'] = int(T.at[p, f'{t}_label']) if T.at[p, f'{t}_incl'] else ''
        r[f'{t}_cvfold'] = int(T.at[p, f'{t}_cvfold']) if p not in te else ''
    rows.append(r)
M = pd.DataFrame(rows); M.to_csv(W / 'patient_manifest.csv', index=False)
print(M.groupby(['role', 'centre']).size())


# B. DeLong
def delong_ci(y, s):
    y = np.asarray(y).astype(int); s = np.asarray(s, float); x1, x0 = s[y == 1], s[y == 0]
    psi = (x1[:, None] > x0[None]) + 0.5 * (x1[:, None] == x0[None])
    a = psi.mean(); v10 = psi.mean(1); v01 = psi.mean(0)
    var = v10.var(ddof=1) / len(x1) + v01.var(ddof=1) / len(x0)
    lg = np.log(a / (1 - a)); se = np.sqrt(var) / (a * (1 - a))
    lo, hi = lg - 1.96 * se, lg + 1.96 * se
    return a, 1 / (1 + np.exp(-lo)), 1 / (1 + np.exp(-hi))


S = pd.read_csv(W / 'fusion_scores.csv', index_col=0); R = pd.read_csv(W / 'fusion_results.csv')
rows = []
for col in S.columns:
    t, m = col.split('|', 1); inc = [p for p in te if T.at[p, f'{t}_incl']]
    a, lo, hi = delong_ci(T.loc[inc, f'{t}_label'].values, S.loc[inc, col].values)
    b = R[(R.task == t) & (R.model == m)]
    rows.append(dict(task=t, model=m, auc=a, delong_lo=lo, delong_hi=hi,
                     boot_lo=b.lo.iloc[0] if len(b) else np.nan, boot_hi=b.hi.iloc[0] if len(b) else np.nan))
D = pd.DataFrame(rows); D.to_csv(W / 'r8_delong.csv', index=False); print(D.round(3).to_string(index=False))
