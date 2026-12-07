"""
Checks added in revision 5.
  A. Confidence intervals that include training variability: two-level bootstrap that resamples HN1 patients and,
     for each CV fold, the three training seeds (with replacement); CNN score formed as in fusion_model.cnn_feature.
     Also paired differences between CNN variants under the same scheme. Scores are oriented as in Table 2
     (sign of the development out-of-fold association, as a single-feature logistic model would orient them).
  B. Minimal detectable difference (80% power, two-sided alpha 0.05) of each ablation contrast: 2.8 x bootstrap SE.
  C. Early-censored patients: predicted risk and nodal stage of HN1 patients excluded from the binary analyses
     against those included; bootstrap CI of the IPCW time-dependent AUC.
  D. Events per variable of the fusion models in the development cohort.
  python round5_checks.py -> ../work/r5_*.csv
"""
import numpy as np, pandas as pd
from sksurv.metrics import cumulative_dynamic_auc
from sksurv.util import Surv
from evaluate import fauc
from train import W

rng = np.random.default_rng(51)
T = pd.read_csv(W / 'table.csv', index_col=0)
S = pd.read_csv(W / 'fusion_scores.csv', index_col=0); te = list(S.index)
VAR = {'3D CNN': 'm6_whole_ctx', '3D CNN, masks only': 'c_mask3d', '3D CNN, primary only': 'm5_prim_ctx',
       '2D CNN, all GTVs': 'm2u_masked', '2D CNN (retrained)': 'm2_masked'}
CON = [('3D CNN', '3D CNN, masks only'), ('3D CNN', '3D CNN, primary only'), ('3D CNN', '2D CNN, all GTVs'), ('2D CNN, all GTVs', '2D CNN (retrained)')]
NB = 2000

rows, crows = [], []
for t in ['DM', 'LR', 'OS']:
    inc = [p for p in te if T.at[p, f'{t}_incl']]; y = T.loc[inc, f'{t}_label'].values
    Z = {}   # Z[name][k] -> array (3 seeds, n) of z-scored HN1 scores
    for name, v in VAR.items():
        Z[name] = {}
        for k in range(1, 6):
            arr = []
            for s in (1, 2, 3):
                P = pd.read_csv(W / 'preds' / f'{v}__{t}__cv{k}__s{s}__bce__last.csv', index_col=0)
                arr.append(P.score)
            A = pd.concat(arr, axis=1); va = P.part == 'val'
            m = A.mean(1); mu, sd = m[va].mean(), m[va].std()
            Z[name][k] = ((A.loc[inc].values - mu) / sd).T          # standardised with the fold's (3-seed) statistics
            oof_k = ((m[va] - mu) / sd); Z[name].setdefault('oof', []).append(oof_k)
        # orient the score as the single-feature logistic model of Table 2 does: sign of the development out-of-fold association
        o = pd.concat(Z[name].pop('oof')); di = [p for p in o.index if T.at[p, f'{t}_incl']]
        if fauc(T.loc[di, f'{t}_label'].values, o[di].values) < 0.5:
            for k in range(1, 6): Z[name][k] = -Z[name][k]
    base = {n: np.mean([Z[n][k].mean(0) for k in range(1, 6)], 0) for n in VAR}
    boot = {n: [] for n in VAR}
    for b in range(NB):
        pi = rng.integers(0, len(y), len(y))
        if y[pi].min() == y[pi].max(): continue
        for n in VAR:
            f = np.mean([Z[n][k][rng.integers(0, 3, 3)].mean(0) for k in range(1, 6)], 0)
            boot[n].append(fauc(y[pi], f[pi]))
    for n in VAR:
        b = np.array(boot[n]); rows.append(dict(task=t, model=n, auc=fauc(y, base[n]), lo_patient_and_training=np.percentile(b, 2.5), hi_patient_and_training=np.percentile(b, 97.5)))
    for a, c in CON:
        d = np.array(boot[a]) - np.array(boot[c])
        crows.append(dict(task=t, model=a, versus=c, d=fauc(y, base[a]) - fauc(y, base[c]), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
A = pd.DataFrame(rows); A.to_csv(W / 'r5_training_ci.csv', index=False); print(A.round(3).to_string(index=False))
Cn = pd.DataFrame(crows); Cn.to_csv(W / 'r5_training_contrasts.csv', index=False); print(Cn.round(3).to_string(index=False))

# B. minimal detectable difference
C = pd.read_csv(W / 'fusion_ablation_contrasts.csv'); C['se'] = (C.hi - C.lo) / 3.92; C['mdd80'] = 2.8 * C.se
C.to_csv(W / 'r5_mdd.csv', index=False); print(C[['task', 'model', 'versus', 'd', 'lo', 'hi', 'mdd80']].round(3).to_string(index=False))

# C. early-censored patients and IPCW CI
rows = []
HOR = {'DM': 24, 'LR': 24, 'OS': 48}
for t in ['DM', 'LR', 'OS']:
    exc = [p for p in te if not T.at[p, f'{t}_incl']]; inc = [p for p in te if T.at[p, f'{t}_incl']]
    pr = S[f'{t}|Proposed (3D CNN + CT-FM + clinical)']
    fu = [p for p in te if pd.notna(T.at[p, f'{t}_time']) and T.at[p, f'{t}_time'] > 0]
    ev = T.loc[fu, f'{t}_event'].astype(bool).values; tm = T.loc[fu, f'{t}_time'].values.astype(float)
    sc = S.loc[fu, f'{t}|Proposed (3D CNN + CT-FM + clinical)'].values
    bs = []
    for b in range(1000):
        i = rng.integers(0, len(fu), len(fu))
        try:
            yb = Surv.from_arrays(ev[i], tm[i]); bs.append(cumulative_dynamic_auc(yb, yb, sc[i], [HOR[t] - 1e-6])[0][0])
        except Exception:
            pass
    rows.append(dict(task=t, n_excluded=len(exc), median_followup_excluded=T.loc[exc, f'{t}_time'].median() if exc else np.nan,
                     mean_risk_excluded=pr[exc].mean() if exc else np.nan, mean_risk_included=pr[inc].mean(),
                     n_pos_excluded=(1 - T.loc[exc, 'clin_n_n0']).mean() if exc else np.nan, n_pos_included=(1 - T.loc[inc, 'clin_n_n0']).mean(),
                     td_auc_lo=np.percentile(bs, 2.5), td_auc_hi=np.percentile(bs, 97.5)))
E = pd.DataFrame(rows); E.to_csv(W / 'r5_censoring.csv', index=False); print(E.round(3).to_string(index=False))

# D. events per variable
dev = T[T.dataset == 'HNPET']
npred = {'Clinical': 16, 'Clinical + volume': 17, '3D CNN': 1, 'Proposed (3D CNN + CT-FM + clinical)': 25, 'Stage + HPV + volume': 12}
rows = [dict(task=t, model=m, predictors=k, events=int(dev.loc[dev[f'{t}_incl'].astype(bool), f'{t}_label'].sum()),
             epv=dev.loc[dev[f'{t}_incl'].astype(bool), f'{t}_label'].sum() / k) for t in ['DM', 'LR', 'OS'] for m, k in npred.items()]
pd.DataFrame(rows).to_csv(W / 'r5_epv.csv', index=False); print(pd.DataFrame(rows).round(2).to_string(index=False))

# E. competing-risk definition: patients who died without the event before the horizon are known non-cases
rows = []
MAIN = ['Published CNN (Mateus et al.)', 'Clinical + volume', '3D CNN', '3D CNN, masks only', 'Proposed (3D CNN + CT-FM + clinical)']
for t in ['DM', 'LR']:
    inc = [p for p in te if T.at[p, f'{t}_incl']]
    died = [p for p in te if not T.at[p, f'{t}_incl'] and T.at[p, 'OS_event'] == 1 and T.at[p, 'OS_time'] <= 24 and not (T.at[p, f'{t}_event'] == 1 and T.at[p, f'{t}_time'] <= 24)]
    ids = inc + died; y = np.r_[T.loc[inc, f'{t}_label'].values, np.zeros(len(died))]
    bi = rng.integers(0, len(y), (4000, len(y)))
    for m in MAIN:
        s = S.loc[ids, f'{t}|{m}'].values
        bs = [fauc(y[i], s[i]) for i in bi if 0 < y[i].sum() < len(i)]
        rows.append(dict(task=t, model=m, n=len(y), events=int(y.sum()), deaths_added=len(died), auc=fauc(y, s),
                         lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), auc_binary=fauc(T.loc[inc, f'{t}_label'].values, S.loc[inc, f'{t}|{m}'].values)))
CR = pd.DataFrame(rows); CR.to_csv(W / 'r5_competing.csv', index=False); print(CR.round(3).to_string(index=False))
