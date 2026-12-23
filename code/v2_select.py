"""
Protocol v2, model selection on the Canadian cohort (PROTOCOL_v2.md). Run once, after all C1-C3 runs and v2_radmodel.py.
- C1-C3: out-of-fold CNN score (z-scored per fold, mean over seeds 1-3) + clinical + log volume, L2 logistic regression
  (C by inner CV), exactly as in fusion_model.py. C4-C5: predictions of v2_radmodel.py (already include clinical + volume).
- Per endpoint the final model is the candidate with the highest out-of-fold AUC; among candidates less than 0.005 below
  it, the one with the fewest parameters (C4 < C5 < C1 < C3 < C2). A choice is made even if none beats clinical + volume.
- HN1 is sealed: HN1 outcome columns are blanked on loading. HN1 predictions of all candidates are frozen here and their
  SHA-256 is stored in selection.json, so nothing can change between selection and the final test.
  python v2_select.py --status   which training runs are still missing
  python v2_select.py            -> ../work/v2/{selection.json, selection_dev.csv, selection_oof.csv, hn1_frozen.csv},
                                 copied to the git repository as results/v2_*; commit them before v2_final_eval.py
"""
import argparse, hashlib, json, shutil, sys, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from train import W, split

V2 = W / 'v2'; REPO = W.parent / 'repo' if (W.parent / 'repo').exists() else W.parent
TASKS = ['DM', 'LR', 'OS']; SEEDS = (1, 2, 3); TIE = 0.005; BASE = 'clinvol'
CNN = {'C1': 'v2mt', 'C2': 'v2res', 'C3': 'v2ctfm'}; RAD = {'C4': 'v2rad', 'C5': 'v2radc'}
SIMPLEST_FIRST = ['C4', 'C5', 'C1', 'C3', 'C2']
FILES = ['selection.json', 'selection_dev.csv', 'selection_oof.csv', 'hn1_frozen.csv']


def path(v, t, d, k, s): return W / 'preds' / f'{v}__{t}__{d}{k}__s{s}__bce__last.csv'


def expected():
    return [path(v, t, 'cv', k, s) for v in CNN.values() for t in TASKS for k in range(1, 6) for s in SEEDS] + \
           [path(v, t, 'loco', k, 1) for v in CNN.values() for t in TASKS for k in range(1, 5)]


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def load_sealed():
    """Patient table with every HN1 outcome value removed."""
    T = pd.read_csv(W / 'table.csv', index_col=0); G = pd.read_csv(W / 'geometry.csv', index_col=0)
    T = T.loc[T.index.intersection(G.index)]
    hid = [f'{t}_{c}' for t in TASKS for c in ('label', 'event', 'time')]
    T[hid] = T[hid].astype(float); T.loc[T.dataset == 'MAASTRO', hid] = np.nan
    B = T[[c for c in T if c.startswith('clin_')]].assign(logvol=np.log(G.loc[T.index, 'vol_whole']))
    return T, B


def fit(X, y):
    """Identical to fusion_model.fit."""
    g = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                     {'logisticregression__C': [.01, .03, .1, .3, 1, 3, 10]},
                     cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring='roc_auc')
    return g.fit(X, y).best_estimator_


def read_pred(T, v, t, d, k, s):
    P = pd.read_csv(path(v, t, d, k, s), index_col=0); va = split(T, t, d, k, 'bce')[1]
    if set(P.index) != set(T.index) or not P.index.is_unique or not np.isfinite(P.score).all() or set(P.index[P.part == 'val']) != set(va):
        sys.exit(f'bad prediction file: {path(v, t, d, k, s)}')
    return P.score, va


def cnn_feature(T, v, t, te):
    """Out-of-fold development score, and one HN1 feature per fold, both z-scored with that fold's validation statistics."""
    oof, tst = [], {}
    for k in range(1, 6):
        r = [read_pred(T, v, t, 'cv', k, s) for s in SEEDS]; va = r[0][1]
        P = pd.concat([x[0] for x in r], axis=1).mean(axis=1); mu, sd = P[va].mean(), P[va].std()
        oof.append((P[va] - mu) / sd); tst[k] = (P[te] - mu) / sd
    return pd.concat(oof), tst


def stack(T, B, t, te, feat=None):
    """Out-of-fold and HN1 predictions of clinical + volume (+ one CNN score)."""
    folds = [split(T, t, 'cv', k, 'bce') for k in range(1, 6)]; inc = [p for _, va in folds for p in va]
    X = B.loc[inc] if feat is None else B.loc[inc].assign(cnn=feat[0][inc])
    y = T[f'{t}_label']; oof = []
    for tr, va in folds:
        oof.append(pd.Series(fit(X.loc[tr], y[tr].astype(int)).predict_proba(X.loc[va])[:, 1], va))
    full = [p for p in T.index if p in set(inc)]                       # table order, as in fusion_model.py
    m = fit(X.loc[full], y[full].astype(int))
    if feat is None: h = m.predict_proba(B.loc[te])[:, 1]
    else: h = np.mean([m.predict_proba(B.loc[te].assign(cnn=feat[1][k]))[:, 1] for k in range(1, 6)], axis=0)
    return pd.concat(oof), pd.Series(h, te)


def choose(auc):
    """auc: {candidate: development AUC}. Highest AUC; candidates less than TIE below it are tied -> simplest."""
    best = max(auc.values())
    return next(c for c in SIMPLEST_FIRST if best - auc[c] < TIE)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--status', action='store_true'); a = ap.parse_args()
    miss = [p for p in expected() if not p.exists()] + [p for p in (V2 / 'rad_oof.csv', V2 / 'rad_hn1.csv', V2 / 'rad_dev_auc.csv') if not p.exists()]
    print(f'{len(miss)} input files missing' + (f', first: {miss[0].name}' if miss else ''))
    if a.status: return
    if miss: sys.exit('selection not run: every candidate must be complete first')
    if (V2 / 'selection.json').exists() or (REPO / 'results' / 'v2_selection.json').exists():
        sys.exit('selection already exists; it is frozen and is not made twice')

    T, B = load_sealed(); te = list(T.index[T.dataset == 'MAASTRO'])
    RO, RH, RD = (pd.read_csv(V2 / f'rad_{n}.csv', index_col=0) for n in ('oof', 'hn1', 'dev_auc'))
    v1o, v1h = (pd.read_csv(W / f'fusion_{n}.csv', index_col=0) for n in ('oof', 'scores'))
    oofs, hn1, rows, final = {}, {}, [], {}
    for t in TASKS:
        o, h = stack(T, B, t, te)
        # the comparator must be the v1 clinical + volume model
        if not (np.allclose(o, v1o.loc[o.index, f'{t}|Clinical + volume'], atol=1e-4) and np.allclose(h, v1h.loc[te, f'{t}|Clinical + volume'], atol=1e-4)):
            sys.exit(f'{t}: clinical + volume does not reproduce the v1 predictions')
        P = {BASE: (o, h)}; loco = {}
        for c, v in CNN.items():
            P[c] = stack(T, B, t, te, cnn_feature(T, v, t, te))
            for k in range(1, 5):                                      # CNN score alone, for information only
                s, va = read_pred(T, v, t, 'loco', k, 1); y = T.loc[va, f'{t}_label']
                loco[c, k] = roc_auc_score(y, s[va]) if y.nunique() == 2 else np.nan
        for c, v in RAD.items():
            P[c] = (RO[f'{t}|{v}'].dropna(), RH.loc[te, f'{t}|{v}']); r = RD[RD.model == v].loc[t]
            for k in range(1, 5): loco[c, k] = r[f'loco{k}_auc']
        auc = {}
        for c, (o, h) in P.items():
            assert set(o.index) == set(P[BASE][0].index) and np.isfinite(o).all() and np.isfinite(h).all(), (t, c)
            oofs[f'{t}|{c}'] = o; hn1[f'{t}|{c}'] = h
            auc[c] = float(roc_auc_score(T.loc[o.index, f'{t}_label'], o))
        final[t] = choose({c: auc[c] for c in SIMPLEST_FIRST})
        for c in P:
            rows.append(dict(task=t, candidate=c, variant={**CNN, **RAD}.get(c, 'clinical + volume'), n=len(P[c][0]),
                             events=int(T.loc[P[c][0].index, f'{t}_label'].sum()), cv_auc=auc[c], d_vs_clinvol=auc[c] - auc[BASE], final=c == final[t],
                             loco_of={'C4': 'full model', 'C5': 'full model', BASE: ''}.get(c, 'CNN score alone'),
                             **{f'loco{k}_auc': loco.get((c, k), np.nan) for k in range(1, 5)}))
    D = pd.DataFrame(rows); D.to_csv(V2 / 'selection_dev.csv', index=False)
    pd.DataFrame(oofs).rename_axis('patient_id').to_csv(V2 / 'selection_oof.csv')
    pd.DataFrame(hn1).rename_axis('patient_id').to_csv(V2 / 'hn1_frozen.csv')
    json.dump(dict(created=time.strftime('%F %T'), rule=f'highest development CV AUC; difference < {TIE}: fewest parameters', final=final,
                   dev_auc={t: {r.candidate: r.cv_auc for r in D[D.task == t].itertuples()} for t in TASKS},
                   hn1_frozen_sha256=sha(V2 / 'hn1_frozen.csv')), open(V2 / 'selection.json', 'w'), indent=1)
    (REPO / 'results').mkdir(exist_ok=True)
    for f in FILES: shutil.copy2(V2 / f, REPO / 'results' / f'v2_{f}')
    print(D.round(3).to_string(index=False)); print('final models:', final)
    print('Next: commit results/v2_* in the repository, then run v2_final_eval.py once.')


if __name__ == '__main__':
    main()
