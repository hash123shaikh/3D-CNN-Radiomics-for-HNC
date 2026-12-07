"""
Step 20. Proposed model: late fusion of a whole-disease 3D CNN, a CT foundation model (CT-FM) and clinical variables.

Components (all fitted on the Canadian cohort only; HN1 is used once, for external testing)
  CNN   3D CNN on 96^3 x 3-channel whole-disease input (CT, primary mask, nodal mask), five Mateus CV folds
        (work/preds/m6_whole_ctx__<task>__cv<k>__s1__bce.csv). Canadian value = out-of-fold score of the fold model
        that did not see the patient, z-scored with that fold's validation statistics; HN1 value = mean of the five
        fold models' z-scored scores.
  FM    frozen CT-FM embedding of the whole-disease crop (512-d) -> PCA (8 components, fitted on Canada).
  CLIN  harmonised clinical variables (age, sex, T, N, HPV, subsite, chemotherapy).
  VOL   log whole-disease volume.
Fusion: L2-regularised logistic regression (C chosen by inner 5-fold CV on Canada from 0.01-10), standardised inputs.
Models compared: clinical; clinical+volume; CNN; FM; CNN+FM; CNN+FM+clinical (proposed); proposed+volume.
Internal: 5-fold CV over Canada (Mateus folds). External: fit on all Canada, test on HN1.
Published reference: Mateus et al. released weights on their released HN1 images.
  python fusion_model.py -> ../work/fusion_scores.csv, ../work/fusion_results.csv
"""
import json, zlib
import numpy as np, pandas as pd, torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import rankdata
from evaluate import fauc, bauc
from train import W, cindex
import published_cnn as PC

rng = np.random.default_rng(20)
T = pd.read_csv(W / 'table.csv', index_col=0); G = pd.read_csv(W / 'geometry.csv', index_col=0)
T = T.loc[T.index.intersection(G.index)]
CLIN = [c for c in T.columns if c.startswith('clin_')]
dev = list(T.index[T.dataset == 'HNPET']); te = list(T.index[T.dataset == 'MAASTRO'])
fm = np.load(W / 'fm_ctfm_whole_glob.npz', allow_pickle=True); FM = pd.DataFrame(fm['X'], index=fm['ids']).loc[T.index]


def cnn_feature(task):
    oof, tst = {}, []
    for k in range(1, 6):
        P = pd.read_csv(W / 'preds' / f'm6_whole_ctx__{task}__cv{k}__s1__bce.csv', index_col=0)
        va = P.index[P.part == 'val']; mu, sd = P.loc[va, 'score'].mean(), P.loc[va, 'score'].std()
        oof.update(((P.loc[va, 'score'] - mu) / sd).to_dict()); tst.append((P.loc[te, 'score'] - mu) / sd)
    s = pd.Series(oof); s = s.reindex(dev)
    # patients without an out-of-fold value (outside the Mateus folds) get the fold-average score
    if s.isna().any():
        allp = [((pd.read_csv(W / 'preds' / f'm6_whole_ctx__{task}__cv{k}__s1__bce.csv', index_col=0).score) ) for k in range(1, 6)]
        m = pd.concat(allp, axis=1); m = (m - m.mean()) / m.std(); s = s.fillna(m.mean(1))
    return pd.concat([s, pd.concat(tst, axis=1).mean(1)])


def fold_of(p, task):
    f = int(T.at[p, f'{task}_cvfold'])
    return f if f > 0 else 1 + zlib.crc32(p.encode()) % 5


def published_scores(task):
    ck = {'DM': 'model_dm_689.pth.tar', 'OS': 'model_os_1341.pth.tar', 'LR': 'model_lrf_2340.pth.tar'}[task]
    m = PC.load(ck); imgs = np.stack([np.array(Image.open(PC.R / 'pre-processed' / 'maastro_c' / f'{p}.png')) for p in te]).astype(np.float32) / 255
    with torch.no_grad():
        return pd.Series(m(torch.tensor(imgs)[:, None]).numpy(), index=te)


def design(task, cols, fm_pca=None):
    X = pd.DataFrame(index=T.index)
    if 'clin' in cols: X[CLIN] = T[CLIN]
    if 'vol' in cols: X['logvol'] = np.log(G.loc[T.index, 'vol_whole'])
    if 'cnn' in cols: X['cnn'] = cnn_feature(task)
    if 'fm' in cols:
        for j in range(fm_pca.shape[1]): X[f'fm{j}'] = fm_pca[:, j]
    return X


def fit(X, y):
    gs = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)), {'logisticregression__C': [.01, .03, .1, .3, 1, 3, 10]},
                      cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring='roc_auc')
    return gs.fit(X, y).best_estimator_


MODELS = {'Clinical': ['clin'], 'Clinical + volume': ['clin', 'vol'], '3D CNN': ['cnn'], 'CT-FM': ['fm'], '3D CNN + CT-FM': ['cnn', 'fm'],
          'Proposed (3D CNN + CT-FM + clinical)': ['cnn', 'fm', 'clin'], 'Proposed + volume': ['cnn', 'fm', 'clin', 'vol']}

if __name__ == '__main__':
    rows, scores, oofs = [], {}, {}
    for task in ['DM', 'OS', 'LR']:
        d_inc = [p for p in dev if T.at[p, f'{task}_incl']]; y_d = T.loc[d_inc, f'{task}_label'].values
        t_inc = [p for p in te if T.at[p, f'{task}_incl']]; y_t = T.loc[t_inc, f'{task}_label'].values
        folds = np.array([fold_of(p, task) for p in d_inc])
        pub = published_scores(task); scores[(task, 'Published CNN (Mateus et al.)')] = pub
        bi = rng.integers(0, len(y_t), (4000, len(y_t))); bp, okp = bauc(y_t, pub[t_inc].values, bi)
        ref = {}
        for name, cols in MODELS.items():
            # internal 5-fold CV (PCA of the FM embedding refitted in each training fold)
            oof = pd.Series(index=d_inc, dtype=float)
            for k in range(1, 6):
                tr = [p for p, f in zip(d_inc, folds) if f != k]; va = [p for p, f in zip(d_inc, folds) if f == k]
                pca = PCA(8, random_state=0).fit(FM.loc[tr]) if 'fm' in cols else None
                Xall = design(task, cols, pca.transform(FM) if pca is not None else None)
                m = fit(Xall.loc[tr], T.loc[tr, f'{task}_label'].values); oof[va] = m.predict_proba(Xall.loc[va])[:, 1]
            # external: fit on all Canadian patients
            pca = PCA(8, random_state=0).fit(FM.loc[d_inc]) if 'fm' in cols else None
            Xall = design(task, cols, pca.transform(FM) if pca is not None else None)
            m = fit(Xall.loc[d_inc], y_d); s = pd.Series(m.predict_proba(Xall.loc[te])[:, 1], index=te)
            scores[(task, name)] = s; ref[name] = s; oofs[(task, name)] = oof
            b, ok = bauc(y_t, s[t_inc].values, bi)
            fu = [p for p in te if pd.notna(T.at[p, f'{task}_time'])]
            d_pub = (b - bp)[ok & okp]
            r = dict(task=task, model=name, internal_cv_auc=fauc(y_d, oof.values), external_auc=fauc(y_t, s[t_inc].values),
                     lo=np.percentile(b[ok], 2.5), hi=np.percentile(b[ok], 97.5),
                     external_cindex=cindex(T.loc[fu, f'{task}_time'], T.loc[fu, f'{task}_event'], s[fu]),
                     d_vs_published=fauc(y_t, s[t_inc].values) - fauc(y_t, pub[t_inc].values), dp_lo=np.percentile(d_pub, 2.5), dp_hi=np.percentile(d_pub, 97.5),
                     brier=np.mean((s[t_inc].values - y_t) ** 2), mean_pred=s[t_inc].mean(), observed=y_t.mean(), events=int(y_t.sum()), n=len(y_t))
            if name != 'Clinical + volume' and 'Clinical + volume' in ref:
                bc, _ = bauc(y_t, ref['Clinical + volume'][t_inc].values, bi); dd = (b - bc)[ok]
                r.update(d_vs_clinvol=fauc(y_t, s[t_inc].values) - fauc(y_t, ref['Clinical + volume'][t_inc].values),
                         dc_lo=np.percentile(dd, 2.5), dc_hi=np.percentile(dd, 97.5))
            rows.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        r = dict(task=task, model='Published CNN (Mateus et al.)', external_auc=fauc(y_t, pub[t_inc].values), lo=np.percentile(bp[okp], 2.5),
                 hi=np.percentile(bp[okp], 97.5), events=int(y_t.sum()), n=len(y_t),
                 external_cindex=cindex(T.loc[[p for p in te if pd.notna(T.at[p, f'{task}_time'])], f'{task}_time'],
                                        T.loc[[p for p in te if pd.notna(T.at[p, f'{task}_time'])], f'{task}_event'],
                                        pub[[p for p in te if pd.notna(T.at[p, f'{task}_time'])]]))
        rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(W / 'fusion_results.csv', index=False)
    S = pd.DataFrame({f'{t}|{n}': v for (t, n), v in scores.items()}); S.to_csv(W / 'fusion_scores.csv')
    pd.DataFrame({f'{t}|{n}': v for (t, n), v in oofs.items()}).to_csv(W / 'fusion_oof.csv')
    pd.set_option('display.width', 250); print(R.round(3).to_string(index=False))
