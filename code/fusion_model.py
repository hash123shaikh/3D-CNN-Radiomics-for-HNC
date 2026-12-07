"""
Step 20. Proposed model: late fusion of a whole-disease 3D CNN, a CT foundation model (CT-FM) and clinical variables.

Components (all fitted on the Canadian cohort only; HN1 is used once, for external testing)
  CNN   3D CNN on 96^3 x 3-channel whole-disease input (CT, primary mask, nodal mask), five Mateus CV folds x 3 seeds,
        final epoch (no validation-based selection): work/preds/m6_whole_ctx__<task>__cv<k>__s<seed>__bce__last.csv.
        Ablations with the same protocol: 3D CNN on the primary tumour only (m5_prim_ctx), 3D CNN on the masks only (c_mask3d),
        2D CNN on the largest primary slice (m2_masked) and on the largest slice of all GTVs (m2u_masked).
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


SEEDS = (1, 2, 3)
CNN_VARIANT = {'cnn': 'm6_whole_ctx', 'cnnprim': 'm5_prim_ctx', 'cnn2d': 'm2_masked', 'cnn2dall': 'm2u_masked', 'cnnmask': 'c_mask3d'}


def cnn_feature(task, variant):
    """Fixed-epoch CNNs (final epoch, no validation-based selection), seeds 1-3, five CV folds.
    Development value: out-of-fold score of fold k (mean over seeds, z-scored with fold-k validation statistics).
    HN1 value: one feature per fold k, computed the same way (mean over seeds, z-scored with fold-k statistics), so the
    fusion model is applied to features with the same distribution as in development; predictions are averaged over k."""
    oof, tst, full = {}, {}, []
    for k in range(1, 6):
        P = pd.concat([pd.read_csv(W / 'preds' / f'{variant}__{task}__cv{k}__s{s}__bce__last.csv', index_col=0).score for s in SEEDS], axis=1).mean(1)
        part = pd.read_csv(W / 'preds' / f'{variant}__{task}__cv{k}__s1__bce__last.csv', index_col=0).part
        va = part.index[part == 'val']; mu, sd = P[va].mean(), P[va].std()
        oof.update(((P[va] - mu) / sd).to_dict()); tst[k] = (P[te] - mu) / sd; full.append((P - mu) / sd)
    s = pd.Series(oof).reindex(dev)
    if s.isna().any():   # development patients outside every validation fold (not in any binary analysis; used only by Cox models)
        s = s.fillna(pd.concat(full, axis=1).mean(1).reindex(dev))
    return s, tst


def fold_of(p, task):
    f = int(T.at[p, f'{task}_cvfold'])
    return f if f > 0 else 1 + zlib.crc32(p.encode()) % 5


def published_scores(task):
    ck = {'DM': 'model_dm_689.pth.tar', 'OS': 'model_os_1341.pth.tar', 'LR': 'model_lrf_2340.pth.tar'}[task]
    m = PC.load(ck); imgs = np.stack([np.array(Image.open(PC.R / 'pre-processed' / 'maastro_c' / f'{p}.png')) for p in te]).astype(np.float32) / 255
    with torch.no_grad():
        return pd.Series(m(torch.tensor(imgs)[:, None]).numpy(), index=te)


def design(task, cols, fm_pca=None, k=None):
    """Feature matrix for all patients; for HN1 the CNN features of fold k are used (k=None -> mean over folds)."""
    X = pd.DataFrame(index=T.index)
    if 'clin' in cols: X[CLIN] = T[CLIN]
    if 'vol' in cols: X['logvol'] = np.log(G.loc[T.index, 'vol_whole'])
    for c, v in CNN_VARIANT.items():
        if c in cols:
            d, tst = CNNF[(task, v)]
            X[c] = pd.concat([d, (tst[k] if k else pd.concat(tst.values(), axis=1).mean(1))])
    if 'fm' in cols:
        for j in range(fm_pca.shape[1]): X[f'fm{j}'] = fm_pca[:, j]
    return X


def predict_external(m, task, cols, fm_t):
    if not any(c in cols for c in CNN_VARIANT):
        return pd.Series(m.predict_proba(design(task, cols, fm_t).loc[te])[:, 1], index=te)
    return pd.Series(np.mean([m.predict_proba(design(task, cols, fm_t, k).loc[te])[:, 1] for k in range(1, 6)], 0), index=te)


def pboot(d):
    """Two-sided bootstrap P value for a paired difference (share of resamples on the other side of zero)."""
    return min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / len(d))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
    return adj


def calib(y, s):
    """Calibration intercept (offset logit) and slope on the external cohort."""
    import statsmodels.api as sm
    lp = np.log(np.clip(s, 1e-6, 1 - 1e-6) / (1 - np.clip(s, 1e-6, 1 - 1e-6)))
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    icpt = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return icpt, slope


def fit(X, y):
    gs = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)), {'logisticregression__C': [.01, .03, .1, .3, 1, 3, 10]},
                      cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring='roc_auc')
    return gs.fit(X, y).best_estimator_


MODELS = {'Clinical': ['clin'], 'Clinical + volume': ['clin', 'vol'], '2D CNN (retrained)': ['cnn2d'], '2D CNN, all GTVs': ['cnn2dall'],
          '3D CNN, primary only': ['cnnprim'], '3D CNN, masks only': ['cnnmask'],
          '3D CNN': ['cnn'], 'CT-FM': ['fm'], '3D CNN + CT-FM': ['cnn', 'fm'], 'Clinical + 3D CNN': ['cnn', 'clin'],
          'Proposed (3D CNN + CT-FM + clinical)': ['cnn', 'fm', 'clin'], 'Proposed + volume': ['cnn', 'fm', 'clin', 'vol']}
CNNF = {}
ABLATION_CONTRASTS = [('3D CNN', '3D CNN, primary only'), ('3D CNN', '2D CNN, all GTVs'), ('2D CNN, all GTVs', '2D CNN (retrained)'),
                      ('3D CNN, primary only', '2D CNN (retrained)'), ('3D CNN', '3D CNN, masks only'), ('3D CNN + CT-FM', '3D CNN'),
                      ('Clinical + 3D CNN', 'Clinical'), ('Proposed (3D CNN + CT-FM + clinical)', 'Clinical + 3D CNN')]

if __name__ == '__main__':
    rows, scores, oofs, abl = [], {}, {}, []
    for task in ['DM', 'OS', 'LR']:
        for v in CNN_VARIANT.values(): CNNF[(task, v)] = cnn_feature(task, v)
        d_inc = [p for p in dev if T.at[p, f'{task}_incl']]; y_d = T.loc[d_inc, f'{task}_label'].values
        t_inc = [p for p in te if T.at[p, f'{task}_incl']]; y_t = T.loc[t_inc, f'{task}_label'].values
        folds = np.array([fold_of(p, task) for p in d_inc])
        pub = published_scores(task); scores[(task, 'Published CNN (Mateus et al.)')] = pub
        bi = rng.integers(0, len(y_t), (4000, len(y_t))); bp, okp = bauc(y_t, pub[t_inc].values, bi)
        ref = {}; boots = {}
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
            fm_t = pca.transform(FM) if pca is not None else None
            Xall = design(task, cols, fm_t)
            m = fit(Xall.loc[d_inc], y_d); s = predict_external(m, task, cols, fm_t)
            scores[(task, name)] = s; ref[name] = s; oofs[(task, name)] = oof
            b, ok = bauc(y_t, s[t_inc].values, bi)
            fu = [p for p in te if pd.notna(T.at[p, f'{task}_time'])]
            d_pub = (b - bp)[ok & okp]
            r = dict(task=task, model=name, internal_cv_auc=fauc(y_d, oof.values), external_auc=fauc(y_t, s[t_inc].values),
                     lo=np.percentile(b[ok], 2.5), hi=np.percentile(b[ok], 97.5),
                     external_cindex=cindex(T.loc[fu, f'{task}_time'], T.loc[fu, f'{task}_event'], s[fu]),
                     d_vs_published=fauc(y_t, s[t_inc].values) - fauc(y_t, pub[t_inc].values), dp_lo=np.percentile(d_pub, 2.5), dp_hi=np.percentile(d_pub, 97.5),
                     p_vs_published=pboot(d_pub), brier=np.mean((s[t_inc].values - y_t) ** 2),
                     calib_intercept=calib(y_t, s[t_inc].values)[0], calib_slope=calib(y_t, s[t_inc].values)[1], mean_pred=s[t_inc].mean(), observed=y_t.mean(), events=int(y_t.sum()), n=len(y_t))
            if name != 'Clinical + volume' and 'Clinical + volume' in ref:
                bc, _ = bauc(y_t, ref['Clinical + volume'][t_inc].values, bi); dd = (b - bc)[ok]
                r.update(d_vs_clinvol=fauc(y_t, s[t_inc].values) - fauc(y_t, ref['Clinical + volume'][t_inc].values),
                         dc_lo=np.percentile(dd, 2.5), dc_hi=np.percentile(dd, 97.5), p_vs_clinvol=pboot(dd))
            rows.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
            boots[name] = (b, ok)
        r = dict(task=task, model='Published CNN (Mateus et al.)', external_auc=fauc(y_t, pub[t_inc].values), lo=np.percentile(bp[okp], 2.5),
                 hi=np.percentile(bp[okp], 97.5), events=int(y_t.sum()), n=len(y_t),
                 external_cindex=cindex(T.loc[[p for p in te if pd.notna(T.at[p, f'{task}_time'])], f'{task}_time'],
                                        T.loc[[p for p in te if pd.notna(T.at[p, f'{task}_time'])], f'{task}_event'],
                                        pub[[p for p in te if pd.notna(T.at[p, f'{task}_time'])]]))
        rows.append(r)
        boots['Published CNN (Mateus et al.)'] = (bp, okp); ref['Published CNN (Mateus et al.)'] = pub
        for a, c in ABLATION_CONTRASTS:      # descriptive paired contrasts that isolate one design choice each
            (ba, oa), (bc, oc) = boots[a], boots[c]; dd = (ba - bc)[oa & oc]
            abl.append(dict(task=task, model=a, versus=c, d=fauc(y_t, ref[a][t_inc].values) - fauc(y_t, ref[c][t_inc].values),
                            lo=np.percentile(dd, 2.5), hi=np.percentile(dd, 97.5), p=pboot(dd)))
    pd.DataFrame(abl).to_csv(W / 'fusion_ablation_contrasts.csv', index=False); print(pd.DataFrame(abl).round(3).to_string(index=False))
    R = pd.DataFrame(rows)
    # pre-specified primary comparisons (proposed vs published, proposed vs clinical + volume; 3 endpoints): Holm adjustment
    pm = R.model == 'Proposed (3D CNN + CT-FM + clinical)'
    pv = np.r_[R.loc[pm, 'p_vs_published'].values, R.loc[pm, 'p_vs_clinvol'].values]; adj = holm(pv)
    R.loc[pm, 'p_vs_published_holm'] = adj[:pm.sum()]; R.loc[pm, 'p_vs_clinvol_holm'] = adj[pm.sum():]
    R.to_csv(W / 'fusion_results.csv', index=False)
    S = pd.DataFrame({f'{t}|{n}': v for (t, n), v in scores.items()}); S.to_csv(W / 'fusion_scores.csv')
    pd.DataFrame({f'{t}|{n}': v for (t, n), v in oofs.items()}).to_csv(W / 'fusion_oof.csv')
    pd.set_option('display.width', 250); print(R.round(3).to_string(index=False))
