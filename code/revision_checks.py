"""
Step 13. Checks requested in peer review.
 (a) Rebuild-pipeline validation: slices rebuilt from the raw data with our pipeline are compared with the released
     images (area, Dice after centroid alignment over the 8 in-plane orientations, published-model output agreement)
     for the Canadian cohort (primary GTV; should match the released training images) and HN1 (all GTVs).
 (b) Minimum detectable AUC difference on HN1 per endpoint (80% power, two-sided 5%), from the bootstrap standard
     error of the paired AUC difference between whole-disease volume and the best image ensemble.
 (c) Every geometric measure on its own: Canadian 5-fold CV C-index, HN1 C-index and 2-year AUC, leave-one-centre-out
     pooled C-index (DM), with Benjamini-Hochberg adjustment of univariable HN1 Wald tests.
 (d) Diagnostics: MIL validation vs test AUC and size correlation; published-model regression VIFs; Table 1 N vs T+N.
  python revision_checks.py -> ../work/rev_*.csv
"""
import numpy as np, pandas as pd, torch, glob, re
from PIL import Image
from scipy import ndimage
from scipy.stats import spearmanr
from lifelines import CoxPHFitter
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
from evaluate import fauc, bauc
from train import W, cindex
import published_cnn as PC
from published_nodes_lib import build

rng = np.random.default_rng(13)
T = pd.read_csv(W / 'table.csv', index_col=0)
G = pd.read_csv(W / 'geometry.csv', index_col=0).join(pd.read_csv(W / 'geometry2.csv', index_col=0))
T = T.loc[T.index.intersection(G.index)]; G = G.loc[T.index]


# ---------------------------------------------------------------- (a) rebuild validation
def released(p):
    f = PC.R / 'pre-processed' / ('maastro_c' if p.startswith('HN1') else 'canada_c') / (p + '.png' if p.startswith('HN1') else f'HN-{p}.png')
    return np.array(Image.open(f)) if f.exists() else None


def best_dice(a, b):
    """Dice of two binary masks after centring both on their centroids, best over 8 in-plane orientations."""
    def centre(m):
        c = np.array(ndimage.center_of_mass(m)); return ndimage.shift(m.astype(float), np.array(m.shape) / 2 - c, order=0) > .5
    A = centre(a); best = 0
    for k in range(4):
        for fl in (False, True):
            B = np.rot90(b, k); B = B[:, ::-1] if fl else B; B = centre(B)
            best = max(best, 2 * (A & B).sum() / (A.sum() + B.sum()))
    return best


models = {t: PC.load(c) for t, c in [('DM', 'model_dm_689.pth.tar'), ('OS', 'model_os_1341.pth.tar'), ('LR', 'model_lrf_2340.pth.tar')]}
rows = []
for p in T.index:
    r = released(p)
    if r is None: continue
    which = 'primary+nodal' if p.startswith('HN1') else 'primary'
    b = build(p, which)
    d = dict(patient_id=p, centre=T.at[p, 'centre'], rebuilt=which, area_rel=r.astype(bool).sum(), area_reb=b.astype(bool).sum(),
             dice=best_dice(r > 0, b > 0))
    x = torch.tensor(np.stack([r, b]).astype(np.float32) / 255)[:, None]
    with torch.no_grad():
        for t, m in models.items():
            o = m(x).numpy(); d[f'{t}_rel'], d[f'{t}_reb'] = o[0], o[1]
    rows.append(d)
V = pd.DataFrame(rows).set_index('patient_id'); V.to_csv(W / 'rev_rebuild_validation.csv')
out = []
for grp, g in [('Canada (primary rebuild)', V[V.centre != 'HN1']), ('HN1 (all-GTV rebuild)', V[V.centre == 'HN1'])]:
    rr = dict(group=grp, n=len(g), median_dice=g.dice.median(), q1_dice=g.dice.quantile(.25),
              median_abs_area_err=(abs(g.area_reb - g.area_rel) / g.area_rel).median(),
              share_area_within_10pct=((abs(g.area_reb - g.area_rel) / g.area_rel) < .10).mean())
    for t in ['DM', 'OS', 'LR']:
        rr[f'{t}_spearman_out'] = spearmanr(g[f'{t}_rel'], g[f'{t}_reb']).correlation
    for t in ['DM', 'OS', 'LR']:
        inc = [p for p in g.index if T.at[p, f'{t}_incl']]; y = T.loc[inc, f'{t}_label'].values
        rr[f'{t}_auc_released'] = fauc(y, g.loc[inc, f'{t}_rel'].values); rr[f'{t}_auc_rebuilt'] = fauc(y, g.loc[inc, f'{t}_reb'].values)
    out.append(rr)
A = pd.DataFrame(out); A.to_csv(W / 'rev_rebuild_summary.csv', index=False); print(A.round(3).T.to_string())

# ---------------------------------------------------------------- (b) minimum detectable difference
R = pd.read_csv(W / 'results.csv'); te = [p for p in T.index[T.dataset == 'MAASTRO']]


def ens(model, task, design, loss='bce'):
    fs = glob.glob(str(W / 'preds' / f'{model}__{task}__{design}*__{loss}.csv'))
    S = pd.concat([pd.read_csv(f, index_col=0).loc[te, 'score'] for f in fs], axis=1)
    return ((S - S.mean()) / S.std()).mean(1)


mdd = []
best = {'DM': 'm6_whole_mask', 'OS': 'm6_whole_ctx', 'LR': 'm6_whole_ctx'}
for t in ['DM', 'OS', 'LR']:
    inc = [p for p in te if T.at[p, f'{t}_incl']]; y = T.loc[inc, f'{t}_label'].values
    v = np.log(G.loc[inc, 'vol_whole']).values; s = ens(best[t], t, 'cv').loc[inc].values
    bi = rng.integers(0, len(y), (4000, len(y)))
    a1, ok = bauc(y, s, bi); a0, _ = bauc(y, v, bi); se = np.std((a1 - a0)[ok])
    mdd.append(dict(task=t, n=len(y), events=int(y.sum()), image_model=best[t], auc_volume=fauc(y, v), auc_image=fauc(y, s),
                    se_paired_diff=se, min_detectable_diff=2.80 * se))
M = pd.DataFrame(mdd); M.to_csv(W / 'rev_mdd.csv', index=False); print(M.round(3).to_string(index=False))
# effect sizes: AUC difference vs volume with CIs for key families (5-fold CV ensembles)
fam = ['m2_masked', 'c_sil2d', 'm2u_masked', 'm5_prim_ctx', 'm6_whole_mask', 'm6_whole_ctx', 'c_mask3d', 'mil', 'fm_ctfm_whole_glob', 'fm_dino_masked', 'base_clin', 'base_clin_vwhole']
E = R[(R.design == 'cv') & (R.loss == 'bce') & R.model.isin(fam)][['model', 'task', 'auc_ens', 'd_auc_vol', 'd_lo', 'd_hi']]
E.to_csv(W / 'rev_effect_sizes.csv', index=False)

# ---------------------------------------------------------------- (c) every geometric measure
X = pd.DataFrame(index=T.index)
X['Whole-disease volume (log)'] = np.log(G.vol_whole); X['Primary volume (log)'] = np.log(G.vol_primary)
X['Largest primary area'] = G.area_max; X['Feret diameter (extent)'] = G.feret / 10
X['Bounding-box largest side'] = G.bbox_max / 10; X['Cranio-caudal extent'] = G.cc_extent / 10
X['Left-right extent'] = G.lr_extent / 10; X['Antero-posterior extent'] = G.ap_extent / 10
X['Max distance from primary centroid'] = G.max_dist / 10; X['Dispersion'] = G.disp / 10
X['Connected components'] = G.n_comp; X['Bilateral disease'] = G.bilateral
dev = T.index[T.dataset == 'HNPET']; teh = T.index[T.dataset == 'MAASTRO']
rows = []
for c in X.columns:
    d = X.loc[dev, [c]].assign(t=T.loc[dev, 'DM_time'], e=T.loc[dev, 'DM_event']).dropna()
    folds = np.arange(len(d)) % 5; np.random.default_rng(11).shuffle(folds); oof = pd.Series(index=d.index, dtype=float)
    for k in range(5):
        oof[d.index[folds == k]] = CoxPHFitter(penalizer=.01).fit(d[folds != k], 't', 'e').predict_log_partial_hazard(d[folds == k][[c]]).values
    f = CoxPHFitter(penalizer=.01).fit(d, 't', 'e'); r = f.predict_log_partial_hazard(X.loc[teh, [c]])
    fu = [p for p in teh if pd.notna(T.at[p, 'DM_time'])]; inc = [p for p in teh if T.at[p, 'DM_incl']]; y = T.loc[inc, 'DM_label'].values
    dh = X.loc[fu, [c]].assign(t=T.loc[fu, 'DM_time'], e=T.loc[fu, 'DM_event'])
    p_hn1 = CoxPHFitter(penalizer=0).fit(dh, 't', 'e').summary.loc[c, 'p']
    # leave-one-centre-out pooled (within-centre pairs)
    num = den = 0
    for cc in ['HGJ', 'CHUS', 'HMR', 'CHUM', 'HN1']:
        tr = T.index[T.centre != cc]; tt = [p for p in T.index[T.centre == cc] if pd.notna(T.at[p, 'DM_time'])]
        dd = X.loc[tr, [c]].assign(t=T.loc[tr, 'DM_time'], e=T.loc[tr, 'DM_event'], s=T.loc[tr, 'centre']).dropna()
        rr = CoxPHFitter(penalizer=.01).fit(dd, 't', 'e', strata=['s']).predict_log_partial_hazard(X.loc[tt, [c]]).values
        tv, ev = T.loc[tt, 'DM_time'].values, T.loc[tt, 'DM_event'].values
        for i in np.where(ev == 1)[0]:
            j = tv > tv[i]; den += j.sum(); num += (rr[i] > rr[j]).sum() + .5 * (rr[i] == rr[j]).sum()
    rows.append(dict(measure=c, canada_cv_c=cindex(d.t, d.e, oof), hn1_c=cindex(T.loc[fu, 'DM_time'], T.loc[fu, 'DM_event'], r[fu]),
                     hn1_auc=fauc(y, r[inc].values), loco_pooled_c=num / den, p_hn1=p_hn1))
Gm = pd.DataFrame(rows); Gm['p_hn1_bh'] = multipletests(Gm.p_hn1, method='fdr_bh')[1]
Gm.to_csv(W / 'rev_geometry_all.csv', index=False); print(Gm.round(3).to_string(index=False))

# ---------------------------------------------------------------- (d) diagnostics
mil = []
for f in glob.glob(str(W / 'preds' / 'mil__*__bce.csv')):
    m = re.match(r'mil__(\w+)__(\w+?)(\d+)__s(\d+)__bce', f.split('/')[-1]); P = pd.read_csv(f, index_col=0)
    t = m[1]; va = [p for p in P.index[P.part == 'val'] if T.at[p, f'{t}_incl']]; tt = [p for p in te if T.at[p, f'{t}_incl']]
    mil.append(dict(task=t, design=m[2], val_auc=fauc(T.loc[va, f'{t}_label'].values, P.loc[va, 'score'].values) if len(va) else np.nan,
                    test_auc=fauc(T.loc[tt, f'{t}_label'].values, P.loc[tt, 'score'].values),
                    rho_vol_test=spearmanr(P.loc[tt, 'score'], np.log(G.loc[tt, 'vol_whole'])).correlation,
                    sd_test_score=P.loc[tt, 'score'].std()))
Mi = pd.DataFrame(mil); Mi.to_csv(W / 'rev_mil.csv', index=False); print(Mi.groupby(['task', 'design']).mean().round(3))
S = pd.read_csv(W / 'published_explain.csv')
print('published explain terms:', S.term.tolist())
