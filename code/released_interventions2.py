"""
Step 19. Further controls requested in peer review, round 3.
 (a) Node erasure on the released HN1 images with 0, 2 and 4 pixels of dilation; area-matched control (boundary of
     the primary, as before) and SPREAD-matched control: pixels are removed from the far tip of the primary tumour
     until the largest in-slice distance of the tumour falls as much as it fell when the nodes were erased.
     Per-patient dose-response (change in model logit versus share of area erased); separate versus abutting nodes.
 (b) Placebo with the faithful rebuild: adding nodal tumour in the Canadian cohort (all centres; HMR and CHUM only,
     the centres that contour nodes separately) versus HN1, and the cohort x nodes interaction (bootstrap of the
     difference of paired differences).
 (c) Audit robustness: share of released images closer to the all-GTV slice for area-change thresholds of 2-30%,
     and the null distribution of best-of-eight Dice against the slice of a random other patient.
 (d) C-index of the published DM model on all HN1 patients with follow-up (censored kept) for each input.
 (e) Benjamini-Hochberg adjustment over the family of image edits (ri_paired.csv).
  python released_interventions2.py -> ../work/ri2_*.csv
"""
import numpy as np, pandas as pd, torch
from scipy import ndimage
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
from evaluate import fauc, bauc
from train import W, cindex
import published_cnn as PC
from published_nodes_lib import crop_c
from revision_checks_lib import released, best_dice
from rebuild_faithful import build_faithful, score

rng = np.random.default_rng(19)
T = pd.read_csv(W / 'table.csv', index_col=0); G = pd.read_csv(W / 'geometry.csv', index_col=0)
T = T.loc[T.index.intersection(G.index)]
hn = [p for p in T.index[T.dataset == 'MAASTRO'] if released(p) is not None]


def label_slice(p):
    lab = np.load(W / 'vol' / f'{p}.npz')['lab']; M = lab > 0
    z = int(M.reshape(M.shape[0], -1).sum(1).argmax()); return crop_c(lab[z], ndimage.center_of_mass(M[z]), 180)


def register(rel, lab):
    cr = np.array(ndimage.center_of_mass(rel)); best = (-1, None)
    for k in range(4):
        for fl in (False, True):
            L = np.rot90(lab, k); L = L[:, ::-1] if fl else L
            Ls = ndimage.shift(L, cr - np.array(ndimage.center_of_mass(L > 0)), order=0)
            d = 2 * ((Ls > 0) & rel).sum() / ((Ls > 0).sum() + rel.sum())
            if d > best[0]: best = (d, Ls)
    return best


def maxdist(m):
    pts = np.argwhere(m)
    return pdist(pts[::max(1, len(pts) // 800)]).max() if len(pts) > 1 else 0.0


def paired(y, a, b, B=4000):
    bi = rng.integers(0, len(y), (B, len(y))); A, ok = bauc(y, a, bi); Bb, _ = bauc(y, b, bi); d = (Bb - A)[ok]
    return fauc(y, b) - fauc(y, a), np.percentile(d, 2.5), np.percentile(d, 97.5)


# ------------------------------------------------------------------ (a) erasure variants on released HN1 images
I = {k: {} for k in ['released', 'nodes_d0', 'nodes_d2', 'nodes_d4', 'area_control', 'spread_control']}
pr = []
for p in hn:
    r = released(p); m = r > 0
    for k in I: I[k][p] = r.copy()
    lab = label_slice(p)
    if not (lab == 2).any():
        continue
    dice, L = register(m, lab)
    d0 = maxdist(m)
    for dil, key in [(0, 'nodes_d0'), (2, 'nodes_d2'), (4, 'nodes_d4')]:
        node = (ndimage.binary_dilation(L == 2, iterations=dil) if dil else (L == 2)) & m
        I[key][p][node] = 0
        if dil == 2: node2 = node
    removed = int(node2.sum()); prim = m & ~node2
    abut = bool((ndimage.binary_dilation(L == 2, iterations=3) & (L == 1)).any())
    d_nodes = maxdist(m & ~node2)
    if removed and prim.sum() > removed:
        # area-matched: boundary of the primary first
        dist = ndimage.distance_transform_edt(prim)
        I['area_control'][p].flat[np.argsort(np.where(prim, dist, np.inf), axis=None)[:removed]] = 0
        # spread-matched: remove the far tip of the primary until the largest distance falls as much as with node erasure
        pts = np.argwhere(prim); c = pts.mean(0); far = pts[np.argmax(((pts - c) ** 2).sum(1))]
        u = (far - c) / (np.linalg.norm(far - c) + 1e-9); order = pts[np.argsort(-((pts - c) @ u))]
        target = d0 - (d0 - d_nodes); keep = m.copy(); step = max(1, len(order) // 200); i = 0
        while i < int(.9 * len(order)) and maxdist(keep) > target:
            keep[tuple(order[i:i + step].T)] = False; i += step
        sc = r.copy(); sc[~keep] = 0; I['spread_control'][p] = sc
        d_spread = maxdist(keep); n_spread = int((m & ~keep).sum())
    else:
        d_spread, n_spread = np.nan, 0
    pr.append(dict(patient_id=p, reg_dice=dice, area=int(m.sum()), removed=removed, abutting=abut,
                   components_before=ndimage.label(m)[1], components_after=ndimage.label(m & ~node2)[1],
                   maxdist_before=d0, maxdist_nodes=d_nodes, maxdist_spread_control=d_spread, removed_spread_control=n_spread))
PR = pd.DataFrame(pr).set_index('patient_id')
rows = []
for t in ['DM', 'OS', 'LR']:
    inc = [p for p in hn if T.at[p, f'{t}_incl']]; y = T.loc[inc, f'{t}_label'].values
    S = {k: score([I[k][p] for p in inc], t) for k in I}
    for k in list(I)[1:]:
        o, lo, hi = paired(y, S['released'], S[k])
        rows.append(dict(analysis='HN1 released image', task=t, input=k, auc_ref=fauc(y, S['released']), auc=fauc(y, S[k]), delta=o, lo=lo, hi=hi,
                         events=int(y.sum()), n=len(y)))
    if t == 'DM':
        lg = lambda s: np.log(np.clip(s, 1e-6, 1 - 1e-6) / np.clip(1 - s, 1e-6, 1))
        dl = pd.Series(lg(S['nodes_d2']) - lg(S['released']), index=inc)
        sub = PR.index.intersection(inc)
        PR.loc[sub, 'dm_logit_change'] = dl.loc[sub]
        PR.loc[sub, 'dm_event'] = T.loc[sub, 'DM_label']
        dm_scores = S
PR.to_csv(W / 'ri2_erasure_patients.csv')
E = PR[PR.removed > 0]
print('patients with nodes erased', len(E), '| components reduced', int((E.components_after < E.components_before).sum()),
      '| abutting', int(E.abutting.sum()), '| median max-distance change nodes', round((E.maxdist_before - E.maxdist_nodes).median(), 1),
      'spread-control', round((E.maxdist_before - E.maxdist_spread_control).median(), 1),
      '| median pixels removed spread-control / nodes', int(E.removed_spread_control.median()), int(E.removed.median()))
dr = spearmanr(E.removed / E.area, E.dm_logit_change, nan_policy='omit')
print('dose-response (share erased vs DM logit change): rho', round(dr.correlation, 3), 'P', round(dr.pvalue, 4))
ev = E[E.dm_event == 1]; print('events among erased:', len(ev), 'abutting', int(ev.abutting.sum()))

# ------------------------------------------------------------------ (b) placebo with the faithful rebuild + interaction
def contrast(ids, t):
    inc = [p for p in ids if T.at[p, f'{t}_incl']]; y = T.loc[inc, f'{t}_label'].values
    a = score([build_faithful(p, 'primary', 1) for p in inc], t); b = score([build_faithful(p, 'all', 1) for p in inc], t)
    return y, a, b
for t in ['DM', 'OS', 'LR']:
    res = {}
    for name, ids in [('HN1', hn), ('Canada', list(T.index[T.dataset == 'HNPET'])), ('HMR+CHUM', list(T.index[T.centre.isin(['HMR', 'CHUM'])]))]:
        y, a, b = contrast(ids, t); res[name] = (y, a, b)
        o, lo, hi = paired(y, a, b)
        rows.append(dict(analysis=f'faithful rebuild, add nodes: {name}', task=t, input='all_gtv', auc_ref=fauc(y, a), auc=fauc(y, b), delta=o, lo=lo, hi=hi,
                         events=int(y.sum()), n=len(y)))
    for name in ['Canada', 'HMR+CHUM']:
        yh, ah, bh_ = res['HN1']; yc, ac, bc = res[name]
        ih = rng.integers(0, len(yh), (4000, len(yh))); ic = rng.integers(0, len(yc), (4000, len(yc)))
        Ah, okh = bauc(yh, ah, ih); Bh, _ = bauc(yh, bh_, ih); Ac, okc = bauc(yc, ac, ic); Bc, _ = bauc(yc, bc, ic)
        ok = okh & okc; dd = ((Bh - Ah) - (Bc - Ac))[ok]
        obs = (fauc(yh, bh_) - fauc(yh, ah)) - (fauc(yc, bc) - fauc(yc, ac))
        rows.append(dict(analysis=f'interaction HN1 vs {name}', task=t, input='difference of differences', delta=obs,
                         lo=np.percentile(dd, 2.5), hi=np.percentile(dd, 97.5), p_boot=min(1, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))))
R = pd.DataFrame(rows); R.to_csv(W / 'ri2_paired.csv', index=False)
pd.set_option('display.width', 220); print(R.round(3).to_string(index=False))

# ------------------------------------------------------------------ (c) audit robustness
A = pd.read_csv(W / 'png_audit.csv', index_col=0); SH = pd.read_csv(W / 'rev_audit_shape.csv', index_col=0).join(A[['union_max', 'prim_max']])
sw = []
for th in [.02, .05, .10, .20, .30]:
    D = SH[SH.union_max > (1 + th) * SH.prim_max]
    for coh, g in [('HN1', D[D.centre == 'HN1']), ('Canada', D[D.centre != 'HN1'])]:
        sw.append(dict(threshold=th, cohort=coh, n=len(g), closer_to_all=int((g.dice_all > g.dice_primary).sum())))
SW = pd.DataFrame(sw); SW.to_csv(W / 'ri2_audit_threshold.csv', index=False); print(SW.to_string(index=False))
from published_nodes_lib import build
pool = [p for p in hn if SH.at[p, 'union_max'] > 1.1 * SH.at[p, 'prim_max']]
null = []
for p in pool:
    q = rng.choice([x for x in pool if x != p]); null.append(best_dice(released(p) > 0, build(q, 'primary+nodal') > 0))
print('null best-of-8 Dice vs random patient: median', round(np.median(null), 3), '95th pct', round(np.percentile(null, 95), 3),
      '| observed median Dice with own all-GTV slice', round(SH.loc[pool, 'dice_all'].median(), 3))
pd.DataFrame({'null_dice': null}).to_csv(W / 'ri2_audit_null.csv', index=False)

# ------------------------------------------------------------------ (d) C-index with censoring, published DM model
fu = [p for p in hn if pd.notna(T.at[p, 'DM_time'])]
ci = []
for k, imgs in [('released', [I['released'][p] for p in fu]), ('nodes erased', [I['nodes_d2'][p] for p in fu]),
                ('faithful rebuild, primary', [build_faithful(p, 'primary', 1) for p in fu]), ('faithful rebuild, all GTVs', [build_faithful(p, 'all', 1) for p in fu])]:
    s = score(imgs, 'DM'); ci.append(dict(input=k, cindex=cindex(T.loc[fu, 'DM_time'], T.loc[fu, 'DM_event'], s), n=len(fu), events=int(T.loc[fu, 'DM_event'].sum())))
CI = pd.DataFrame(ci); CI.to_csv(W / 'ri2_cindex.csv', index=False); print(CI.round(3).to_string(index=False))

# ------------------------------------------------------------------ (e) multiplicity over the edit family
P = pd.read_csv(W / 'ri_paired.csv'); P['p_bh'] = multipletests(P.p_perm, method='fdr_bh')[1]
P.to_csv(W / 'ri_paired_bh.csv', index=False)
print(P[['analysis', 'task', 'input', 'delta', 'p_perm', 'p_bh']].round(3).to_string(index=False))
