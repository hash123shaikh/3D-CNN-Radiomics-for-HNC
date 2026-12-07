"""
Step 16. Interventions on the RELEASED images themselves (no rebuild of the image content), peer review round 2.

 (a) Node removal: for each HN1 patient, the rebuilt label slice (primary = 1, nodal = 2) is registered to the released
     image (best of 8 orientations, centroid alignment, as in the shape audit). Released pixels under the registered
     nodal region (dilated by 2 px) are set to background. Area-matched control: the same number of pixels is removed
     from the primary part of the released tumour instead (outermost pixels first), so that tumour area falls equally
     but the nodes stay.
 (b) Placebo in the development cohort: published models on Canadian slices rebuilt with and without nodes.
 (c) Paired edits: every controlled edit of Fig. 2 as a paired AUC difference against the released image, in HN1 and
     in the Canadian cohort (27 DM events).
 (d) The seven HN1 distant metastases one by one: rank of each event under each input.
 Paired differences: bootstrap CI (4,000) and exact sign-flip permutation P (20,000 swaps of the two inputs per patient).
  python released_interventions.py -> ../work/ri_*.csv
"""
import numpy as np, pandas as pd, torch
from PIL import Image
from scipy import ndimage
from evaluate import fauc, bauc
from train import W
import published_cnn as PC
from published_nodes_lib import build, crop_c

rng = np.random.default_rng(16)
T = pd.read_csv(W / 'table.csv', index_col=0); G = pd.read_csv(W / 'geometry.csv', index_col=0)
T = T.loc[T.index.intersection(G.index)]
MODELS = {t: PC.load(c) for t, c in [('DM', 'model_dm_689.pth.tar'), ('OS', 'model_os_1341.pth.tar'), ('LR', 'model_lrf_2340.pth.tar')]}


def released(p):
    f = PC.R / 'pre-processed' / ('maastro_c' if p.startswith('HN1') else 'canada_c') / (p + '.png' if p.startswith('HN1') else f'HN-{p}.png')
    return np.array(Image.open(f)) if f.exists() else None


def label_slice(p):
    """Label slice (0/1/2) of the largest all-GTV cross-section, cropped exactly like build(p, 'primary+nodal')."""
    lab = np.load(W / 'vol' / f'{p}.npz')['lab']; M = lab > 0
    z = int(M.reshape(M.shape[0], -1).sum(1).argmax()); c = ndimage.center_of_mass(M[z])
    return crop_c(lab[z], c, 180)


def register(rel_mask, lab):
    """Best orientation + centroid shift of the rebuilt label slice onto the released mask (max Dice)."""
    cr = np.array(ndimage.center_of_mass(rel_mask)); best = (-1, None)
    for k in range(4):
        for fl in (False, True):
            L = np.rot90(lab, k); L = L[:, ::-1] if fl else L
            sh = cr - np.array(ndimage.center_of_mass(L > 0))
            Ls = ndimage.shift(L, sh, order=0)
            d = 2 * ((Ls > 0) & rel_mask).sum() / ((Ls > 0).sum() + rel_mask.sum())
            if d > best[0]: best = (d, Ls)
    return best


def score(imgs, t):
    with torch.no_grad():
        return MODELS[t](torch.tensor(np.stack(imgs).astype(np.float32) / 255)[:, None]).numpy()


def paired(y, a, b, B=4000, P=20000):
    """AUC(b) - AUC(a): bootstrap CI and exact sign-flip permutation P."""
    bi = rng.integers(0, len(y), (B, len(y))); A, ok = bauc(y, a, bi); Bb, _ = bauc(y, b, bi); d = (Bb - A)[ok]
    obs = fauc(y, b) - fauc(y, a)
    sw = rng.random((P, len(y))) < .5
    pa = np.where(sw, b, a); pb = np.where(sw, a, b)
    from scipy.stats import rankdata
    def aucs(S):
        R = rankdata(S, axis=1); n1 = y.sum(); n0 = len(y) - n1
        return ((R[:, y == 1]).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    null = aucs(pb) - aucs(pa)
    return obs, np.percentile(d, 2.5), np.percentile(d, 97.5), (np.abs(null) >= abs(obs) - 1e-12).mean()


# ------------------------------------------------------------------ (a) node removal on released HN1 images
hn = [p for p in T.index[T.dataset == 'MAASTRO'] if released(p) is not None]
rows, I = [], {'released': {}, 'nodes_removed': {}, 'area_control': {}}
for p in hn:
    r = released(p); m = r > 0; I['released'][p] = r
    lab = label_slice(p); has_nodes = (lab == 2).any()
    nr, ac, removed, dice = r.copy(), r.copy(), 0, np.nan
    if has_nodes:
        dice, L = register(m, lab)
        node = ndimage.binary_dilation(L == 2, iterations=2) & m
        nr[node] = 0; removed = int(node.sum())
        prim = m & ~node
        if removed:
            dist = ndimage.distance_transform_edt(prim)
            order = np.argsort(np.where(prim, dist, np.inf), axis=None)[:min(removed, prim.sum() - 1)]
            ac.flat[order] = 0
    I['nodes_removed'][p] = nr; I['area_control'][p] = ac
    rows.append(dict(patient_id=p, nodes_in_slice=bool(has_nodes), reg_dice=dice, area=int(m.sum()), removed=removed))
A = pd.DataFrame(rows).set_index('patient_id'); A.to_csv(W / 'ri_node_removal_patients.csv')
print('HN1 patients with nodes in the largest all-GTV slice:', int(A.nodes_in_slice.sum()), '/', len(A),
      '; median registration Dice', round(A.reg_dice.median(), 3), '; median share of area removed',
      round((A.removed / A.area)[A.removed > 0].median(), 3))
out = []; S = {}
for t in ['DM', 'OS', 'LR']:
    inc = [p for p in hn if T.at[p, f'{t}_incl']]; y = T.loc[inc, f'{t}_label'].values
    S[t] = {k: score([I[k][p] for p in inc], t) for k in I}
    for k in ['nodes_removed', 'area_control']:
        o, lo, hi, pp = paired(y, S[t]['released'], S[t][k])
        out.append(dict(analysis='HN1 released image edit', task=t, input=k, auc_ref=fauc(y, S[t]['released']), auc=fauc(y, S[t][k]),
                        delta=o, lo=lo, hi=hi, p_perm=pp, n=len(y), events=int(y.sum())))
    S[t]['inc'] = inc

# ------------------------------------------------------------------ (b) placebo in the Canadian cohort
ca = [p for p in T.index[T.dataset == 'HNPET']]
CP = {p: build(p, 'primary') for p in ca}; CA = {p: build(p, 'primary+nodal') for p in ca}
for t in ['DM', 'OS', 'LR']:
    inc = [p for p in ca if T.at[p, f'{t}_incl']]; y = T.loc[inc, f'{t}_label'].values
    a = score([CP[p] for p in inc], t); b = score([CA[p] for p in inc], t)
    o, lo, hi, pp = paired(y, a, b)
    out.append(dict(analysis='Canada rebuilt: all GTVs vs primary', task=t, input='all_gtv', auc_ref=fauc(y, a), auc=fauc(y, b),
                    delta=o, lo=lo, hi=hi, p_perm=pp, n=len(y), events=int(y.sum())))
    # same contrast in HN1 for reference
    incH = [p for p in hn if T.at[p, f'{t}_incl']]; yH = T.loc[incH, f'{t}_label'].values
    aH = score([build(p, 'primary') for p in incH], t); bH = score([build(p, 'primary+nodal') for p in incH], t)
    o, lo, hi, pp = paired(yH, aH, bH)
    out.append(dict(analysis='HN1 rebuilt: all GTVs vs primary', task=t, input='all_gtv', auc_ref=fauc(yH, aH), auc=fauc(yH, bH),
                    delta=o, lo=lo, hi=hi, p_perm=pp, n=len(yH), events=int(yH.sum())))
    if t == 'DM': S['DM']['rebuilt_primary'], S['DM']['rebuilt_all'] = aH, bH

# ------------------------------------------------------------------ (c) paired edits, HN1 and Canada
for coh, ids in [('HN1', hn), ('Canada', [p for p in ca if released(p) is not None])]:
    imgs = {p: released(p) for p in ids}; med = np.median([(a > 0).sum() for a in imgs.values()])
    V = {p: PC.variants(a, med) for p, a in imgs.items()}
    for t in ['DM', 'OS', 'LR']:
        inc = [p for p in ids if T.at[p, f'{t}_incl']]; y = T.loc[inc, f'{t}_label'].values
        ref = score([V[p]['original'] for p in inc], t)
        for k in ['shuffled', 'silhouette', 'binary', 'disc', 'sizenorm']:
            o, lo, hi, pp = paired(y, ref, score([V[p][k] for p in inc], t))
            out.append(dict(analysis=f'{coh} edit vs released', task=t, input=k, auc_ref=fauc(y, ref), auc=fauc(y, ref) + o,
                            delta=o, lo=lo, hi=hi, p_perm=pp, n=len(y), events=int(y.sum())))
R = pd.DataFrame(out); R.to_csv(W / 'ri_paired.csv', index=False)
pd.set_option('display.width', 220); print(R.round(3).to_string(index=False))

# ------------------------------------------------------------------ (d) the seven HN1 distant metastases
inc = S['DM']['inc']; y = T.loc[inc, 'DM_label'].values
ev = []
for i in np.where(y == 1)[0]:
    p = inc[i]
    d = dict(patient_id=p, N=T.loc[p, ['clin_n_n0', 'clin_n_n1', 'clin_n_n2', 'clin_n_n3']].astype(float).values.argmax(),
             separate_nodes=bool(G.at[p, 'vol_nodal'] > 0), whole_volume_cm3=round(G.at[p, 'vol_whole'], 1))
    for k, s in [('released', S['DM']['released']), ('nodes_removed', S['DM']['nodes_removed']), ('area_control', S['DM']['area_control']),
                 ('rebuilt_primary', S['DM']['rebuilt_primary']), ('rebuilt_all', S['DM']['rebuilt_all'])]:
        d[f'pct_{k}'] = round(100 * (s[y == 0] < s[i]).mean(), 1)   # share of non-events ranked below this event
    ev.append(d)
E = pd.DataFrame(ev); E.to_csv(W / 'ri_dm_events.csv', index=False); print(E.to_string(index=False))
