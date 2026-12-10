"""
Checks added in revision 11 (exploratory; requested in review round 11).
  A. Nodal-mask swap (HN1). The 15 fixed-epoch networks per endpoint of the 3D whole-disease CNN (m6_whole_ctx; CT,
     primary mask, nodal mask) and of the masks-only CNN (c_mask3d; primary mask, nodal mask) are re-scored with each
     patient's nodal-mask channel replaced by the nodal mask of another HN1 patient:
       swap_same_N   another patient with the same N category (keeps the nodal-stage information of the mask, removes
                     the patient-specific nodal content)
       swap_any      any other patient (removes both)
     The patient's own CT and primary mask are kept (in m6 the CT inside the patient's own nodes is unchanged). Each swap
     is repeated 20 times; the AUC is averaged over repetitions and the paired difference against the intact input is
     bootstrapped (4,000 resamples, repetition-averaged scores). If the AUC is kept under swap_same_N but lost under
     swap_any, the signal is carried by the stage-level presence and size of the nodal mask rather than by the
     patient's own nodal tumour.
  B. Random-location erasure control for the published network (released HN1 images): the same number of pixels as
     the erased nodal tumour is removed as one compact blob centred on a random pixel of the primary tumour
     (20 repetitions), in addition to the boundary and tip controls of released_interventions2.py.
  python round11_checks.py [B] -> ../work/r11_mask_swap.csv, ../work/r11_random_erasure.csv   (B: part B only)
"""
import json
import numpy as np, pandas as pd, torch
from scipy import ndimage
import train as TR
from evaluate import fauc, bauc

W = TR.W; DEV = TR.DEV; SEEDS = (1, 2, 3); NREP = 20; NB = 4000
rng = np.random.default_rng(111)
T = pd.read_csv(W / 'table.csv', index_col=0)
ids = json.load(open(W / 'inputs' / 'ids.json')); pos = {p: i for i, p in enumerate(ids)}
T = T.loc[[p for p in T.index if p in pos]]
te = list(T.index[T.dataset == 'MAASTRO'])
ncat = T.loc[te, ['clin_n_n0', 'clin_n_n1', 'clin_n_n2', 'clin_n_n3']].values.argmax(1)


def perms(same_n):
    out = []
    for _ in range(NREP):
        idx = np.arange(len(te))
        for g in (np.unique(ncat) if same_n else [None]):
            m = np.where(ncat == g)[0] if same_n else idx
            if len(m) < 2: continue
            p = m.copy()
            while True:                      # derangement within the group
                rng.shuffle(p)
                if not (p == m).any() or len(m) < 3: break
            idx = idx.copy(); idx[m] = p
        out.append(idx)
    return out


PERMS = {'swap_same_N': perms(True), 'swap_any': perms(False)}


def run_net(variant, nch, nodal_ch):
    A = np.load(W / 'inputs' / f'{variant}.npy', mmap_mode='r')
    X = torch.tensor(np.asarray(A[[pos[p] for p in te]], dtype=np.float16)).to(DEV)
    nod = X[:, nodal_ch].clone()

    def score(model, perm=None):
        model.eval(); out = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for i in range(0, len(te), 16):
                x = X[i:i + 16].float().clone()
                if perm is not None: x[:, nodal_ch] = nod[perm[i:i + 16]].float()
                out.append(model(x).float().cpu())
        return torch.cat(out).numpy().ravel()

    rows = []
    for task in ['DM', 'LR', 'OS']:
        feats = {'intact': []} | {k: [[] for _ in range(NREP)] for k in PERMS}
        for f in range(1, 6):
            per = {'intact': []} | {k: [[] for _ in range(NREP)] for k in PERMS}; val = []
            for s in SEEDS:
                tag = f'{variant}__{task}__cv{f}__s{s}__bce__last'
                m = TR.CNN3D(nch).to(DEV); m.load_state_dict(torch.load(W / 'weights' / f'{tag}.pt', map_location=DEV))
                per['intact'].append(score(m))
                for k, P in PERMS.items():
                    for r, pr in enumerate(P): per[k][r].append(score(m, pr))
                Pv = pd.read_csv(W / 'preds' / f'{tag}.csv', index_col=0); val.append(Pv.score[Pv.part == 'val'])
            v = pd.concat(val, axis=1).mean(1); mu, sd = v.mean(), v.std()
            feats['intact'].append((np.mean(per['intact'], 0) - mu) / sd)
            for k in PERMS:
                for r in range(NREP): feats[k][r].append((np.mean(per[k][r], 0) - mu) / sd)
        inc = [i for i, p in enumerate(te) if T.at[p, f'{task}_incl']]; y = T.loc[[te[i] for i in inc], f'{task}_label'].values.astype(int)
        bi = rng.integers(0, len(y), (NB, len(y)))
        base = np.mean(feats['intact'], 0)[inc]; bb, okb = bauc(y, base, bi)
        rows.append(dict(network=variant, task=task, input='intact', auc=fauc(y, base), auc_rep_lo=np.nan, auc_rep_hi=np.nan,
                         d_vs_intact=0.0, d_lo=np.nan, d_hi=np.nan, events=int(y.sum()), n=len(y)))
        for k in PERMS:
            reps = [np.mean(feats[k][r], 0)[inc] for r in range(NREP)]
            aucs = [fauc(y, e) for e in reps]; e = np.mean(reps, 0)
            b, ok = bauc(y, e, bi); d = (b - bb)[ok & okb]
            rows.append(dict(network=variant, task=task, input=k, auc=np.mean(aucs), auc_rep_lo=np.min(aucs), auc_rep_hi=np.max(aucs),
                             d_vs_intact=np.mean(aucs) - fauc(y, base), d_lo=np.percentile(d, 2.5), d_hi=np.percentile(d, 97.5),
                             events=int(y.sum()), n=len(y)))
        print(pd.DataFrame(rows).round(3).tail(3).to_string(index=False), flush=True)
    return rows


import sys
if 'B' not in sys.argv[1:]:
    A = pd.DataFrame(run_net('m6_whole_ctx', 3, 2) + run_net('c_mask3d', 2, 1))
    A.to_csv(W / 'r11_mask_swap.csv', index=False)

# ------------------------------------------------------------------ B. random-location erasure (published network)
from revision_checks_lib import released
from rebuild_faithful import score as pscore
from published_nodes_lib import crop_c


def label_slice(p):          # as in released_interventions2.py (that module runs its analyses on import)
    lab = np.load(W / 'vol' / f'{p}.npz')['lab']; M = lab > 0
    z = int(M.reshape(M.shape[0], -1).sum(1).argmax()); return crop_c(lab[z], ndimage.center_of_mass(M[z]), 180)


def register(rel, lab):      # as in released_interventions2.py
    cr = np.array(ndimage.center_of_mass(rel)); best = (-1, None)
    for k in range(4):
        for fl in (False, True):
            L = np.rot90(lab, k); L = L[:, ::-1] if fl else L
            Ls = ndimage.shift(L, cr - np.array(ndimage.center_of_mass(L > 0)), order=0)
            d = 2 * ((Ls > 0) & rel).sum() / ((Ls > 0).sum() + rel.sum())
            if d > best[0]: best = (d, Ls)
    return best

hn = [p for p in T.index[T.dataset == 'MAASTRO'] if released(p) is not None]
IMG = {'released': {}, 'nodes_d2': {}}; RND = [dict() for _ in range(NREP)]
for p in hn:
    r = released(p); m = r > 0
    IMG['released'][p] = r.copy(); IMG['nodes_d2'][p] = r.copy()
    for R in RND: R[p] = r.copy()
    lab = label_slice(p)
    if not (lab == 2).any(): continue
    _, L = register(m, lab)
    node = ndimage.binary_dilation(L == 2, iterations=2) & m
    IMG['nodes_d2'][p][node] = 0     # nodes erased in every patient, as in released_interventions2.py
    removed = int(node.sum()); prim = m & ~node
    if not removed or prim.sum() <= removed: continue   # as for the area control there: image left unchanged
    pts = np.argwhere(prim)
    for R in RND:
        c = pts[rng.integers(len(pts))]
        d = ((pts - c) ** 2).sum(1); sel = pts[np.argsort(d)[:removed]]
        R[p][tuple(sel.T)] = 0
rows = []
for t in ['DM', 'LR', 'OS']:
    inc = [p for p in hn if T.at[p, f'{t}_incl']]; y = T.loc[inc, f'{t}_label'].values.astype(int)
    s0 = pscore([IMG['released'][p] for p in inc], t); sn = pscore([IMG['nodes_d2'][p] for p in inc], t)
    sr = [pscore([R[p] for p in inc], t) for R in RND]; ar = [fauc(y, s) for s in sr]; er = np.mean(sr, 0)
    bi = rng.integers(0, len(y), (NB, len(y))); b0, ok0 = bauc(y, s0, bi)
    for name, s, extra in [('nodes erased', sn, None), ('random blob, same area', er, ar)]:
        b, ok = bauc(y, s, bi); d = (b - b0)[ok & ok0]
        rows.append(dict(task=t, input=name, auc_released=fauc(y, s0), auc=(np.mean(extra) if extra else fauc(y, s)),
                         auc_rep_lo=(min(extra) if extra else np.nan), auc_rep_hi=(max(extra) if extra else np.nan),
                         d=(np.mean(extra) if extra else fauc(y, s)) - fauc(y, s0), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                         events=int(y.sum()), n=len(y)))
B = pd.DataFrame(rows); B.to_csv(W / 'r11_random_erasure.csv', index=False); print(B.round(3).to_string(index=False))
