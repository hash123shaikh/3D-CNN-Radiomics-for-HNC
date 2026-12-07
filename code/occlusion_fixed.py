"""
Occlusion analysis of the 3D whole-disease CNN used in the proposed model (the same 15 fixed-epoch networks per endpoint:
five CV folds x seeds 1-3, final epoch; weights saved by train.py --select last). HN1 is re-scored with
  intact       unchanged input
  no_nodes     nodal voxels set to 0 in the CT channel and nodal mask zeroed
  no_primary   primary voxels set to 0 in the CT channel and primary mask zeroed
  masks_only   CT channel zeroed (only the two masks remain)
  ct_only      both mask channels zeroed
The CNN score is formed exactly as in fusion_model.cnn_feature (mean over seeds, z-scored with the fold's validation
statistics of the intact input, mean over folds), so 'intact' reproduces the 3D CNN score of the main analysis.
  python occlusion_fixed.py -> ../work/occlusion_fixed.csv
"""
import json
import numpy as np, pandas as pd, torch
import train as TR
from evaluate import fauc, bauc

W = TR.W; DEV = TR.DEV; SEEDS = (1, 2, 3); KINDS = ['intact', 'no_nodes', 'no_primary', 'masks_only', 'ct_only']
rng = np.random.default_rng(4)
T = pd.read_csv(W / 'table.csv', index_col=0)
ids = json.load(open(W / 'inputs' / 'ids.json')); pos = {p: i for i, p in enumerate(ids)}
T = T.loc[[p for p in T.index if p in pos]]
A = np.load(W / 'inputs' / 'm6_whole_ctx.npy', mmap_mode='r')
te = list(T.index[T.dataset == 'MAASTRO'])
X = torch.tensor(np.asarray(A[[pos[p] for p in te]], dtype=np.float16)).to(DEV)


def occl(x, kind):
    x = x.clone()
    if kind == 'no_nodes':
        n = x[:, 2] > .5; x[:, 0][n] = 0; x[:, 2] = 0
    elif kind == 'no_primary':
        p = x[:, 1] > .5; x[:, 0][p] = 0; x[:, 1] = 0
    elif kind == 'masks_only':
        x[:, 0] = 0
    elif kind == 'ct_only':
        x[:, 1:] = 0
    return x


def score(model, kind):
    model.eval(); out = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for i in range(0, len(te), 16):
            out.append(model(occl(X[i:i + 16].float(), kind)).float().cpu())
    return torch.cat(out).numpy()


rows = []
for task in ['DM', 'LR', 'OS']:
    feats = {k: [] for k in KINDS}
    for f in range(1, 6):
        per = {k: [] for k in KINDS}; val = []
        for s in SEEDS:
            tag = f'm6_whole_ctx__{task}__cv{f}__s{s}__bce__last'
            m = TR.CNN3D(3).to(DEV); m.load_state_dict(torch.load(W / 'weights' / f'{tag}.pt', map_location=DEV))
            for k in KINDS: per[k].append(score(m, k))
            P = pd.read_csv(W / 'preds' / f'{tag}.csv', index_col=0); val.append(P.score[P.part == 'val'])
        v = pd.concat(val, axis=1).mean(1); mu, sd = v.mean(), v.std()
        for k in KINDS: feats[k].append((np.mean(per[k], 0) - mu) / sd)
    inc = [i for i, p in enumerate(te) if T.at[p, f'{task}_incl']]; y = T.loc[[te[i] for i in inc], f'{task}_label'].values
    bi = rng.integers(0, len(y), (4000, len(y)))
    base = np.mean(feats['intact'], 0)[inc]; bb, okb = bauc(y, base, bi)
    for k in KINDS:
        e = np.mean(feats[k], 0)[inc]; b, ok = bauc(y, e, bi); d = (b - bb)[ok & okb]
        rows.append(dict(task=task, input=k, auc=fauc(y, e), lo=np.percentile(b[ok], 2.5), hi=np.percentile(b[ok], 97.5),
                         d_vs_intact=fauc(y, e) - fauc(y, base), d_lo=np.percentile(d, 2.5), d_hi=np.percentile(d, 97.5)))
    print(pd.DataFrame(rows).round(3).tail(5).to_string(index=False), flush=True)
pd.DataFrame(rows).to_csv(W / 'occlusion_fixed.csv', index=False)
