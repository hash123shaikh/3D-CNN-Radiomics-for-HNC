"""
Step 11. What does the 3D whole-tumour model use?  Train m6_whole_ctx (channels: CT window, primary mask,
nodal mask) for DM/OS/LR (cohort split, 3 seeds; CV 5 folds), keep the selected weights, and re-score HN1 with:
  intact            unchanged input
  no_nodes          nodal voxels set to background in the CT channel and nodal mask zeroed
  no_primary        primary voxels set to background and primary mask zeroed
  masks_only        CT channel zeroed (only the two masks remain)
  ct_only           both mask channels zeroed (CT with context only)
  python occlusion3d.py -> ../work/occlusion3d.csv
"""
import numpy as np, pandas as pd, torch, json
import train as TR
from evaluate import fauc, bauc

W = TR.W; DEV = TR.DEV
rng = np.random.default_rng(4)
T = pd.read_csv(W / 'table.csv', index_col=0)
ids = json.load(open(W / 'inputs' / 'ids.json')); pos = {p: i for i, p in enumerate(ids)}
T = T.loc[[p for p in T.index if p in pos]]
A = np.load(W / 'inputs' / 'm6_whole_ctx.npy', mmap_mode='r')
X = torch.tensor(np.asarray(A[[pos[p] for p in T.index]], dtype=np.float16)).to(DEV)
idx = {p: i for i, p in enumerate(T.index)}
te = list(T.index[T.dataset == 'MAASTRO'])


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


def fit(task, design, fold, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    tr, va = TR.split(T, task, design, fold, 'bce')
    y = {p: float(T.at[p, f'{task}_label']) for p in T.index}
    model = TR.CNN3D(3).to(DEV); opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler()
    ytr = np.array([y[p] for p in tr]); pw = torch.tensor((ytr == 0).sum() / max(ytr.sum(), 1), device=DEV)
    def pred(pp, kind='intact'):
        model.eval(); out = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for i in range(0, len(pp), 16):
                out.append(model(occl(X[[idx[p] for p in pp[i:i + 16]]].float(), kind)).float().cpu())
        return torch.cat(out).numpy()
    best, state = -1, None
    for ep in range(80):
        model.train(); perm = np.random.permutation(len(tr))
        for i in range(0, len(perm), 16):
            ch = [tr[j] for j in perm[i:i + 16]]
            xb = TR.augment(X[[idx[p] for p in ch]].float(), True)
            with torch.autocast('cuda', dtype=torch.float16):
                o = model(xb).float()
            l = torch.nn.functional.binary_cross_entropy_with_logits(o, torch.tensor([y[p] for p in ch], device=DEV), pos_weight=pw)
            opt.zero_grad(); scaler.scale(l).backward(); scaler.step(opt); scaler.update()
        yv = [y[p] for p in va]; sv = fauc(np.array(yv), pred(va))
        if ep >= 5 and sv > best:
            best, state = sv, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return {k: pred(te, k) for k in ['intact', 'no_nodes', 'no_primary', 'masks_only', 'ct_only']}


rows = []
for task in ['DM', 'OS', 'LR']:
    runs = [fit(task, 'cohort', 0, s) for s in (1, 2, 3)] + [fit(task, 'cv', f, 1) for f in range(1, 6)]
    inc = [i for i, p in enumerate(te) if T.at[p, f'{task}_incl']]; y = T.loc[[te[i] for i in inc], f'{task}_label'].values
    bi = rng.integers(0, len(y), (2000, len(y)))
    for k in runs[0]:
        e = np.mean([(r[k] - r['intact'].mean()) / (r['intact'].std() + 1e-9) for r in runs], 0)[inc]
        b, ok = bauc(y, e, bi)
        rows.append(dict(task=task, input=k, auc_ens=fauc(y, e), lo=np.percentile(b[ok], 2.5), hi=np.percentile(b[ok], 97.5),
                         auc_mean_runs=np.mean([fauc(y, r[k][inc]) for r in runs])))
    print(pd.DataFrame(rows).round(3).tail(5).to_string(index=False), flush=True)
pd.DataFrame(rows).to_csv(W / 'occlusion3d.csv', index=False)
