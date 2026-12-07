"""
Step 15. Train x test tumour-definition matrix with retrained models (peer review, round 2).

Two-dimensional networks are trained on the largest slice of the primary GTV ('primary') or of all GTVs ('all')
and every trained network is scored on BOTH HN1 slice definitions, so the four cells
    train primary / test primary     (matched, the intended setting of the published model)
    train primary / test all         (the mismatch condition of the released data)
    train all     / test all         (matched, whole disease)
    train all     / test primary
are estimated with the same pipeline, seeds and folds. Two architectures: our 2D network ('ours') and the published
architecture (HNCNN, 8/16/32 filters) trained from scratch ('published').
Runs per cell and endpoint: cohort split seeds 1-5 and the five Mateus CV folds (10 runs).
  python matrix2x2.py -> ../work/matrix2x2_scores.npz, ../work/matrix2x2_runs.csv
"""
import json, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
import train as TR
import published_cnn as PC
from evaluate import fauc

W, DEV = TR.W, TR.DEV
T = pd.read_csv(W / 'table.csv', index_col=0)
ids = json.load(open(W / 'inputs' / 'ids.json')); pos = {p: i for i, p in enumerate(ids)}
T = T.loc[[p for p in T.index if p in pos]]
X = {k: torch.tensor(np.asarray(np.load(W / 'inputs' / f'{f}.npy', mmap_mode='r')[[pos[p] for p in T.index]], dtype=np.float16))[:, None].to(DEV)
     for k, f in [('primary', 'm2_masked'), ('all', 'm2u_masked')]}
idx = {p: i for i, p in enumerate(T.index)}
te = list(T.index[T.dataset == 'MAASTRO'])


class HNCNNLogit(PC.HNCNN):
    def forward(self, x):
        o = self.lr(self.mxp1(self.cv1(x))); o = self.lr(self.mxp2(self.cv2(o))); o = self.lr(self.mxp3(self.cv3(o)))
        o = torch.flatten(o, 1)
        o = self.dp1(self.lr(self.ln1(o))); o = self.dp2(self.lr(self.ln2(o))); o = self.dp3(self.lr(self.ln3(o)))
        return self.ln4(o)[:, 0]


def run(arch, tdef, task, design, fold, seed, epochs=150):
    torch.manual_seed(seed); np.random.seed(seed)
    tr, va = TR.split(T, task, design, fold, 'bce')
    y = {p: float(T.at[p, f'{task}_label']) for p in T.index}
    model = (TR.CNN2D(1) if arch == 'ours' else HNCNNLogit()).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    ytr = np.array([y[p] for p in tr]); pw = torch.tensor((ytr == 0).sum() / max(ytr.sum(), 1), device=DEV)
    Xt = X[tdef]

    def pred(pp, d):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(X[d][[idx[p] for p in pp[i:i + 64]]].float()).cpu() for i in range(0, len(pp), 64)]).numpy()
    best, keep = -1, None
    yv = np.array([y[p] for p in va])
    for ep in range(epochs):
        model.train(); perm = np.random.permutation(len(tr))
        for i in range(0, len(perm), 32):
            ch = [tr[j] for j in perm[i:i + 32]]
            o = model(TR.augment(Xt[[idx[p] for p in ch]].float(), False))
            l = F.binary_cross_entropy_with_logits(o, torch.tensor([y[p] for p in ch], device=DEV), pos_weight=pw)
            opt.zero_grad(); l.backward(); opt.step()
        sv = fauc(yv, pred(va, tdef))
        if ep >= 5 and sv > best:
            best = sv; keep = {f'te_{d}': pred(te, d) for d in X} | {f'va_{d}': pred(va, d) for d in X} | {'va_ids': va, 'val_auc': sv}
    return keep


if __name__ == '__main__':
    runs = [('cohort', 0, s) for s in range(1, 6)] + [('cv', f, 1) for f in range(1, 6)]
    store, rows = {}, []
    for arch in ['ours', 'published']:
        for tdef in ['primary', 'all']:
            for task in ['DM', 'OS', 'LR']:
                for design, fold, seed in runs:
                    t0 = time.time(); k = run(arch, tdef, task, design, fold, seed)
                    key = f'{arch}|{tdef}|{task}|{design}{fold}|s{seed}'
                    for d in ['primary', 'all']:
                        store[f'{key}|te_{d}'] = k[f'te_{d}']; store[f'{key}|va_{d}'] = k[f'va_{d}']
                    store[f'{key}|va_ids'] = np.array(k['va_ids'])
                    inc = [i for i, p in enumerate(te) if T.at[p, f'{task}_incl']]; yy = T.loc[[te[i] for i in inc], f'{task}_label'].values
                    rows.append(dict(arch=arch, train=tdef, task=task, design=design, fold=fold, seed=seed, val_auc=k['val_auc'],
                                     test_primary=fauc(yy, k['te_primary'][inc]), test_all=fauc(yy, k['te_all'][inc])))
                    print(rows[-1] | {'sec': round(time.time() - t0)}, flush=True)
                    pd.DataFrame(rows).to_csv(W / 'matrix2x2_runs.csv', index=False)
    np.savez(W / 'matrix2x2_scores.npz', te_ids=np.array(te), **store)
    print('MATRIXDONE')
