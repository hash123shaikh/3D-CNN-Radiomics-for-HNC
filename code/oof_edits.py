"""
Step 18. Texture and size edits on HELD-OUT data (peer review, round 3).
The published architecture is retrained on primary-GTV slices in each of the five original cross-validation folds
(as in matrix2x2.py). Every network scores its own validation fold (out-of-fold, never seen in training) and HN1 under
the controlled edits, so the effect of each edit is estimated on held-out patients in both cohorts and compared
formally (difference of paired AUC differences, Canada out-of-fold minus HN1, with a bootstrap CI).
  python oof_edits.py -> ../work/oof_edits.csv
"""
import numpy as np, pandas as pd, torch
import train as TR
import published_cnn as PC
from evaluate import fauc, bauc
from matrix2x2 import run, X, T, te, idx

rng = np.random.default_rng(18)
EDITS = ['original', 'shuffled', 'silhouette', 'binary', 'disc', 'sizenorm']


def edited_tensor(pp, med):
    out = {k: [] for k in EDITS}
    for p in pp:
        a = np.rint(X['primary'][idx[p], 0].float().cpu().numpy() * 255).astype(np.uint8)
        V = PC.variants(a, med)
        for k in EDITS: out[k].append(V[k])
    return {k: torch.tensor(np.stack(v).astype(np.float32) / 255)[:, None].to(TR.DEV) for k, v in out.items()}


if __name__ == '__main__':
    rows = []
    for task in ['DM', 'OS', 'LR']:
        oof = {k: {} for k in EDITS}; hn = {k: [] for k in EDITS}
        for fold in range(1, 6):
            torch.manual_seed(1); np.random.seed(1)
            # re-train and keep the model (run() returns scores only, so the loop is repeated here with the edits)
            tr, va = TR.split(T, task, 'cv', fold, 'bce')
            from matrix2x2 import HNCNNLogit
            import torch.nn.functional as F
            y = {p: float(T.at[p, f'{task}_label']) for p in T.index}
            model = HNCNNLogit().to(TR.DEV); opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            ytr = np.array([y[p] for p in tr]); pw = torch.tensor((ytr == 0).sum() / max(ytr.sum(), 1), device=TR.DEV)
            Xt = X['primary']; yv = np.array([y[p] for p in va]); best, state = -1, None
            def pred_x(x):
                model.eval()
                with torch.no_grad(): return torch.cat([model(x[i:i + 64]).cpu() for i in range(0, len(x), 64)]).numpy()
            for ep in range(150):
                model.train(); perm = np.random.permutation(len(tr))
                for i in range(0, len(perm), 32):
                    ch = [tr[j] for j in perm[i:i + 32]]
                    o = model(TR.augment(Xt[[idx[p] for p in ch]].float(), False))
                    l = F.binary_cross_entropy_with_logits(o, torch.tensor([y[p] for p in ch], device=TR.DEV), pos_weight=pw)
                    opt.zero_grad(); l.backward(); opt.step()
                sv = fauc(yv, pred_x(Xt[[idx[p] for p in va]].float()))
                if ep >= 5 and sv > best: best, state = sv, {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(state)
            med = float(np.median([(X['primary'][idx[p], 0] > 0).sum().item() for p in tr]))
            Ev = edited_tensor(va, med); Eh = edited_tensor(te, med)
            for k in EDITS:
                s = pred_x(Ev[k]); oof[k].update(dict(zip(va, (s - s.mean()) / s.std())))
                h = pred_x(Eh[k]); hn[k].append((h - h.mean()) / h.std())
            print(task, fold, round(best, 3), flush=True)
        ci = [p for p in oof['original'] if T.at[p, f'{task}_incl']]; yc = T.loc[ci, f'{task}_label'].values
        hi = [i for i, p in enumerate(te) if T.at[p, f'{task}_incl']]; yh = T.loc[[te[i] for i in hi], f'{task}_label'].values
        H = {k: np.mean(hn[k], 0)[hi] for k in EDITS}; Cc = {k: np.array([oof[k][p] for p in ci]) for k in EDITS}
        bc = rng.integers(0, len(yc), (4000, len(yc))); bh = rng.integers(0, len(yh), (4000, len(yh)))
        a0c, okc = bauc(yc, Cc['original'], bc); a0h, okh = bauc(yh, H['original'], bh)
        for k in EDITS[1:]:
            ac, _ = bauc(yc, Cc[k], bc); ah, _ = bauc(yh, H[k], bh)
            dc = ac - a0c; dh = ah - a0h; ok = okc & okh; diff = (dc - dh)[ok]
            rows.append(dict(task=task, edit=k, canada_oof_auc=fauc(yc, Cc['original']), canada_delta=fauc(yc, Cc[k]) - fauc(yc, Cc['original']),
                             canada_lo=np.percentile(dc[okc], 2.5), canada_hi=np.percentile(dc[okc], 97.5),
                             hn1_auc=fauc(yh, H['original']), hn1_delta=fauc(yh, H[k]) - fauc(yh, H['original']),
                             hn1_lo=np.percentile(dh[okh], 2.5), hn1_hi=np.percentile(dh[okh], 97.5),
                             contrast=(fauc(yc, Cc[k]) - fauc(yc, Cc['original'])) - (fauc(yh, H[k]) - fauc(yh, H['original'])),
                             contrast_lo=np.percentile(diff, 2.5), contrast_hi=np.percentile(diff, 97.5),
                             canada_events=int(yc.sum()), hn1_events=int(yh.sum())))
        pd.DataFrame(rows).to_csv(TR.W / 'oof_edits.csv', index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False)); print('OOFDONE')
