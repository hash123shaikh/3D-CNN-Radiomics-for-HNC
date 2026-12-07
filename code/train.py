"""
Step 4. Train one image model (variant x task x design x fold x seed x loss) and save predictions for every
patient (development + external HN1), so all evaluation is done afterwards from the prediction files.

Designs
  cohort : train HGJ+CHUS, validate HMR+CHUM (Mateus cohort split)       folds: 0
  cv     : 5-fold CV over the Canadian cohort (Mateus folds)             folds: 1..5
  loco   : leave one Canadian centre out as validation (HGJ, CHUS, HMR, CHUM)   folds: 1..4
External test: HN1 (never used for training or selection).
Loss
  bce : weighted BCE on Mateus binary labels (only patients included at the horizon)
  cox : Cox partial likelihood on (time, event); ALL patients with follow-up, censored kept
Selection: epoch with the best validation AUC (bce) or C-index (cox); predictions of that epoch are saved.
           With --select last the final epoch is kept, so the validation fold is never used for model selection
           (used for the revised proposed model; out-of-fold scores are then unbiased).

  python train.py --variant m2_masked --task DM --design cohort --fold 0 --seed 1 --loss bce
"""
import argparse, json, time, zlib
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score

W = Path(__file__).resolve().parents[1] / 'work'
DEV = 'cuda'
torch.backends.cudnn.benchmark = True
CENTRES = ['HGJ', 'CHUS', 'HMR', 'CHUM']


# ── models ───────────────────────────────────────────────────────────────────
class CNN2D(nn.Module):
    """Mateus-style: 3 conv blocks (conv, maxpool, leaky ReLU) -> 4x4x32 -> 4 FC layers with dropout."""
    def __init__(self, cin=1, p=0.3):
        super().__init__()
        c = [cin, 16, 32, 32]
        self.f = nn.Sequential(*[m for i in range(3) for m in
                                 (nn.Conv2d(c[i], c[i + 1], 5 if i == 0 else 3, padding='same'),
                                  nn.MaxPool2d(3 if i == 0 else 2), nn.LeakyReLU(0.01))])
        self.pool = nn.AdaptiveAvgPool2d(4)
        h = [512, 128, 64, 32]
        self.h = nn.Sequential(*[m for i in range(3) for m in (nn.Linear(h[i], h[i + 1]), nn.LeakyReLU(0.01), nn.Dropout(p))],
                               nn.Linear(32, 1))

    def forward(self, x):
        return self.h(self.pool(self.f(x)).flatten(1)).squeeze(1)


class CNN3D(nn.Module):
    def __init__(self, cin=1, p=0.3):
        super().__init__()
        c = [cin, 16, 32, 32, 64]
        self.f = nn.Sequential(*[m for i in range(4) for m in
                                 (nn.Conv3d(c[i], c[i + 1], 3, padding=1), nn.BatchNorm3d(c[i + 1]),
                                  nn.LeakyReLU(0.01), nn.MaxPool3d(2))])
        self.h = nn.Sequential(nn.Linear(64, 32), nn.LeakyReLU(0.01), nn.Dropout(p), nn.Linear(32, 1))

    def forward(self, x):
        return self.h(F.adaptive_avg_pool3d(self.f(x), 1).flatten(1)).squeeze(1)


class MIL(nn.Module):
    """Slice encoder + gated attention pooling over the bag of primary slices."""
    def __init__(self, p=0.3):
        super().__init__()
        c = [1, 16, 32, 64]
        self.f = nn.Sequential(*[m for i in range(3) for m in
                                 (nn.Conv2d(c[i], c[i + 1], 3, padding=1), nn.BatchNorm2d(c[i + 1]),
                                  nn.LeakyReLU(0.01), nn.MaxPool2d(2))])
        self.a, self.b, self.w = nn.Linear(64, 32), nn.Linear(64, 32), nn.Linear(32, 1)
        self.h = nn.Sequential(nn.Dropout(p), nn.Linear(64, 1))

    def forward(self, bags):
        out = []
        for x in bags:                                  # x: (n_slices, 1, 96, 96)
            e = F.adaptive_avg_pool2d(self.f(x), 1).flatten(1)
            att = torch.softmax(self.w(torch.tanh(self.a(e)) * torch.sigmoid(self.b(e))), 0)
            out.append(self.h((att * e).sum(0, keepdim=True)))
        return torch.cat(out).squeeze(1)


# ── augmentation ─────────────────────────────────────────────────────────────
def augment(x, three_d):
    """Random flips + right-angle rotation in the axial plane + small shift (Mateus-like)."""
    if three_d:                                          # x: (B,C,D,H,W)
        if np.random.rand() < .5: x = x.flip(-1)
        if np.random.rand() < .5: x = x.flip(-2)
        x = torch.roll(x, shifts=tuple(np.random.randint(-3, 4, 3)), dims=(-3, -2, -1))
    else:                                                # x: (B,C,H,W)
        if np.random.rand() < .5: x = x.flip(-1)
        if np.random.rand() < .5: x = x.flip(-2)
        x = torch.rot90(x, np.random.randint(4), (-2, -1))
        s = max(1, int(0.03 * x.shape[-1]))
        x = torch.roll(x, shifts=tuple(np.random.randint(-s, s + 1, 2)), dims=(-2, -1))
    return x


def cox_loss(risk, time, event):
    o = torch.argsort(time, descending=True)
    r, e = risk[o], event[o]
    lse = torch.logcumsumexp(r, 0)
    return -((r - lse) * e).sum() / e.sum().clamp(min=1)


def cindex(time, event, risk):
    t, e, r = map(np.asarray, (time, event, risk))
    num = den = 0.0
    for i in np.flatnonzero(e == 1):
        m = t > t[i]
        den += m.sum(); num += (r[i] > r[m]).sum() + 0.5 * (r[i] == r[m]).sum()
    return num / den if den else np.nan


# ── data split ───────────────────────────────────────────────────────────────
def split(T, task, design, fold, loss):
    dev = T[T.dataset == 'HNPET']
    if loss == 'bce':
        dev = dev[dev[f'{task}_incl']]
    else:
        dev = dev[dev[f'{task}_time'].notna() & dev[f'{task}_event'].notna()]
    if design == 'cohort':
        va = dev.index[dev.centre.isin(['HMR', 'CHUM'])]
    elif design == 'cv':
        f = dev[f'{task}_cvfold'].copy()
        miss = f == 0                                    # patients outside Mateus folds (censored before horizon)
        f[miss] = [1 + (zlib.crc32(p.encode()) % 5) for p in f.index[miss]]
        va = dev.index[f == fold]
    elif design == 'loco':
        va = dev.index[dev.centre == CENTRES[fold - 1]]
    tr = dev.index.difference(va)
    return list(tr), list(va)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant'); ap.add_argument('--task'); ap.add_argument('--design', default='cohort')
    ap.add_argument('--fold', type=int, default=0); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--loss', default='bce'); ap.add_argument('--epochs', type=int, default=0)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--select', default='val', choices=['val', 'last'],
                    help='val: keep the epoch with the best validation score; last: keep the final epoch (no validation-based selection)')
    a = ap.parse_args()
    tag = f'{a.variant}__{a.task}__{a.design}{a.fold}__s{a.seed}__{a.loss}' + ('__last' if a.select == 'last' else '')
    out = W / 'preds' / f'{tag}.csv'
    if out.exists():
        return
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    T = pd.read_csv(W / 'table.csv', index_col=0)
    ids = json.load(open(W / 'inputs' / 'ids.json'))
    pos = {p: i for i, p in enumerate(ids)}
    T = T.loc[[p for p in T.index if p in pos]]
    mil = a.variant == 'mil'
    if mil:
        B = np.load(W / 'inputs' / 'bags.npz')
        X = {p: torch.tensor(B[p].astype(np.float16))[:, None].to(DEV) for p in T.index}
        three_d, model = False, MIL()
    else:
        A = np.load(W / 'inputs' / f'{a.variant}.npy', mmap_mode='r')
        three_d = A.ndim == 5
        X = torch.tensor(np.asarray(A[[pos[p] for p in T.index]], dtype=np.float16)).to(DEV)
        if X.ndim == 3 + three_d:
            X = X[:, None]
        X = {p: X[i] for i, p in enumerate(T.index)}
        cin = next(iter(X.values())).shape[0]
        model = (CNN3D if three_d else CNN2D)(cin)
    model = model.to(DEV)
    tr, va = split(T, a.task, a.design, a.fold, a.loss)
    te = list(T.index[T.dataset == 'MAASTRO'])
    ylab = {p: float(T.at[p, f'{a.task}_label']) for p in T.index}
    tim = {p: float(T.at[p, f'{a.task}_time']) for p in T.index}
    evt = {p: float(T.at[p, f'{a.task}_event']) for p in T.index}
    epochs = a.epochs or (80 if (three_d or mil) else 150)
    bs = 8 if mil else (16 if three_d else 32)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=three_d)
    ytr = np.array([ylab[p] for p in tr])
    pw = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), device=DEV)

    def predict(pp):
        model.eval(); outs = []
        with torch.no_grad():
            for i in range(0, len(pp), 32):
                ch = pp[i:i + 32]
                if mil:
                    outs.append(model([X[p].float() for p in ch]).cpu())
                else:
                    with torch.autocast('cuda', dtype=torch.float16, enabled=three_d):
                        outs.append(model(torch.stack([X[p] for p in ch]).float()).float().cpu())
        return torch.cat(outs).numpy()

    def score(pp, s):
        if a.loss == 'bce':
            y = [ylab[p] for p in pp]
            return roc_auc_score(y, s) if 0 < sum(y) < len(y) else np.nan
        return cindex([tim[p] for p in pp], [evt[p] for p in pp], s)

    best, best_ep, t0 = -1, -1, time.time()
    allp = list(T.index)
    keep = None
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(len(tr)) if a.loss == 'bce' else np.random.permutation(len(tr))
        bsz = bs if a.loss == 'bce' else max(bs, 32)
        for i in range(0, len(perm), bsz):
            ch = [tr[j] for j in perm[i:i + bsz]]
            if mil:
                xb = [augment(X[p].float(), False) for p in ch]
            else:
                xb = augment(torch.stack([X[p] for p in ch]).float(), three_d)
            with torch.autocast('cuda', dtype=torch.float16, enabled=three_d):
                o = model(xb).float()
            if a.loss == 'bce':
                y = torch.tensor([ylab[p] for p in ch], device=DEV)
                l = F.binary_cross_entropy_with_logits(o, y, pos_weight=pw)
            else:
                if sum(evt[p] for p in ch) == 0: continue
                l = cox_loss(o, torch.tensor([tim[p] for p in ch], device=DEV), torch.tensor([evt[p] for p in ch], device=DEV))
            opt.zero_grad(); scaler.scale(l).backward(); scaler.step(opt); scaler.update()
        if a.select == 'last':
            continue
        sv = score(va, predict(va))
        if ep >= 5 and sv > best:
            best, best_ep = sv, ep
            keep = predict(allp)
    if keep is None:
        keep = predict(allp)
        if a.select == 'last' and va:
            best, best_ep = score(va, keep[[allp.index(p) for p in va]]), epochs - 1
    part = {p: 'train' for p in tr}; part.update({p: 'val' for p in va}); part.update({p: 'test' for p in te})
    df = pd.DataFrame({'patient_id': allp, 'score': keep, 'part': [part.get(p, 'none') for p in allp]})
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    if a.select == 'last':                               # keep weights for the occlusion analysis
        (W / 'weights').mkdir(exist_ok=True); torch.save(model.state_dict(), W / 'weights' / f'{tag}.pt')
    s_te = score(te if a.loss == 'cox' else [p for p in te if T.at[p, f'{a.task}_incl']],
                 df.set_index('patient_id').loc[te if a.loss == 'cox' else [p for p in te if T.at[p, f'{a.task}_incl']], 'score'].values)
    print(f'{tag}: val {best:.3f} @ep{best_ep}  test {s_te:.3f}  ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
