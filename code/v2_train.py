"""
Protocol v2, candidates C1-C3 (settings fixed in PROTOCOL_v2.md, commit a1f0f56). One run = method x task x fold x seed.
  mt    C1  multi-task v1 3D CNN (DM, LR, OS heads) on m6_whole_ctx; held-out fold of the task excluded from all heads
  res   C2  MONAI 3D ResNet-18 on m6_whole_ctx with heavy augmentation
  ctfm  C3  CT-FM SegResEncoder fine-tuned (last stage) on a 1 mm 128^3 CT crop around the whole-disease centroid
Final epoch kept (no validation-based selection). Predictions for every patient are written in the v1 format to
work/preds/<variant>__<task>__<design><fold>__s<seed>__bce__last.csv.
HN1 is sealed: this script never computes or prints an HN1 metric; it prints only the development validation AUC.
  python v2_train.py --method mt --task DM --design cv --fold 1 --seed 1
  python v2_train.py --method ctfm --prep        # build the CT-FM crops once (images only)
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from train import W, DEV, CNN3D, augment, split

CROPS = Path('/mnt/data2/hnc_v2')            # large intermediates (root disk is nearly full)
VARIANT = {'mt': 'v2mt', 'res': 'v2res', 'ctfm': 'v2ctfm'}
TASKS = ['DM', 'LR', 'OS']
CFG = {'mt': dict(epochs=80, lr=1e-3, wd=1e-4, bs=16),
       'res': dict(epochs=80, lr=3e-4, wd=1e-2, bs=8),
       'ctfm': dict(epochs=30, lr=1e-5, lr_head=1e-3, wd=1e-2, bs=4)}


# ── models ───────────────────────────────────────────────────────────────────
class MT3D(CNN3D):
    """v1 3D CNN with three heads (DM, LR, OS) on one shared encoder."""
    def __init__(self, cin=3, p=0.3):
        super().__init__(cin, p)
        self.h = nn.Sequential(nn.Linear(64, 32), nn.LeakyReLU(0.01), nn.Dropout(p), nn.Linear(32, 3))

    def forward(self, x):
        return self.h(F.adaptive_avg_pool3d(self.f(x), 1).flatten(1))


class CTFM(nn.Module):
    """Frozen CT-FM stages 0-3, fine-tuned stage 4; head on global + whole-disease-mask average pooling."""
    def __init__(self, p=0.3):
        super().__init__()
        from lighter_zoo import SegResEncoder
        self.enc = SegResEncoder.from_pretrained('project-lighter/ct_fm_feature_extractor')
        for n, q in self.enc.named_parameters():
            q.requires_grad = n.startswith('layers.4.')
        self.h = nn.Sequential(nn.Dropout(p), nn.Linear(1024, 1))

    def forward(self, x, m):
        e = self.enc
        with torch.no_grad():
            x = e.conv_init(x)
            for lv in e.layers[:4]:
                x = lv['downsample'](lv['blocks'](x))
        f = e.layers[4]['blocks'](x)
        mm = F.interpolate(m, size=f.shape[2:], mode='trilinear')
        g = f.mean((2, 3, 4)); w = (f * mm).sum((2, 3, 4)) / mm.sum((2, 3, 4)).clamp(min=1e-3)
        return self.h(torch.cat([g, w], 1)).squeeze(1)

    def train(self, mode=True):                   # frozen stages stay in eval mode (normalisation statistics)
        super().train(mode)
        for lv in list(self.enc.layers[:4]) + [self.enc.conv_init]:
            lv.eval()
        return self


# ── heavy 3D augmentation (C2) ───────────────────────────────────────────────
def heavy_augment(x):
    """Flips, rotation +-15 deg about each axis, isotropic scale 0.85-1.15, translation +-8 voxels (of 96),
    CT intensity scale 0.9-1.1 and shift +-0.05, Gaussian noise sd 0.02. x: (B, C, D, H, W), channel 0 = CT."""
    B = x.shape[0]
    if np.random.rand() < .5: x = x.flip(-1)
    if np.random.rand() < .5: x = x.flip(-2)
    th = []
    for _ in range(B):
        a, b, c = np.deg2rad(np.random.uniform(-15, 15, 3))
        Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
        Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
        Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
        A = Rz @ Ry @ Rx / np.random.uniform(0.85, 1.15)
        t = np.random.uniform(-8, 8, 3) * 2 / x.shape[-1]
        th.append(np.c_[A, t])
    grid = F.affine_grid(torch.tensor(np.array(th), dtype=x.dtype, device=x.device), x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    s = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.9, 1.1); o = torch.empty(B, 1, 1, 1, device=x.device).uniform_(-0.05, 0.05)
    ct = x[:, 0] * s + o + 0.02 * torch.randn_like(x[:, 0])
    return torch.cat([ct[:, None], x[:, 1:]], 1)


def roll_aug(x, m):
    """C3 augmentation: flips (left-right, anterior-posterior) and translation +-8 voxels, applied to CT and mask alike."""
    if np.random.rand() < .5: x, m = x.flip(-1), m.flip(-1)
    if np.random.rand() < .5: x, m = x.flip(-2), m.flip(-2)
    sh = tuple(int(v) for v in np.random.randint(-8, 9, 3))
    return torch.roll(x, sh, (-3, -2, -1)), torch.roll(m, sh, (-3, -2, -1))


# ── CT-FM crops (images only) ────────────────────────────────────────────────
def prep_ctfm():
    from scipy import ndimage
    from fm_features import crop_c
    ids = json.load(open(W / 'inputs' / 'ids.json')); CROPS.mkdir(parents=True, exist_ok=True)
    X = np.lib.format.open_memmap(CROPS / 'ctfm_ct128.npy', 'w+', np.float16, (len(ids), 128, 128, 128))
    M = np.lib.format.open_memmap(CROPS / 'ctfm_whole128.npy', 'w+', np.uint8, (len(ids), 128, 128, 128))
    for i, p in enumerate(ids):
        d = np.load(W / 'vol' / f'{p}.npz'); U = (d['lab'] > 0).astype(np.float32)
        c = [int(round(v)) for v in ndimage.center_of_mass(U)]
        X[i] = crop_c(np.clip((d['ct'].astype(np.float32) + 1024) / 3072, 0, 1), c, (128,) * 3, 0.0)
        M[i] = crop_c(U, c, (128,) * 3, 0.0)
    X.flush(); M.flush(); print('ctfm crops written', X.shape)


# ── training ─────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', choices=list(VARIANT)); ap.add_argument('--task', choices=TASKS)
    ap.add_argument('--design', default='cv', choices=['cv', 'loco']); ap.add_argument('--fold', type=int, default=1)
    ap.add_argument('--seed', type=int, default=1); ap.add_argument('--prep', action='store_true')
    ap.add_argument('--epochs', type=int, default=0, help='only for timing tests; 0 = protocol value')
    a = ap.parse_args()
    if a.prep:
        return prep_ctfm()
    cfg = CFG[a.method]; epochs = a.epochs or cfg['epochs']
    tag = f'{VARIANT[a.method]}__{a.task}__{a.design}{a.fold}__s{a.seed}__bce__last'
    out = W / 'preds' / f'{tag}.csv'
    if out.exists() and not a.epochs:
        return
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    T = pd.read_csv(W / 'table.csv', index_col=0)
    ids = json.load(open(W / 'inputs' / 'ids.json')); pos = {p: i for i, p in enumerate(ids)}
    T = T.loc[[p for p in T.index if p in pos]]; allp = list(T.index); idx = [pos[p] for p in allp]
    if a.method == 'ctfm':
        X = torch.tensor(np.asarray(np.load(CROPS / 'ctfm_ct128.npy', mmap_mode='r')[idx])).to(DEV)
        Mk = torch.tensor(np.asarray(np.load(CROPS / 'ctfm_whole128.npy', mmap_mode='r')[idx])).to(DEV)
        model = CTFM()
    else:
        X = torch.tensor(np.asarray(np.load(W / 'inputs' / 'm6_whole_ctx.npy', mmap_mode='r')[idx])).to(DEV)
        if a.method == 'mt':
            model = MT3D(3)
        else:
            from monai.networks.nets import resnet18
            model = resnet18(spatial_dims=3, n_input_channels=3, num_classes=1)
    model = model.to(DEV); row = {p: i for i, p in enumerate(allp)}

    tr, va = split(T, a.task, a.design, a.fold, 'bce')            # held-out patients of this task and fold
    if a.method == 'mt':                                          # all other development patients train all heads
        dev = T.index[T.dataset == 'HNPET']; tr = [p for p in dev if p not in set(va)]
    te = list(T.index[T.dataset == 'MAASTRO'])
    Y = torch.tensor(T[[f'{t}_label' for t in TASKS]].fillna(0).values, dtype=torch.float32, device=DEV)
    INC = torch.tensor(T[[f'{t}_incl' for t in TASKS]].fillna(False).astype(bool).values, device=DEV)
    ti = TASKS.index(a.task); tr_i = np.array([row[p] for p in tr])
    if a.method == 'mt':
        yt, it = Y[tr_i], INC[tr_i]
        pw = ((~yt.bool() & it).sum(0) / (yt.bool() & it).sum(0).clamp(min=1)).float()
    else:
        yt = Y[tr_i, ti]; pw = ((yt == 0).sum() / (yt == 1).sum().clamp(min=1)).float()

    if a.method == 'ctfm':
        params = [{'params': [q for q in model.enc.parameters() if q.requires_grad], 'lr': cfg['lr']},
                  {'params': model.h.parameters(), 'lr': cfg['lr_head']}]
    else:
        params = [{'params': model.parameters(), 'lr': cfg['lr']}]
    opt = torch.optim.AdamW(params, weight_decay=cfg['wd'])
    steps = epochs * math.ceil(len(tr) / cfg['bs'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps) if a.method == 'res' else None
    scaler = torch.cuda.amp.GradScaler()

    def fwd(ii, train):
        x = X[ii].float()
        if a.method == 'ctfm':
            x, m = x[:, None], Mk[ii].float()[:, None]
            if train: x, m = roll_aug(x, m)
            return model(x, m)
        if train:
            x = heavy_augment(x) if a.method == 'res' else augment(x, True)
        o = model(x)
        return o if a.method == 'mt' else o.squeeze(1) if o.ndim == 2 else o

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = tr_i[np.random.permutation(len(tr_i))]
        for i in range(0, len(perm), cfg['bs']):
            ii = perm[i:i + cfg['bs']]
            if len(ii) < 2: continue
            with torch.autocast('cuda', dtype=torch.float16):
                o = fwd(ii, True).float()
            if a.method == 'mt':
                l = F.binary_cross_entropy_with_logits(o, Y[ii], pos_weight=pw, reduction='none')
                msk = INC[ii].float(); l = (l * msk).sum() / msk.sum().clamp(min=1)
            else:
                l = F.binary_cross_entropy_with_logits(o, Y[ii, ti], pos_weight=pw)
            opt.zero_grad(); scaler.scale(l).backward(); scaler.step(opt); scaler.update()
            if sched: sched.step()

    model.eval(); outs = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for i in range(0, len(allp), 8):
            o = fwd(np.arange(i, min(i + 8, len(allp))), False).float()
            outs.append((o[:, ti] if a.method == 'mt' else o).cpu())
    s = torch.cat(outs).numpy()
    part = {p: 'train' for p in tr}; part.update({p: 'val' for p in va}); part.update({p: 'test' for p in te})
    df = pd.DataFrame({'patient_id': allp, 'score': s, 'part': [part.get(p, 'none') for p in allp]})
    vy = T.loc[va, f'{a.task}_label'].values; vs = df.set_index('patient_id').loc[va, 'score'].values
    vauc = roc_auc_score(vy, vs) if 0 < vy.sum() < len(vy) else float('nan')
    if a.epochs:                                                  # timing test: do not save
        print(f'{tag} [timing test, {epochs} epochs]: val AUC {vauc:.3f} ({time.time() - t0:.0f}s)'); return
    out.parent.mkdir(parents=True, exist_ok=True); df.to_csv(out, index=False)
    print(f'{tag}: val AUC {vauc:.3f} ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
