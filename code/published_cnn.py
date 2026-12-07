"""
Step 10. Probe the PUBLISHED Mateus et al. CNNs (their released weights, their released PNGs) on HN1.

The architecture is re-implemented from hn_cnn/cnn.py (HNCNN, base 8 filters, imaging only); weights are read
with torch.load(weights_only=True). Each released PNG is modified in controlled ways and the published model is
re-run, unchanged:
  original   the released PNG
  silhouette every tumour pixel set to the image's mean tumour intensity  (HU pattern removed; size+shape kept)
  binary     every tumour pixel set to one constant (128)                (pure silhouette)
  shuffled   tumour pixel values randomly permuted                        (texture removed; histogram kept)
  disc       a centred disc with the same pixel count and mean intensity (size kept; shape+texture removed)
  sizenorm   tumour bounding box rescaled to the cohort-median area       (size removed; shape+texture kept)
Also: area (pixel count) as a score on its own.
  python published_cnn.py   -> ../work/published_cnn.csv
"""
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from scipy import ndimage
from evaluate import fauc, bauc
from train import W

R = Path(__file__).resolve().parents[1] / 'external' / 'hn_cnn' / 'data'
rng = np.random.default_rng(0)


class HNCNN(nn.Module):
    def __init__(self, b=8, s=0.01):
        super().__init__()
        self.lr = nn.LeakyReLU(s)
        self.cv1, self.mxp1 = nn.Conv2d(1, b, 3, 1), nn.MaxPool2d(3, 1)
        self.cv2, self.mxp2 = nn.Conv2d(b, 2 * b, 3, 2), nn.MaxPool2d(3, 2)
        self.cv3, self.mxp3 = nn.Conv2d(2 * b, 4 * b, 4, 3), nn.MaxPool2d(4, 3)
        self.ln1, self.ln2, self.ln3 = nn.Linear(64 * b, 16 * b), nn.Linear(16 * b, 8 * b), nn.Linear(8 * b, 4 * b)
        self.dp1, self.dp2, self.dp3 = nn.Dropout(.3), nn.Dropout(.2), nn.Dropout(.1)
        self.ln4, self.act = nn.Linear(4 * b, 1), nn.Sigmoid()

    def forward(self, x):
        o = self.lr(self.mxp1(self.cv1(x))); o = self.lr(self.mxp2(self.cv2(o))); o = self.lr(self.mxp3(self.cv3(o)))
        o = torch.flatten(o, 1)
        o = self.dp1(self.lr(self.ln1(o))); o = self.dp2(self.lr(self.ln2(o))); o = self.dp3(self.lr(self.ln3(o)))
        return self.act(self.ln4(o))[:, 0]


def load(name):
    m = HNCNN()
    sd = torch.load(R / 'models' / name, map_location='cpu', weights_only=True)['model_state_dict']
    m.load_state_dict(sd); return m.eval()


def variants(a, med_area):
    m = a > 0; n = m.sum(); v = {'original': a}
    s = a.copy(); s[m] = int(round(a[m].mean())); v['silhouette'] = s
    b = a.copy(); b[m] = 128; v['binary'] = b
    sh = a.copy(); sh[m] = rng.permutation(a[m]); v['shuffled'] = sh
    yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]; cy, cx = (np.array(a.shape) - 1) / 2
    d2 = (yy - cy) ** 2 + (xx - cx) ** 2; disc = np.zeros_like(a)
    disc.flat[np.argsort(d2, axis=None)[:n]] = int(round(a[m].mean())); v['disc'] = disc
    ys, xs = np.where(m); crop = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(float)
    f = np.sqrt(med_area / n); z = ndimage.zoom(crop, f, order=1); z[ndimage.zoom((crop > 0).astype(float), f, order=0) == 0] = 0
    out = np.zeros_like(a, dtype=float); h, w = min(z.shape[0], a.shape[0]), min(z.shape[1], a.shape[1])
    oy, ox = (a.shape[0] - h) // 2, (a.shape[1] - w) // 2
    out[oy:oy + h, ox:ox + w] = z[:h, :w]; v['sizenorm'] = np.clip(np.round(out), 0, 255).astype(a.dtype)
    return v


def main():
    T = pd.read_csv(W / 'table.csv', index_col=0)
    ids = [p for p in T.index[T.dataset == 'MAASTRO'] if (R / 'pre-processed' / 'maastro_c' / f'{p}.png').exists()]
    imgs = {p: np.array(Image.open(R / 'pre-processed' / 'maastro_c' / f'{p}.png')) for p in ids}
    print('HN1 PNGs', len(imgs), 'shape', next(iter(imgs.values())).shape, next(iter(imgs.values())).dtype)
    med = np.median([(a > 0).sum() for a in imgs.values()])
    V = {p: variants(a, med) for p, a in imgs.items()}
    area = pd.Series({p: (a > 0).sum() for p, a in imgs.items()})
    rows = []
    for task, ck in [('DM', 'model_dm_689.pth.tar'), ('OS', 'model_os_1341.pth.tar'), ('LR', 'model_lrf_2340.pth.tar')]:
        m = load(ck)
        inc = [p for p in ids if T.at[p, f'{task}_incl']]; y = T.loc[inc, f'{task}_label'].values
        bi = rng.integers(0, len(y), (2000, len(y)))
        preds = {}
        for k in ['original', 'silhouette', 'binary', 'shuffled', 'disc', 'sizenorm']:
            x = torch.tensor(np.stack([V[p][k] for p in inc]).astype(np.float32) / 255.0)[:, None]
            with torch.no_grad():
                preds[k] = m(x).numpy()
        preds['area only'] = area[inc].values.astype(float)
        for k, s in preds.items():
            b, ok = bauc(y, s, bi)
            rows.append(dict(task=task, input=k, auc=fauc(y, s), lo=np.percentile(b[ok], 2.5), hi=np.percentile(b[ok], 97.5),
                             r_with_original=np.corrcoef(s, preds['original'])[0, 1],
                             spearman_area=pd.Series(s).corr(pd.Series(preds['area only']), method='spearman'),
                             n=len(y), events=int(y.sum())))
    D = pd.DataFrame(rows); D.to_csv(W / 'published_cnn.csv', index=False)
    print(D.round(3).to_string(index=False))
    # save example panel
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    ex = sorted(ids, key=lambda p: area[p])[len(ids) // 2]
    fig, ax = plt.subplots(1, 6, figsize=(15, 2.8))
    for a_, k in zip(ax, ['original', 'silhouette', 'binary', 'shuffled', 'disc', 'sizenorm']):
        a_.imshow(V[ex][k][45:135, 45:135], cmap='gray', vmin=0, vmax=255); a_.set_title(k); a_.axis('off')
    plt.tight_layout(); plt.savefig(W / 'fig_published_variants.png', dpi=120)


if __name__ == '__main__':
    main()
