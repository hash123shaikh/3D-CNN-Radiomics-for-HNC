"""
Step 17. Faithful rebuild of the released images, following the released preprocessing code of Mateus et al.
(hn_cnn/image_preprocessing.py: process_scan), applied to our 1 mm volumes:
  masked CT (0 outside the tumour mask) -> slice with most in-window pixels (-50 < HU <= 300)
  -> Gaussian smoothing sigma 0.5 (truncate 3) of the MASKED slice -> re-mask
  -> crop 180 x 180 around the bounding-box centre -> (HU + 50) / 350 * 255, values > 255 or <= 0 set to 0 -> uint8.
The released masks are about one pixel more generous than our rasterisation (released tumour areas ~15-20% larger),
so the mask is optionally dilated by `dil` pixels in-plane. Which tumour definition is used: 'primary' or 'all'.

Validation (Canada: primary; HN1: all GTVs): area ratio, Dice with the released images, agreement of the published
model's outputs, and its AUCs, for dil = 0 and 1. Then the HN1 primary-only versus all-GTV contrast is repeated
with the faithful rebuild.
  python rebuild_faithful.py -> ../work/rf_validation.csv, ../work/rf_contrast.csv
"""
import numpy as np, pandas as pd, torch
from scipy import ndimage
from scipy.stats import spearmanr
from evaluate import fauc, bauc
from train import W
import published_cnn as PC
from revision_checks_lib import released, best_dice

rng = np.random.default_rng(17)
T = pd.read_csv(W / 'table.csv', index_col=0); G = pd.read_csv(W / 'geometry.csv', index_col=0)
T = T.loc[T.index.intersection(G.index)]
MODELS = {t: PC.load(c) for t, c in [('DM', 'model_dm_689.pth.tar'), ('OS', 'model_os_1341.pth.tar'), ('LR', 'model_lrf_2340.pth.tar')]}


def build_faithful(p, which, dil=1):
    v = np.load(W / 'vol' / f'{p}.npz'); ct, lab = v['ct'].astype(np.float32), v['lab']
    M = (lab == 1) if which == 'primary' else (lab > 0)
    if dil:
        M = np.stack([ndimage.binary_dilation(m, iterations=dil) if m.any() else m for m in M])
    mct = np.where(M, ct, 0.0)
    inwin = ((mct > -50) & (mct <= 300) & (mct != 0)).reshape(len(M), -1).sum(1)
    z = int(inwin.argmax())
    s = ndimage.gaussian_filter(mct[z], sigma=0.5, truncate=3)
    s = np.where(M[z], s, 0)
    x, y = np.nonzero(M[z]); xm, ym = (x.min() + x.max()) // 2, (y.min() + y.max()) // 2
    out = np.zeros((180, 180), np.float32); mk = np.zeros((180, 180), bool)
    x0, y0 = xm - 90, ym - 90
    sx, sy = slice(max(x0, 0), min(x0 + 180, s.shape[0])), slice(max(y0, 0), min(y0 + 180, s.shape[1]))
    out[sx.start - x0:sx.stop - x0, sy.start - y0:sy.stop - y0] = s[sx, sy]
    mk[sx.start - x0:sx.stop - x0, sy.start - y0:sy.stop - y0] = M[z][sx, sy]
    out = (out + 50) / 350 * 255
    out = np.where((out > 255) | (out <= 0) | ~mk, 0, out)
    return np.uint8(np.rint(out))


def score(imgs, t):
    with torch.no_grad():
        return MODELS[t](torch.tensor(np.stack(imgs).astype(np.float32) / 255)[:, None]).numpy()


if __name__ == '__main__':
    rows = []
    for dil in [0, 1]:
        for coh, which in [('Canada', 'primary'), ('HN1', 'all')]:
            ids = [p for p in T.index if (p.startswith('HN1') == (coh == 'HN1')) and released(p) is not None]
            R = {p: released(p) for p in ids}; B = {p: build_faithful(p, which, dil) for p in ids}
            d = dict(dilation=dil, cohort=coh, rebuilt=which, n=len(ids),
                     area_ratio=np.median([(R[p] > 0).sum() / max((B[p] > 0).sum(), 1) for p in ids]),
                     dice=np.median([best_dice(R[p] > 0, B[p] > 0) for p in ids]))
            for t in ['DM', 'OS', 'LR']:
                inc = [p for p in ids if T.at[p, f'{t}_incl']]; y = T.loc[inc, f'{t}_label'].values
                a = score([R[p] for p in inc], t); b = score([B[p] for p in inc], t)
                d[f'{t}_rho'] = spearmanr(a, b).correlation; d[f'{t}_auc_released'] = fauc(y, a); d[f'{t}_auc_rebuilt'] = fauc(y, b)
            rows.append(d); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}, flush=True)
    V = pd.DataFrame(rows); V.to_csv(W / 'rf_validation.csv', index=False)
    # contrast with the faithful rebuild (dilation chosen by the closest area ratio to 1 in Canada)
    can = V[V.cohort == 'Canada']; dil = int(can.iloc[(can.area_ratio - 1).abs().argmin()].dilation)
    hn = [p for p in T.index[T.dataset == 'MAASTRO'] if released(p) is not None]
    out = []
    for t in ['DM', 'OS', 'LR']:
        inc = [p for p in hn if T.at[p, f'{t}_incl']]; y = T.loc[inc, f'{t}_label'].values
        a = score([build_faithful(p, 'primary', dil) for p in inc], t); b = score([build_faithful(p, 'all', dil) for p in inc], t)
        bi = rng.integers(0, len(y), (4000, len(y))); A, ok = bauc(y, a, bi); Bb, _ = bauc(y, b, bi); dd = (Bb - A)[ok]
        out.append(dict(task=t, dilation=dil, auc_primary=fauc(y, a), auc_all=fauc(y, b), delta=fauc(y, b) - fauc(y, a),
                        lo=np.percentile(dd, 2.5), hi=np.percentile(dd, 97.5), events=int(y.sum()), n=len(y)))
    C = pd.DataFrame(out); C.to_csv(W / 'rf_contrast.csv', index=False); print(C.round(3).to_string(index=False))
