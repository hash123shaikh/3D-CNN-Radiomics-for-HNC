"""
Step 3. Model inputs, all derived from the same 1 mm volumes (work/vol/<pid>.npz: ct HU, lab 1=primary 2=nodal).

2D (1 mm, slice z* = largest primary-GTV area, as Mateus et al.; centred on the primary centroid in z*):
  m2_masked     CT window [-50,300] -> [0,1], zero outside the primary GTV, 180x180, Gaussian s=1 px (Mateus)
  m3_context    same slice, NOT masked (tumour + surroundings)
  c_sil2d       binary primary silhouette only (no HU)              -> size + shape
  c_shuf2d      masked slice with HU randomly permuted inside the mask -> size + shape + histogram, no texture
  c_norm2d      masked slice, tumour bounding box rescaled to 64x64 -> texture + shape, absolute size removed
3D (2 mm):
  m5_prim_ctx   [CT, primary] 64^3 around the primary centroid (128 mm)
  m5_prim_mask  [CT x primary] 64^3
  m6_whole_ctx  [CT, primary, nodal] 96^3 around the primary+nodal centroid (192 mm)
  m6_whole_mask [CT x (primary|nodal), primary, nodal] 96^3
  c_mask3d      [primary, nodal] 96^3                               -> size + shape + spread, no HU
  c_shuf3d      [CT x mask with HU permuted inside, primary, nodal] -> no texture
  c_norm3d      [CT x (primary|nodal)] tumour bounding box rescaled to 48^3 -> absolute size removed
Bag (multiple-instance): every primary slice, masked, 96x96 at 1 mm (max 64 slices, evenly sampled).

  python inputs.py --n_jobs 12   -> ../work/inputs/<variant>.npy (+ ids.json)
Also writes ../work/geometry.csv (volumes, areas, slice counts, nodal counts, spread).
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage
from joblib import Parallel, delayed

W = Path(__file__).resolve().parents[1] / 'work'
LO, HI = -50.0, 300.0


def win(a):
    return np.clip((a.astype(np.float32) - LO) / (HI - LO), 0, 1)


def crop_c(a, centre, size, fill):
    """Crop array a (any ndim) of `size` around integer centre, padding with fill."""
    out = np.full(size, fill, dtype=a.dtype)
    src, dst = [], []
    for c, s, n in zip(centre, size, a.shape):
        lo = int(c) - s // 2
        a0, a1 = max(lo, 0), min(lo + s, n)
        src.append(slice(a0, a1)); dst.append(slice(a0 - lo, a1 - lo))
    out[tuple(dst)] = a[tuple(src)]
    return out


def fit_box(a, size, order):
    """Rescale a to exactly `size` (zoom with given spline order)."""
    z = [s / n for s, n in zip(size, a.shape)]
    r = ndimage.zoom(a.astype(np.float32), z, order=order)
    return crop_c(r, [n // 2 for n in r.shape], size, 0.0)


def down2(a, how):
    """2x downsample (pad to even)."""
    pad = [(0, s % 2) for s in a.shape]
    a = np.pad(a, pad, mode='edge')
    v = a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2, a.shape[2] // 2, 2)
    return v.max(axis=(1, 3, 5)) if how == 'max' else v.mean(axis=(1, 3, 5))


def one(pid, seed):
    d = np.load(W / 'vol' / f'{pid}.npz')
    ct, lab = d['ct'], d['lab']
    P, N = lab == 1, lab == 2
    U = P | N
    rng = np.random.default_rng(seed)
    areas = P.reshape(P.shape[0], -1).sum(1)
    z = int(areas.argmax())
    cy, cx = [int(round(v)) for v in ndimage.center_of_mass(P[z])]
    g = {'patient_id': pid, 'vol_primary': P.sum() / 1000, 'vol_nodal': N.sum() / 1000, 'vol_whole': U.sum() / 1000,
         'area_max': areas.max() / 100, 'n_slices': int((areas > 0).sum()),
         'frac_in_slice': areas.max() / max(P.sum(), 1),
         'n_nodal_cc': int(ndimage.label(N)[1]),
         'spread_mm': float(np.ptp(np.argwhere(U), axis=0).max()) if U.any() else 0.0}
    w = win(ct)
    sl_w, sl_p = w[z], P[z]
    o = {}
    # 2D
    m = ndimage.gaussian_filter(sl_w, 1.0) * sl_p
    o['m2_masked'] = crop_c(m, (cy, cx), (180, 180), 0.0)
    o['m3_context'] = crop_c(ndimage.gaussian_filter(sl_w, 1.0), (cy, cx), (180, 180), 0.0)
    o['c_sil2d'] = crop_c(sl_p.astype(np.float32), (cy, cx), (180, 180), 0.0)
    sh = m.copy(); idx = np.flatnonzero(sl_p); sh.flat[idx] = rng.permutation(sh.flat[idx])
    o['c_shuf2d'] = crop_c(sh, (cy, cx), (180, 180), 0.0)
    yy, xx = np.where(sl_p)
    o['c_norm2d'] = fit_box(m[yy.min():yy.max() + 1, xx.min():xx.max() + 1], (64, 64), 1)
    # bag of primary slices (masked, 96x96, 1 mm)
    zs = np.flatnonzero(areas > 0)
    if len(zs) > 64:
        zs = zs[np.linspace(0, len(zs) - 1, 64).round().astype(int)]
    cyx = [ndimage.center_of_mass(P[k]) for k in zs]
    bag = np.stack([crop_c(ndimage.gaussian_filter(w[k], 1.0) * P[k], (int(round(a)), int(round(b))), (96, 96), 0.0)
                    for k, (a, b) in zip(zs, cyx)]).astype(np.float16)
    # 3D at 2 mm
    w2, P2, N2 = down2(w, 'mean'), down2(P, 'max').astype(np.float32), down2(N, 'max').astype(np.float32)
    U2 = np.maximum(P2, N2)
    cp = [int(round(v)) for v in ndimage.center_of_mass(P2)]
    cu = [int(round(v)) for v in ndimage.center_of_mass(U2)]
    o['m5_prim_ctx'] = np.stack([crop_c(w2, cp, (64,) * 3, 0.0), crop_c(P2, cp, (64,) * 3, 0.0)])
    o['m5_prim_mask'] = crop_c(w2 * P2, cp, (64,) * 3, 0.0)[None]
    cw, cP, cN = (crop_c(a, cu, (96,) * 3, 0.0) for a in (w2, P2, N2))
    cU = np.maximum(cP, cN)
    o['m6_whole_ctx'] = np.stack([cw, cP, cN])
    o['m6_whole_mask'] = np.stack([cw * cU, cP, cN])
    o['c_mask3d'] = np.stack([cP, cN])
    s3 = (cw * cU).copy(); idx = np.flatnonzero(cU > 0); s3.flat[idx] = rng.permutation(s3.flat[idx])
    o['c_shuf3d'] = np.stack([s3, cP, cN])
    zz, yy, xx = np.where(U2 > 0)
    o['c_norm3d'] = fit_box((w2 * U2)[zz.min():zz.max() + 1, yy.min():yy.max() + 1, xx.min():xx.max() + 1],
                            (48,) * 3, 1)[None]
    o = {k: v.astype(np.float16) for k, v in o.items()}
    return pid, g, o, bag


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n_jobs', type=int, default=12)
    a = ap.parse_args()
    ids = sorted(p.stem for p in (W / 'vol').glob('*.npz'))
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(one)(p, i) for i, p in enumerate(ids))
    (W / 'inputs').mkdir(exist_ok=True)
    ids = [r[0] for r in res]
    json.dump(ids, open(W / 'inputs' / 'ids.json', 'w'))
    pd.DataFrame([r[1] for r in res]).to_csv(W / 'geometry.csv', index=False)
    for k in res[0][2]:
        np.save(W / 'inputs' / f'{k}.npy', np.stack([r[2][k] for r in res]))
        print(k, np.stack([r[2][k] for r in res[:2]]).shape)
    np.savez(W / 'inputs' / 'bags.npz', **{p: r[3] for p, r in zip(ids, res)})
    print('done', len(ids))


if __name__ == '__main__':
    main()
