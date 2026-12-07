"""
Step 9. Convention-invariant geometry of the gross disease (computed on the union of all GTVs, so it does not
depend on whether a centre labelled nodes as 'primary' or 'nodal').
  bbox_max      largest side of the bounding box of all GTVs (mm)            ('spread' in geometry.csv)
  feret         maximum 3D distance between any two GTV voxels (mm)
  cc_extent     cranio-caudal extent of all GTVs (mm)
  lr_extent     left-right extent (mm);  ap_extent anterior-posterior extent (mm)
  n_comp        connected components of the union (>=1)
  bilateral     1 if GTV voxels lie > 10 mm on both sides of the primary's left-right centre
  max_dist      largest distance from the primary-GTV centroid to any GTV voxel (mm)
  disp          sqrt(trace of covariance) of GTV voxel coordinates (mm): volume-weighted dispersion
  python geometry2.py -> ../work/geometry2.csv
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from joblib import Parallel, delayed

W = Path(__file__).resolve().parents[1] / 'work'


def one(p):
    d = np.load(W / 'vol' / f'{p}.npz'); lab = d['lab']
    U = lab > 0; P = lab == 1
    pts = np.argwhere(U).astype(float)                      # (z, y, x) in mm (1 mm grid)
    hull = pts[ConvexHull(pts).vertices] if len(pts) > 10 else pts
    feret = pdist(hull).max() if len(hull) > 1 else 0.0
    ext = pts.max(0) - pts.min(0) + 1
    cp = np.array(ndimage.center_of_mass(P))
    bil = int(((pts[:, 2] < cp[2] - 10).any()) and ((pts[:, 2] > cp[2] + 10).any()))
    return dict(patient_id=p, bbox_max=ext.max(), feret=feret, cc_extent=ext[0], ap_extent=ext[1], lr_extent=ext[2],
                n_comp=ndimage.label(U)[1], bilateral=bil,
                max_dist=np.sqrt(((pts - cp) ** 2).sum(1)).max(),
                disp=np.sqrt(np.trace(np.cov(pts.T))))


if __name__ == '__main__':
    ids = sorted(p.stem for p in (W / 'vol').glob('*.npz'))
    rows = Parallel(n_jobs=12)(delayed(one)(p) for p in ids)
    pd.DataFrame(rows).to_csv(W / 'geometry2.csv', index=False)
    print('done', len(rows))
