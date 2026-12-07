"""
Step 9b. Area-based audit of the released preprocessed data of Mateus et al.
 png_audit.csv          per patient: tumour pixel count and number of regions of the released image, largest
                        axial area (1 mm pixels) of the primary GTV and of all GTVs, the all-GTV area on the
                        primary's largest slice, and the relative error of the released area against each.
 mateus_mask_audit.csv  our volumes/areas joined with the tumour volume ('vol', mm^3) and area released in the
                        Mateus tables (pre-processed/canada.csv, maastro.csv), to test which tumour definition
                        the released volumes correspond to.
  python audit_released.py -> ../work/png_audit.csv, ../work/mateus_mask_audit.csv  (+ summary printed)
"""
import numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage
from train import W
import published_cnn as PC

T = pd.read_csv(W / 'table.csv', index_col=0); G = pd.read_csv(W / 'geometry.csv', index_col=0)
rows = []
for p in G.index:
    f = PC.R / 'pre-processed' / ('maastro_c' if p.startswith('HN1') else 'canada_c') / (p + '.png' if p.startswith('HN1') else f'HN-{p}.png')
    if not f.exists(): continue
    a = np.array(Image.open(f)) > 0
    lab = np.load(W / 'vol' / f'{p}.npz')['lab']
    prim = (lab == 1).reshape(lab.shape[0], -1).sum(1); uni = (lab > 0).reshape(lab.shape[0], -1).sum(1)
    z = int(prim.argmax())
    rows.append(dict(patient_id=p, centre=T.at[p, 'centre'], png_area=int(a.sum()), png_blobs=ndimage.label(a)[1],
                     prim_max=int(prim.max()), union_max=int(uni.max()), union_at_primslice=int(uni[z]),
                     nodes=bool(G.at[p, 'vol_nodal'] > 0),
                     err_prim=abs(a.sum() - prim.max()) / prim.max(), err_union=abs(a.sum() - uni.max()) / uni.max()))
A = pd.DataFrame(rows).set_index('patient_id'); A.to_csv(W / 'png_audit.csv')

# released volumes (mm^3) versus our primary and whole-disease volumes
ca = pd.read_csv(PC.R / 'pre-processed' / 'canada.csv', sep=';'); ca['pid'] = ca['id'].str.replace('HN-', '', regex=False)
ma = pd.read_csv(PC.R / 'pre-processed' / 'maastro.csv', sep=';'); ma['pid'] = ma['id']
rel = pd.concat([ca[['pid', 'vol', 'area', 'pixel']], ma[['pid', 'vol', 'area', 'pixel']]]).set_index('pid')
M = G.join(rel, how='inner'); M['centre'] = T.loc[M.index, 'centre']; M['their_cm3'] = M.vol / 1000
M.to_csv(W / 'mateus_mask_audit.csv')
npos = M[(M.vol_nodal > 0)]
for c, g in npos.groupby(M.centre):
    d_w = abs(g.their_cm3 - g.vol_whole) / g.vol_whole; d_p = abs(g.their_cm3 - g.vol_primary) / g.vol_primary
    print(f'{c}: patients with separate nodal GTVs {len(g)}; released volume within 5% of whole-disease volume '
          f'{(d_w < .05).mean():.2f}, within 5% of primary volume {(d_p < .05).mean():.2f}')
