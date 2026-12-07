"""
Step 14. Shape-based audit of the released images (scale-robust): for every patient, Dice of the released tumour mask
with the rebuilt primary-only and all-GTV slices (centroid-aligned, best of 8 orientations); the released image is
classified by the higher Dice. Also: number of separate regions in released images by centre; area ratio
released/rebuilt; VIFs of the published-model regression; check of Table 1 N vs T+N AUCs.
  python revision_checks2.py -> ../work/rev_audit_shape.csv
"""
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import ndimage
from statsmodels.stats.outliers_influence import variance_inflation_factor
from train import W
from published_nodes_lib import build
from revision_checks_lib import released, best_dice
T = pd.read_csv(W / 'table.csv', index_col=0); A = pd.read_csv(W / 'png_audit.csv', index_col=0)
rows = []
for p in A.index:
    r = released(p)
    if r is None: continue
    bp, bu = build(p, 'primary'), build(p, 'primary+nodal')
    rows.append(dict(patient_id=p, centre=A.at[p, 'centre'], differs=A.at[p, 'union_max'] > 1.1 * A.at[p, 'prim_max'],
                     dice_primary=best_dice(r > 0, bp > 0), dice_all=best_dice(r > 0, bu > 0),
                     regions_released=ndimage.label(r > 0)[1], regions_primary=ndimage.label(bp > 0)[1],
                     area_ratio=(r > 0).sum() / max((bp > 0).sum(), 1)))
S = pd.DataFrame(rows).set_index('patient_id'); S.to_csv(W / 'rev_audit_shape.csv')
D = S[S.differs]
print(D.groupby('centre').apply(lambda g: pd.Series({'n': len(g), 'all_GTV_closer_by_dice': (g.dice_all > g.dice_primary).mean(),
                                                    'med_dice_primary': g.dice_primary.median(), 'med_dice_all': g.dice_all.median()}), include_groups=False).round(3))
print('Canada vs HN1 overall:', D.assign(h=D.centre == 'HN1').groupby('h').apply(lambda g: f"{(g.dice_all > g.dice_primary).sum()}/{len(g)}", include_groups=False).to_dict())
print(S.groupby('centre').apply(lambda g: pd.Series({'released_multi_region': (g.regions_released > 1).mean(), 'primary_multi_region': (g.regions_primary > 1).mean(),
                                                    'median_area_ratio': g.area_ratio.median()}), include_groups=False).round(3))
# VIF of the published-model regression
import published_cnn as PC
from PIL import Image
from scipy.spatial.distance import pdist
ids = [p for p in T.index[T.dataset == 'MAASTRO'] if (PC.R / 'pre-processed' / 'maastro_c' / f'{p}.png').exists()]
def st(a):
    m = a > 0; pts = np.argwhere(m)
    return [np.log(m.sum()), ndimage.label(m)[1], a[m].mean(), pdist(pts[::max(1, len(pts) // 1500)]).max()]
Z = pd.DataFrame([st(np.array(Image.open(PC.R / 'pre-processed' / 'maastro_c' / f'{p}.png'))) for p in ids], columns=['log_area', 'blobs', 'mean_int', 'diameter'])
Z = (Z - Z.mean()) / Z.std(); X = sm.add_constant(Z)
print('VIF', {c: round(variance_inflation_factor(X.values, i), 2) for i, c in enumerate(X.columns) if c != 'const'})
