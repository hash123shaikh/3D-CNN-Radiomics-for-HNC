"""What drives the published DM model's output on HN1?  OLS of the (logit) output on simple image statistics of the
released PNG: log area, number of connected blobs, mean intensity, maximum in-slice diameter.  Also AUC of each statistic.
  python published_explain.py -> ../work/published_explain.csv"""
import numpy as np, pandas as pd, torch, statsmodels.api as sm
from PIL import Image
from scipy import ndimage
from scipy.spatial.distance import pdist
import published_cnn as PC
from evaluate import fauc
from train import W
T = pd.read_csv(W / 'table.csv', index_col=0)
ids = [p for p in T.index[T.dataset == 'MAASTRO'] if (PC.R / 'pre-processed' / 'maastro_c' / f'{p}.png').exists()]
im = {p: np.array(Image.open(PC.R / 'pre-processed' / 'maastro_c' / f'{p}.png')) for p in ids}
def stats(a):
    m = a > 0; pts = np.argwhere(m)
    return dict(log_area=np.log(m.sum()), blobs=ndimage.label(m)[1], mean_int=a[m].mean(),
                diameter=pdist(pts[::max(1, len(pts) // 1500)]).max())
S = pd.DataFrame({p: stats(a) for p, a in im.items()}).T.astype(float)
m = PC.load('model_dm_689.pth.tar')
with torch.no_grad():
    o = m(torch.tensor(np.stack([im[p] for p in ids]).astype(np.float32) / 255)[:, None]).numpy()
S['logit_out'] = np.log(np.clip(o, 1e-6, 1 - 1e-6) / np.clip(1 - o, 1e-6, 1))
Z = (S - S.mean()) / S.std()
f = sm.OLS(Z.logit_out, sm.add_constant(Z[['log_area', 'blobs', 'mean_int', 'diameter']])).fit()
print(f.summary().tables[1]); print('R2', round(f.rsquared, 3))
inc = [p for p in ids if T.at[p, 'DM_incl']]; y = T.loc[inc, 'DM_label'].values
rows = [dict(term=k, beta=f.params[k], p=f.pvalues[k], auc_dm=fauc(y, S.loc[inc, k].values)) for k in ['log_area', 'blobs', 'mean_int', 'diameter']]
rows.append(dict(term='R2', beta=f.rsquared))
pd.DataFrame(rows).to_csv(W / 'published_explain.csv', index=False); print(pd.DataFrame(rows).round(3))
print('HN1 PNGs with >1 blob:', int((S.blobs > 1).sum()), '/', len(S))
