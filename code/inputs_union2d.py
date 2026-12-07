"""2D inputs on the largest slice of primary+nodal GTVs (consistent whole-tumour definition in train and test)."""
import json, numpy as np
from scipy import ndimage
from joblib import Parallel, delayed
from inputs import W, win, crop_c
def one(p):
    d=np.load(W/'vol'/f'{p}.npz'); ct,lab=d['ct'],d['lab']; U=lab>0
    z=int(U.reshape(U.shape[0],-1).sum(1).argmax()); c=[int(round(v)) for v in ndimage.center_of_mass(U[z])]
    m=ndimage.gaussian_filter(win(ct[z]),1.0)*U[z]
    return crop_c(m,c,(180,180),0.0).astype(np.float16), crop_c(U[z].astype(np.float32),c,(180,180),0.0).astype(np.float16)
ids=json.load(open(W/'inputs'/'ids.json'))
r=Parallel(n_jobs=8)(delayed(one)(p) for p in ids)
np.save(W/'inputs'/'m2u_masked.npy',np.stack([a for a,_ in r])); np.save(W/'inputs'/'c_sil2du.npy',np.stack([b for _,b in r])); print('ok')
