"""Published Mateus CNNs on HN1 slices rebuilt from the raw data with/without nodal GTVs (their PNG recipe:
largest-area slice, mask, Gaussian, window [-50,300], 180x180 around the tumour centre, 8-bit)."""
import numpy as np, pandas as pd, torch
from scipy import ndimage
from train import W
def crop_c(a, c, size):
    out=np.zeros((size,size),a.dtype); lo=[int(x)-size//2 for x in c]
    s=[slice(max(l,0),min(l+size,n)) for l,n in zip(lo,a.shape)]; d=[slice(ss.start-l,ss.stop-l) for ss,l in zip(s,lo)]
    out[tuple(d)]=a[tuple(s)]; return out
def build(p, which):
    v=np.load(W/'vol'/f'{p}.npz'); ct,lab=v['ct'],v['lab']
    M=(lab==1) if which=='primary' else (lab>0)
    z=int(M.reshape(M.shape[0],-1).sum(1).argmax())
    w=np.clip((ndimage.gaussian_filter(ct[z].astype(np.float32),1.0)+50)/350,0,1)*M[z]
    c=ndimage.center_of_mass(M[z]); return (crop_c(w,c,180)*255).round().astype(np.uint8)
rows=[]
