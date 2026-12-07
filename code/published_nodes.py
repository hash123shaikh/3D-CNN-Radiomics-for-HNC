"""Published Mateus CNNs on HN1 slices rebuilt from the raw data with/without nodal GTVs (their PNG recipe:
largest-area slice, mask, Gaussian, window [-50,300], 180x180 around the tumour centre, 8-bit)."""
import numpy as np, pandas as pd, torch
from scipy import ndimage
from published_cnn import load, R
from evaluate import fauc, bauc
from train import W
rng=np.random.default_rng(1)
T=pd.read_csv(W/'table.csv',index_col=0)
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
ids=[p for p in T.index[T.dataset=='MAASTRO'] if (W/'vol'/f'{p}.npz').exists()]
imgs={k:{p:build(p,k) for p in ids} for k in ['primary','primary+nodal']}
rows=[]
for task,ck in [('DM','model_dm_689.pth.tar'),('OS','model_os_1341.pth.tar'),('LR','model_lrf_2340.pth.tar')]:
    m=load(ck); inc=[p for p in ids if T.at[p,f'{task}_incl']]; y=T.loc[inc,f'{task}_label'].values; bi=rng.integers(0,len(y),(2000,len(y)))
    S={}
    for k in imgs:
        x=torch.tensor(np.stack([imgs[k][p] for p in inc]).astype(np.float32)/255)[:,None]
        with torch.no_grad(): S[k]=m(x).numpy()
    for k,s in S.items():
        b,ok=bauc(y,s,bi); rows.append(dict(task=task,hn1_input=k,auc=fauc(y,s),lo=np.percentile(b[ok],2.5),hi=np.percentile(b[ok],97.5)))
    d=(bauc(y,S['primary+nodal'],bi)[0]-bauc(y,S['primary'],bi)[0])
    rows.append(dict(task=task,hn1_input='difference (with nodes - primary)',auc=fauc(y,S['primary+nodal'])-fauc(y,S['primary']),lo=np.percentile(d,2.5),hi=np.percentile(d,97.5)))
D=pd.DataFrame(rows); print(D.round(3).to_string(index=False)); D.to_csv(W/'published_nodes.csv',index=False)
