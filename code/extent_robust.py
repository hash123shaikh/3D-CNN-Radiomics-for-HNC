import numpy as np, pandas as pd
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from evaluate import fauc, bauc
from train import W, cindex
rng=np.random.default_rng(21)
T = pd.read_csv(W/'table.csv', index_col=0); G = pd.read_csv(W/'geometry.csv', index_col=0).join(pd.read_csv(W/'geometry2.csv',index_col=0))
T = T.loc[T.index.intersection(G.index)]; G=G.loc[T.index]
te=[p for p in T.index if T.at[p,'dataset']=='MAASTRO' and T.at[p,'DM_incl']]; y=T.loc[te,'DM_label'].values
N=(T.clin_n_n1+2*T.clin_n_n2+3*T.clin_n_n3).loc[te].values
# primary-only Feret
def feret_mask(p, which):
    lab=np.load(W/'vol'/f'{p}.npz')['lab']; pts=np.argwhere(lab==1 if which=='P' else lab>0).astype(float)
    if len(pts)<5: return 0.0
    h=pts[ConvexHull(pts).vertices]; return pdist(h).max()
fp=pd.Series({p:feret_mask(p,'P') for p in te})
S={'Feret (all GTVs)':G.loc[te,'feret'].values,'Feret (primary only)':fp.values,'whole volume':G.loc[te,'vol_whole'].values,
   'primary volume':G.loc[te,'vol_primary'].values,'N stage':N}
bi=rng.integers(0,len(y),(4000,len(y)))
B={k:bauc(y,v,bi) for k,v in S.items()}
print('HN1 2-year DM (7/109): AUC and paired bootstrap difference vs Feret (all GTVs)')
for k,v in S.items():
    d=(B['Feret (all GTVs)'][0]-B[k][0])[B[k][1]]
    print(f'  {k:22s} AUC {fauc(y,v):.3f}   Feret minus this: {fauc(y,S["Feret (all GTVs)"])-fauc(y,v):+.3f} [{np.percentile(d,2.5):+.3f},{np.percentile(d,97.5):+.3f}]  P(diff<=0)={np.mean(d<=0):.3f}')
# permutation p-value of Feret AUC
a0=fauc(y,S['Feret (all GTVs)']); perm=[fauc(rng.permutation(y),S['Feret (all GTVs)']) for _ in range(20000)]
print(f'  permutation p (AUC>= {a0:.3f} under null): {np.mean(np.array(perm)>=a0):.5f}')
# within N strata
print('Within N-stage strata (HN1, DM label):')
for lab,m in [('N0',N==0),('N1',N==1),('N2+',N>=2)]:
    yy=y[m]; print(f'  {lab}: n={m.sum()} events={int(yy.sum())}', f'Feret AUC {fauc(yy,S["Feret (all GTVs)"][m]):.3f}' if 0<yy.sum()<m.sum() else '')
# Canada: same comparisons with C-index (more events)
dev=[p for p in T.index if T.at[p,'dataset']=='HNPET' and pd.notna(T.at[p,'DM_time'])]
print('Canada DM C-index: Feret', round(cindex(T.loc[dev,'DM_time'],T.loc[dev,'DM_event'],G.loc[dev,'feret']),3),
      ' whole vol', round(cindex(T.loc[dev,'DM_time'],T.loc[dev,'DM_event'],G.loc[dev,'vol_whole']),3))
for c in ['HGJ','CHUS','HMR','CHUM']:
    ids=[p for p in dev if T.at[p,'centre']==c]
    print(f'  {c}: DM events {int(T.loc[ids,"DM_event"].sum())}  C Feret {cindex(T.loc[ids,"DM_time"],T.loc[ids,"DM_event"],G.loc[ids,"feret"]):.3f}  C whole vol {cindex(T.loc[ids,"DM_time"],T.loc[ids,"DM_event"],G.loc[ids,"vol_whole"]):.3f}  separate nodes {np.mean(G.loc[ids,"vol_nodal"]>0):.2f}')
