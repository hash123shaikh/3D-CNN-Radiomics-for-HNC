"""Extent (Feret diameter of all gross disease) as a DM predictor: pre-specified models trained on Canada,
tested on HN1 -- discrimination, risk groups (KM, log-rank), calibration, decision curves."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
from sklearn.linear_model import LogisticRegression
from evaluate import fauc, bauc
from train import W, cindex
rng=np.random.default_rng(11)
T = pd.read_csv(W/'table.csv', index_col=0); G = pd.read_csv(W/'geometry.csv', index_col=0).join(pd.read_csv(W/'geometry2.csv',index_col=0))
T = T.loc[T.index.intersection(G.index)]; G=G.loc[T.index]
X = pd.DataFrame(index=T.index)
X['feret']=G.feret/10; X['lwhole']=np.log(G.vol_whole); X['lprim']=np.log(G.vol_primary)
X['N']=T.clin_n_n1+2*T.clin_n_n2+3*T.clin_n_n3; X['Tst']=T.clin_t_t2+2*T.clin_t_t3+3*T.clin_t_t4
dev=T.index[T.dataset=='HNPET']; te=T.index[T.dataset=='MAASTRO']
MODELS={'N stage':['N'],'T+N stage':['Tst','N'],'primary volume':['lprim'],'whole volume':['lwhole'],'Feret (extent)':['feret'],
        'T+N+whole volume':['Tst','N','lwhole'],'T+N+whole volume+Feret':['Tst','N','lwhole','feret']}
H=24.0
rows=[]; risk_te={}
for name,cols in MODELS.items():
    d=X.loc[dev,cols].copy(); d['t']=T.loc[dev,'DM_time']; d['e']=T.loc[dev,'DM_event']; d=d.dropna()
    m=CoxPHFitter(penalizer=0.01).fit(d,'t','e')
    # internal 5-fold CV on Canada (optimism check)
    folds=np.arange(len(d))%5; rng.shuffle(folds); oof=pd.Series(index=d.index,dtype=float)
    for k in range(5):
        mk=CoxPHFitter(penalizer=0.01).fit(d[folds!=k],'t','e'); oof[d.index[folds==k]]=mk.predict_log_partial_hazard(d[folds==k][cols]).values
    r=m.predict_log_partial_hazard(X.loc[te,cols]); risk_te[name]=r
    inc=[p for p in te if T.at[p,'DM_incl']]; y=T.loc[inc,'DM_label'].values; b,ok=bauc(y,r[inc].values,rng.integers(0,len(y),(2000,len(y))))
    fu=[p for p in te if pd.notna(T.at[p,'DM_time'])]
    rows.append(dict(model=name, canada_cv_cindex=cindex(d.t,d.e,oof), hn1_cindex=cindex(T.loc[fu,'DM_time'],T.loc[fu,'DM_event'],r[fu]),
                     hn1_auc2y=fauc(y,r[inc].values), lo=np.percentile(b[ok],2.5), hi=np.percentile(b[ok],97.5)))
R=pd.DataFrame(rows); print(R.round(3).to_string(index=False)); R.to_csv(W/'extent_models.csv',index=False)
# risk groups: Feret tertile cut-points fixed on Canada, applied to HN1
cuts=np.percentile(X.loc[dev,'feret'],[33.3,66.7]); print('Feret tertile cut-points from Canada (mm):', (cuts*10).round(1))
fig,ax=plt.subplots(1,2,figsize=(11,4.2))
for a,(lab,ids) in zip(ax,[('Canada (development)',dev),('HN1 (external)',te)]):
    d=pd.DataFrame({'t':T.loc[ids,'DM_time'],'e':T.loc[ids,'DM_event'],'g':np.digitize(X.loc[ids,'feret'],cuts)}).dropna()
    for g,c in zip(range(3),['#2b7a2b','#d08c1a','#a02020']):
        x=d[d.g==g]; KaplanMeierFitter().fit(x.t,x.e,label=f'{["low","mid","high"][g]} extent (n={len(x)}, ev={int(x.e.sum())})').plot_survival_function(ax=a,ci_show=False,color=c)
    p=multivariate_logrank_test(d.t,d.g,d.e).p_value
    a.set_title(f'{lab}: freedom from DM by extent tertile (log-rank p={p:.2g})',fontsize=9); a.set_xlim(0,60); a.set_xlabel('months'); a.set_ylim(0.5,1.01)
    print(lab,'DM events per tertile', d.groupby('g').e.agg(['sum','count']).values.tolist(), 'log-rank p', p)
plt.tight_layout(); plt.savefig(W/'fig_km_extent.png',dpi=150)
# decision curve at 2 years (HN1, included patients), net benefit using predicted 2-year risk
inc=[p for p in te if T.at[p,'DM_incl']]; y=T.loc[inc,'DM_label'].values
def pred2y(name):
    cols=MODELS[name]; d=X.loc[dev,cols].copy(); d['t']=T.loc[dev,'DM_time']; d['e']=T.loc[dev,'DM_event']; d=d.dropna()
    m=CoxPHFitter(penalizer=0.01).fit(d,'t','e'); return 1-m.predict_survival_function(X.loc[inc,cols],times=[H]).values[0]
th=np.linspace(0.02,0.30,29); fig,a=plt.subplots(figsize=(6,4.2)); n=len(y)
for name in ['N stage','whole volume','Feret (extent)','T+N+whole volume','T+N+whole volume+Feret']:
    p=pred2y(name); nb=[((p>=t)&(y==1)).sum()/n-((p>=t)&(y==0)).sum()/n*t/(1-t) for t in th]; a.plot(th,nb,label=name)
    print(f'calibration {name:26s}: mean predicted 2y risk {p.mean():.3f} vs observed {y.mean():.3f}')
a.plot(th,[y.mean()-(1-y.mean())*t/(1-t) for t in th],'k--',label='treat all'); a.axhline(0,color='grey',lw=.8,label='treat none')
a.set_ylim(-0.02,0.08); a.set_xlabel('threshold 2-year DM risk'); a.set_ylabel('net benefit'); a.legend(fontsize=7); a.set_title('Decision curves, HN1 (7 events)',fontsize=9)
plt.tight_layout(); plt.savefig(W/'fig_dca_extent.png',dpi=150)
