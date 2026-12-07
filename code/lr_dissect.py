"""Why does tumour size predict LR backwards in the Mateus cohort split? Dissect the endpoint definition."""
import numpy as np, pandas as pd
from lifelines import CoxPHFitter
from sklearn.linear_model import LogisticRegression
from evaluate import fauc
from train import W
T = pd.read_csv(W/'table.csv', index_col=0); G = pd.read_csv(W/'geometry.csv', index_col=0)
T = T.loc[T.index.intersection(G.index)]; T['lv'] = np.log(G.vol_primary)
te = T[(T.dataset=='MAASTRO') & T.LR_incl]; y_te = te.LR_label.values
H = 24.0
def report(name, coef):
    s = coef * te.lv.values
    print(f'{name:62s} coef {coef:+.3f}  HN1 AUC {fauc(y_te, s):.3f}')
for cen in [['HGJ','CHUS'], ['HMR','CHUM'], ['HGJ','CHUS','HMR','CHUM'], ['CHUS'], ['HGJ']]:
    d = T[T.centre.isin(cen)]
    print(f'--- training centres {cen}: n={len(d)}  LR events any time {int(d.LR_event.sum())}, within 24 mo {int(((d.LR_event==1)&(d.LR_time<=H)).sum())}, late {int(((d.LR_event==1)&(d.LR_time>H)).sum())}, censored<24 {int(((d.LR_event==0)&(d.LR_time<H)).sum())}')
    inc = d[d.LR_incl]
    report('A binary, censored<24 excluded, late events = 0 (Mateus)', LogisticRegression(C=1e6).fit(inc[['lv']], inc.LR_label).coef_[0,0])
    b = d.copy(); b['y'] = ((b.LR_event==1)).astype(int); b = b[(b.LR_event==1)|(b.LR_time>=H)]
    report('B binary, censored<24 excluded, late events = 1', LogisticRegression(C=1e6).fit(b[['lv']], b.y).coef_[0,0])
    c = d.copy(); c['E'] = ((c.LR_event==1)&(c.LR_time<=H)).astype(int); c['Tm'] = c.LR_time.clip(upper=H)
    report('C Cox, all patients, administratively censored at 24 mo', CoxPHFitter().fit(c[['lv','Tm','E']], 'Tm', 'E').params_['lv'])
    e = d[['lv','LR_time','LR_event']].dropna()
    report('D Cox, all patients, full follow-up', CoxPHFitter().fit(e, 'LR_time', 'LR_event').params_['lv'])
