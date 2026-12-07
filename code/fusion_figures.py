"""Figures 2-6 of the method paper (3D CNN + CT-FM + clinical fusion), from fusion_results/scores/oof and occlusion."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from train import W

O = W / 'ms'
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 8.5})
T = pd.read_csv(W / 'table.csv', index_col=0)
R = pd.read_csv(W / 'fusion_results.csv'); S = pd.read_csv(W / 'fusion_scores.csv', index_col=0); OOF = pd.read_csv(W / 'fusion_oof.csv', index_col=0)
TASKS = [('DM', 'Distant metastasis (2 y)'), ('LR', 'Locoregional recurrence (2 y)'), ('OS', 'Overall survival (4 y)')]
PROP = 'Proposed (3D CNN + CT-FM + clinical)'
STY = {'Published CNN (Mateus et al.)': ('#7f7f7f', '--'), 'Clinical + volume': ('#c46a1b', '-'), '3D CNN': ('#2f6db3', '-'),
       PROP: ('#2e8b57', '-'), 'Proposed + volume': ('#6a3d9a', '-')}
SHORT = {'Published CNN (Mateus et al.)': 'Published 2D CNN', 'Clinical + volume': 'Clinical + volume', '3D CNN': '3D CNN',
         PROP: '3D CNN + CT-FM + clinical', 'Proposed + volume': '+ volume'}


def tag(ax, s):
    ax.text(-0.14, 1.06, s, transform=ax.transAxes, fontsize=11, fontweight='bold', va='bottom')


def inc(task):
    te = S.index; return [p for p in te if T.at[p, f'{task}_incl']]


# ---------------------------------------------------------------- Fig 2: ROC curves
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw={'wspace': .35})
for ax, (t, tl), tg in zip(axs, TASKS, 'abc'):
    ii = inc(t); y = T.loc[ii, f'{t}_label'].values
    for m, (c, ls) in STY.items():
        fpr, tpr, _ = roc_curve(y, S.loc[ii, f'{t}|{m}'])
        a = R[(R.task == t) & (R.model == m)].external_auc.iloc[0]
        ax.plot(fpr, tpr, color=c, ls=ls, lw=1.1, label=f'{SHORT[m]} {a:.2f}')
    ax.plot([0, 1], [0, 1], color='#bbb', lw=.6); ax.set_title(f'{tl}\nHN1, {int(y.sum())} events / {len(y)}', fontsize=7.5)
    ax.set_xlabel('1 − specificity'); ax.set_ylabel('Sensitivity' if tg == 'a' else ''); ax.legend(frameon=False, fontsize=5.6, loc='lower right'); tag(ax, tg)
plt.savefig(O / 'P2_Fig2_roc.png', dpi=300, bbox_inches='tight'); plt.close()

# ---------------------------------------------------------------- Fig 3: forest plot of external AUC
order = ['Published CNN (Mateus et al.)', 'Clinical', 'Clinical + volume', '2D CNN (retrained)', '2D CNN, all GTVs', '3D CNN, primary only',
         '3D CNN, masks only', '3D CNN', 'CT-FM', '3D CNN + CT-FM', 'Clinical + 3D CNN', PROP, 'Proposed + volume']
lab = ['Published 2D CNN (released)', 'Clinical', 'Clinical + volume', '2D CNN, primary (retrained)', '2D CNN, all GTVs (retrained)', '3D CNN, primary only',
       '3D CNN, masks only', '3D CNN, whole disease', 'CT-FM', '3D CNN + CT-FM', 'Clinical + 3D CNN', '3D CNN + CT-FM + clinical', '  + whole-disease volume']
fig, axs = plt.subplots(1, 3, figsize=(7.2, 4.1), sharey=True, gridspec_kw={'wspace': .28})
for ax, (t, tl), tg in zip(axs, TASKS, 'abc'):
    r = R[R.task == t].set_index('model').loc[order]
    for i, (m, row) in enumerate(r.iterrows()):
        c = '#7f7f7f' if i == 0 else ('#2e8b57' if m in (PROP, 'Proposed + volume') else '#c46a1b' if m.startswith('Clinical') and m != 'Clinical + 3D CNN' else '#2f6db3')
        ax.errorbar(row.external_auc, -i, xerr=[[row.external_auc - row.lo], [row.hi - row.external_auc]], fmt='o', color=c, ms=3.8, capsize=1.8, lw=.9)
        ax.text(1.01, -i, f'{row.external_auc:.2f}', va='center', fontsize=5.6, transform=ax.get_yaxis_transform())
    ax.axvline(r.external_auc.iloc[0], color='#7f7f7f', ls='--', lw=.7); ax.axvline(.5, color='#ccc', lw=.6)
    ax.set_xlim(.3, 1.0); ax.set_title(tl, fontsize=7.5); ax.set_xlabel('External AUC (HN1)'); tag(ax, tg)
axs[0].set_yticks([-i for i in range(len(order))]); axs[0].set_yticklabels(lab, fontsize=6.6)
plt.savefig(O / 'P2_Fig3_forest.png', dpi=300, bbox_inches='tight'); plt.close()

# ---------------------------------------------------------------- Fig 4: calibration and decision curves
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6), gridspec_kw={'wspace': .35, 'hspace': .5})
for j, (t, tl) in enumerate(TASKS):
    ii = inc(t); y = T.loc[ii, f'{t}_label'].values
    ax = axs[0, j]
    for m in [PROP, 'Clinical + volume']:
        p = S.loc[ii, f'{t}|{m}'].values; q = pd.qcut(p, 4, labels=False, duplicates='drop')
        mp = [p[q == k].mean() for k in np.unique(q)]; ob = [y[q == k].mean() for k in np.unique(q)]
        ax.plot(mp, ob, 'o-', color=STY[m][0], ms=3.5, lw=1, label=SHORT[m])
    mx = max(.5, y.mean() * 2.2); ax.plot([0, mx], [0, mx], color='#bbb', lw=.6); ax.set_xlim(0, mx); ax.set_ylim(0, mx)
    ax.set_xlabel('Predicted risk'); ax.set_ylabel('Observed risk' if j == 0 else ''); ax.set_title(tl, fontsize=7.5)
    if j == 0: ax.legend(frameon=False, fontsize=5.8, loc='upper left'); tag(ax, 'a')
    ax = axs[1, j]; th = np.linspace(.02, min(.6, y.mean() * 2.5), 40); n = len(y)
    for m in ['Clinical + volume', PROP]:
        p = S.loc[ii, f'{t}|{m}'].values
        nb = [((p >= h) & (y == 1)).sum() / n - ((p >= h) & (y == 0)).sum() / n * h / (1 - h) for h in th]
        ax.plot(th, nb, color=STY[m][0], ls=STY[m][1], lw=1, label=SHORT[m])
    ax.plot(th, [y.mean() - (1 - y.mean()) * h / (1 - h) for h in th], color='k', lw=.6, ls=':', label='treat all'); ax.axhline(0, color='#999', lw=.6)
    ax.set_ylim(-.02, max(.05, y.mean() * 1.1)); ax.set_xlabel('Threshold probability'); ax.set_ylabel('Net benefit' if j == 0 else '')
    if j == 0: ax.legend(frameon=False, fontsize=5.6, loc='upper right'); tag(ax, 'b')
plt.savefig(O / 'P2_Fig4_calibration_dca.png', dpi=300, bbox_inches='tight'); plt.close()

# ---------------------------------------------------------------- Fig 5: risk groups (tertiles fixed on Canadian out-of-fold)
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw={'wspace': .35})
km_rows = []
for ax, (t, tl), tg in zip(axs, TASKS, 'abc'):
    fu = [p for p in S.index if pd.notna(T.at[p, f'{t}_time'])]
    cuts_can = np.nanpercentile(OOF[f'{t}|{PROP}'].dropna(), [33.3, 66.7])
    gc = np.bincount(np.digitize(S.loc[fu, f'{t}|{PROP}'], cuts_can), minlength=3)
    cuts = np.percentile(S.loc[fu, f'{t}|{PROP}'], [33.3, 66.7])   # outcome-blind tertiles of predicted risk within HN1
    d = pd.DataFrame({'t': T.loc[fu, f'{t}_time'], 'e': T.loc[fu, f'{t}_event'], 'g': np.digitize(S.loc[fu, f'{t}|{PROP}'], cuts)})
    for g, c, nm in zip(range(3), ['#2b7a2b', '#d08c1a', '#a02020'], ['low', 'intermediate', 'high']):
        x = d[d.g == g]
        if len(x): KaplanMeierFitter().fit(x.t, x.e, label=f'{nm} ({int(x.e.sum())}/{len(x)})').plot_survival_function(ax=ax, ci_show=False, color=c, lw=1.1)
    pv = multivariate_logrank_test(d.t, d.g, d.e).p_value; km_rows.append(dict(task=t, logrank_p=pv, canada_cut_low=cuts_can[0], canada_cut_high=cuts_can[1], n_low_canada_cuts=gc[0], n_mid_canada_cuts=gc[1], n_high_canada_cuts=gc[2]))
    ax.set_xlim(0, 60); ax.set_xlabel('Months'); ax.set_ylabel('Event-free' if tg == 'a' else ''); ax.set_title(f'{tl}\nlog-rank P = {pv:.2g}', fontsize=7.5)
    ax.legend(frameon=False, fontsize=5.6, loc='lower left'); tag(ax, tg)
pd.DataFrame(km_rows).to_csv(W / 'fusion_km.csv', index=False)
plt.savefig(O / 'P2_Fig5_km.png', dpi=300, bbox_inches='tight'); plt.close()

# ---------------------------------------------------------------- Fig 6: matched-input comparison and occlusion
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={'wspace': .3, 'width_ratios': [1.1, 1]})
ax = axs[0]; tag(ax, 'a'); RC = pd.read_csv(W / 'rf_contrast.csv').set_index('task')
for i, (t, _) in enumerate(TASKS):
    vals = [R[(R.task == t) & (R.model == 'Published CNN (Mateus et al.)')].external_auc.iloc[0], RC.at[t, 'auc_primary'],
            R[(R.task == t) & (R.model == '3D CNN')].external_auc.iloc[0], R[(R.task == t) & (R.model == PROP)].external_auc.iloc[0]]
    for j, (v, c) in enumerate(zip(vals, ['#bdbdbd', '#7f7f7f', '#2f6db3', '#2e8b57'])):
        ax.bar(i + (j - 1.5) * .2, v, .18, color=c); ax.text(i + (j - 1.5) * .2, v + .01, f'{v:.2f}', ha='center', fontsize=5.4)
ax.axhline(.5, color='#ccc', lw=.6); ax.set_xticks(range(3)); ax.set_xticklabels(['DM', 'LR', 'OS']); ax.set_ylim(.3, 1.0); ax.set_ylabel('External AUC (HN1)')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label=l) for c, l in [('#bdbdbd', 'Published, released test images'), ('#7f7f7f', 'Published, primary-only test slices'),
          ('#2f6db3', '3D CNN'), ('#2e8b57', '3D CNN + CT-FM + clinical')]], frameon=False, fontsize=5.8, loc='upper right')
ax.set_title('Matched-input comparison', fontsize=8)
ax = axs[1]; tag(ax, 'b'); Oc = pd.read_csv(W / 'occlusion_fixed.csv'); ords = ['intact', 'no_nodes', 'no_primary', 'masks_only', 'ct_only']
for i, (t, c) in enumerate([('DM', '#1f5fa8'), ('LR', '#b5482d'), ('OS', '#2e8b57')]):
    d = Oc[Oc.task == t].set_index('input').loc[ords]; x = np.arange(5) + (i - 1) * .26
    ax.bar(x, d.auc, .24, color=c, label=t); ax.errorbar(x, d.auc, yerr=[d.auc - d.lo, d.hi - d.auc], fmt='none', ecolor='k', lw=.5, capsize=1.2)
ax.axhline(.5, color='#999', ls='--', lw=.6); ax.set_xticks(range(5)); ax.set_xticklabels(['Intact', 'No\nnodes', 'No\nprimary', 'Masks\nonly', 'CT\nonly'], fontsize=6.5)
ax.set_ylim(0, 1.08); ax.set_ylabel('External AUC (HN1)'); ax.legend(frameon=False, fontsize=6.3, ncol=3, loc='upper center'); ax.set_title('Occlusion of the 3D CNN input', fontsize=8)
plt.savefig(O / 'P2_Fig6_matched_occlusion.png', dpi=300, bbox_inches='tight'); plt.close()
print('fusion figures done'); print(pd.DataFrame(km_rows).round(4))
