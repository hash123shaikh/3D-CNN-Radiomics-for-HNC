"""Figure of the protocol v2 analysis: development and HN1 AUC of the candidates and of clinical + volume.
  python v2_figure.py [results folder] [output png]    defaults: ../work/v2, ../work/ms/P2_v2_candidates.png"""
import sys
from pathlib import Path
import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from train import W, CENTRES
sys.path.insert(0, str(W.parent / 'manuscript')); from v2_tables import NAME, TASK, LOCO_ORDER

assert [CENTRES[k - 1] for k in LOCO_ORDER] == ['HGJ', 'CHUS', 'HMR', 'CHUM'], CENTRES
d = Path(sys.argv[1]) if len(sys.argv) > 1 else W / 'v2'; o = Path(sys.argv[2]) if len(sys.argv) > 2 else W / 'ms' / 'P2_v2_candidates.png'
D = pd.read_csv(d / 'selection_dev.csv').set_index(['task', 'candidate']); S = pd.read_csv(d / 'final_secondary.csv').set_index(['task', 'model'])
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True, gridspec_kw={'wspace': .2})
for ax, t, tg in zip(axs, TASK, 'abc'):
    for i, c in enumerate(NAME):
        s = S.loc[(t, c)]; col = '#c46a1b' if c == 'clinvol' else '#2f6db3'
        ax.errorbar(s.auc, -i, xerr=[[s.auc - s.lo], [s.hi - s.auc]], fmt='o', color=col, ms=4, capsize=2, lw=1)
        ax.plot(D.loc[(t, c)].cv_auc, -i + .24, 'D', mfc='white', mec='#555', ms=3.6)
        if s.final: ax.text(.985, -i, '*', transform=ax.get_yaxis_transform(), va='center', ha='right', fontsize=11)
    ax.axvline(S.loc[(t, 'clinvol')].auc, color='#c46a1b', ls='--', lw=.7); ax.axvline(.5, color='#ccc', lw=.6)
    ax.set_xlim(.25, 1.03); ax.set_ylim(-len(NAME) + .4, .6); ax.set_xlabel('AUC')
    ax.set_title(f'{TASK[t]}\nHN1, {int(s.events)} events / {int(s.n)}', fontsize=7.5); ax.text(-.02, 1.05, tg, transform=ax.transAxes, fontsize=11, fontweight='bold', ha='right')
axs[0].set_yticks([-i for i in range(len(NAME))]); axs[0].set_yticklabels(NAME.values(), fontsize=7)
h = [plt.Line2D([], [], marker='o', color='#2f6db3', lw=1, ms=4, label='HN1 (95% CI)'), plt.Line2D([], [], marker='D', ls='', mfc='white', mec='#555', ms=3.6, label='Development, cross-validation')]
fig.legend(handles=h, loc='lower center', ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(.5, -.12))
plt.savefig(o, dpi=300, bbox_inches='tight'); print('saved', o)
