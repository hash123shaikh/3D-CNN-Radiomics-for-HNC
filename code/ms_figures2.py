"""Manuscript Figs. 1-3 (revision 2): audit, interventions on the published model, train x test matrix."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
from train import W
import published_cnn as PC
from published_nodes_lib import build

O = W / 'ms'
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 8.5, 'axes.labelsize': 8})
C = {'DM': '#1f5fa8', 'OS': '#2e8b57', 'LR': '#b5482d'}
GREY = '#8c8c8c'
T = pd.read_csv(W / 'table.csv', index_col=0)
SH = pd.read_csv(W / 'rev_audit_shape.csv', index_col=0)
cent = ['HGJ', 'CHUS', 'HMR', 'CHUM', 'HN1']


def tag(ax, s, x=-0.16, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=11, fontweight='bold', va='bottom', ha='right')


def released(p):
    return np.array(Image.open(PC.R / 'pre-processed' / ('maastro_c' if p.startswith('HN1') else 'canada_c') /
                               (p + '.png' if p.startswith('HN1') else f'HN-{p}.png')))


# ================================================================ Figure 1: the audit
fig = plt.figure(figsize=(7.2, 6.2))
gs0 = fig.add_gridspec(2, 1, height_ratios=[2.05, 1.25], hspace=.28)
ga = gs0[0].subgridspec(2, 4, wspace=.05, hspace=.12, width_ratios=[1, 1, 1, .95])
for i, p in enumerate(['HMR-004', 'HN1519']):
    for j, (im, t) in enumerate([(released(p), 'Released image'), (build(p, 'primary'), 'Rebuilt: primary GTV'), (build(p, 'primary+nodal'), 'Rebuilt: all GTVs')]):
        ax = fig.add_subplot(ga[i, j]); ax.imshow(im[30:150, 30:150], cmap='gray', vmin=0, vmax=255); ax.set_xticks([]); ax.set_yticks([])
        if i == 0: ax.set_title(t)
        if j == 0: ax.set_ylabel(('Canada (training), ' if i == 0 else 'HN1 (test), ') + p.replace('HN1', 'HN1-'), fontsize=7)
        if i == 0 and j == 0: tag(ax, 'a')
    ax = fig.add_subplot(ga[i, 3]); ax.axis('off'); r = SH.loc[p]
    ax.text(.08, .5, f'Dice with released image\nprimary slice   {r.dice_primary:.2f}\nall-GTV slice   {r.dice_all:.2f}', fontsize=7.5, va='center')
gb = gs0[1].subgridspec(1, 2, wspace=.42)
ax = fig.add_subplot(gb[0]); tag(ax, 'b')
D = SH[SH.differs]
for k, c in enumerate(cent):
    g = D[D.centre == c]; x = np.full(len(g), k) + np.random.default_rng(k).uniform(-.18, .18, len(g))
    ax.scatter(x, g.dice_all - g.dice_primary, s=7, color='#1f5fa8' if c == 'HN1' else GREY, alpha=.75, lw=0)
ax.axhline(0, color='k', lw=.6); ax.set_xticks(range(5))
ax.set_xticklabels([f'{c}\n{int((D[D.centre == c].dice_all > D[D.centre == c].dice_primary).sum())}/{int((D.centre == c).sum())}' for c in cent], fontsize=7)
ax.set_ylabel('Dice(all-GTV) − Dice(primary)'); ax.set_title('Released image closer to all-GTV slice (above 0)', fontsize=8)
ax = fig.add_subplot(gb[1]); tag(ax, 'c')
M = pd.read_csv(W / 'mateus_mask_audit.csv', index_col=0); M = M[M.vol_nodal > 0]
for k, c in enumerate(cent):
    g = M[M.centre == c]
    for off, col, rat in [(-.17, GREY, g.their_cm3 / g.vol_primary), (.17, '#1f5fa8', g.their_cm3 / g.vol_whole)]:
        x = np.full(len(g), k + off) + np.random.default_rng(k).uniform(-.07, .07, len(g))
        ax.scatter(x, rat, s=6, color=col, alpha=.7, lw=0)
ax.axhline(1, color='k', lw=.6); ax.set_yscale('log'); ax.set_ylim(.2, 5); ax.set_yticks([.25, .5, 1, 2, 4]); ax.set_yticklabels(['0.25', '0.5', '1', '2', '4'])
ax.set_xticks(range(5)); ax.set_xticklabels(cent, fontsize=7); ax.set_ylabel('Released volume / our volume')
ax.scatter([], [], color=GREY, s=10, label='vs primary GTV'); ax.scatter([], [], color='#1f5fa8', s=10, label='vs all GTVs')
ax.legend(frameon=False, fontsize=6.5, loc='upper left'); ax.set_title('Released tumour volumes (patients with nodal GTVs)', fontsize=8)
plt.savefig(O / 'Fig1.png', dpi=300, bbox_inches='tight'); plt.close()

# ================================================================ Figure 2: what the published model does
P2 = pd.read_csv(W / 'ri2_paired.csv'); OE = pd.read_csv(W / 'oof_edits.csv'); E = pd.read_csv(W / 'ri_dm_events.csv')
from rebuild_faithful import build_faithful, score as fscore
hn_ids = [p for p in T.index[T.dataset == 'MAASTRO']]
inc = [p for p in hn_ids if T.at[p, 'DM_incl']]; yy = T.loc[inc, 'DM_label'].values
for k, which in [('pct_faithful_primary', 'primary'), ('pct_faithful_all', 'all')]:
    s_ = fscore([build_faithful(p, which, 1) for p in inc], 'DM'); s_ = pd.Series(s_, index=inc)
    E[k] = [100 * (s_[[p for p, l in zip(inc, yy) if l == 0]] < s_[p]).mean() for p in E.patient_id]
E.to_csv(W / 'ri2_dm_events.csv', index=False)
fig = plt.figure(figsize=(7.2, 6.4)); gs = fig.add_gridspec(2, 2, hspace=.55, wspace=.42)
from matplotlib.patches import Patch
ax = fig.add_subplot(gs[0, 0]); tag(ax, 'a')
arms = [('intact', 1), ('area_control', .6), ('spread_control', .42), ('nodes_d2', .25)]
for i, t in enumerate(['DM', 'OS', 'LR']):
    r = P2[(P2.analysis == 'HN1 released image') & (P2.task == t)].set_index('input')
    vals = [r.auc_ref.iloc[0]] + [r.at[k, 'auc'] for k, _ in arms[1:]]
    for j, (v, (_, al)) in enumerate(zip(vals, arms)):
        ax.bar(i + j * .2, v, .18, color=C[t], alpha=al)
        if t == 'DM': ax.text(i + j * .2, v + .012, f'{v:.2f}', ha='center', fontsize=5.5)
ax.set_xticks(np.arange(3) + .3); ax.set_xticklabels(['DM', 'OS', 'LR']); ax.set_ylim(.3, 1.02); ax.axhline(.5, color=GREY, ls='--', lw=.7)
ax.set_ylabel('External AUC (HN1), released weights'); ax.set_title('Edits of the released HN1 images', fontsize=8)
ax.legend(handles=[Patch(color='k', alpha=a_, label=l) for a_, l in [(1, 'intact'), (.6, 'same area, primary boundary'),
          (.42, 'tip of primary removed'), (.25, 'nodes erased')]], frameon=False, fontsize=5.8, loc='upper right')
ax = fig.add_subplot(gs[0, 1]); tag(ax, 'b')
for i, t in enumerate(['DM', 'OS', 'LR']):
    for j, (coh, col) in enumerate([('Canada', GREY), ('HMR+CHUM', '#555555'), ('HN1', C[t])]):
        r = P2[(P2.analysis == f'faithful rebuild, add nodes: {coh}') & (P2.task == t)].iloc[0]; x = i + (j - 1) * .25
        ax.errorbar(x, r.delta, yerr=[[r.delta - r.lo], [r.hi - r.delta]], fmt='o' if j != 1 else 's', color=col, ms=3.8, capsize=2, lw=.9)
ax.axhline(0, color='k', lw=.6); ax.set_xticks(range(3)); ax.set_xticklabels(['DM', 'OS', 'LR']); ax.set_xlim(-.6, 2.6)
ax.set_ylabel('ΔAUC from adding nodal tumour'); ax.set_title('Adding nodes (faithful rebuild)', fontsize=8)
ax.scatter([], [], color=GREY, s=10, label='Canada, all centres'); ax.scatter([], [], color='#555555', marker='s', s=10, label='HMR + CHUM')
ax.scatter([], [], color=C['DM'], s=10, label='HN1'); ax.legend(frameon=False, fontsize=6, loc='upper right')
ax = fig.add_subplot(gs[1, 0]); tag(ax, 'c')
ed = ['shuffled', 'silhouette', 'binary', 'sizenorm', 'disc']; lab = ['Texture\nshuffled', 'Silhouette', 'Binary', 'Size\nnormalised', 'Equal-area\ndisc']
r = OE[OE.task == 'DM'].set_index('edit').loc[ed]
for j, (k, col, lb) in enumerate([('canada', GREY, 'Canada, held-out folds (27 events)'), ('hn1', C['DM'], 'HN1 (7 events)')]):
    x = np.arange(5) + (j - .5) * .3
    ax.errorbar(x, r[f'{k}_delta'], yerr=[r[f'{k}_delta'] - r[f'{k}_lo'], r[f'{k}_hi'] - r[f'{k}_delta']], fmt='o', color=col, ms=4, capsize=2, lw=.9, label=lb)
ax.axhline(0, color='k', lw=.6); ax.set_xticks(range(5)); ax.set_xticklabels(lab, fontsize=6.5); ax.set_ylabel('ΔAUC vs unedited slice (DM)')
ax.legend(frameon=False, fontsize=6.3, loc='upper left'); ax.set_title('Edits on held-out patients (retrained models)', fontsize=8)
ax = fig.add_subplot(gs[1, 1]); tag(ax, 'd')
cols = [('pct_released', 'Released'), ('pct_area_control', 'Area\ncontrol'), ('pct_nodes_removed', 'Nodes\nerased'), ('pct_faithful_all', 'Rebuilt\nall GTVs'), ('pct_faithful_primary', 'Rebuilt\nprimary')]
for _, r_ in E.iterrows():
    ax.plot(range(5), [r_[c] for c, _ in cols], '-o', ms=3, lw=.8, alpha=.85)
ax.axhline(50, color=GREY, ls='--', lw=.7); ax.set_xticks(range(5)); ax.set_xticklabels([l for _, l in cols], fontsize=6.5)
ax.set_ylabel('Percentile among non-events'); ax.set_ylim(0, 103); ax.set_xlim(-.3, 4.3)
ax.set_title('The seven HN1 distant metastases', fontsize=8)
plt.savefig(O / 'Fig2.png', dpi=300, bbox_inches='tight'); plt.close()

# ================================================================ Figure 3: train x test matrix
S = pd.read_csv(W / 'matrix2x2_summary.csv')
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw={'wspace': .5, 'width_ratios': [1, 1, 1.15]})
for ax, arch, tl, tg in [(axs[0], 'published', 'Published architecture,\nretrained (10 runs per cell)', 'a'), (axs[1], 'ours', 'Our 2D network\n(10 runs per cell)', 'b')]:
    tag(ax, tg)
    s = S[(S.arch == arch) & (S.task == 'DM') & (S.test != 'all minus primary')].set_index(['train', 'test'])
    Mx = np.array([[s.loc[(tr, td), 'hn1_auc'] for td in ['primary', 'all']] for tr in ['primary', 'all']])
    ax.imshow(Mx, cmap='RdBu_r', vmin=.4, vmax=1.0)
    for i in range(2):
        for j in range(2):
            tr, td = ['primary', 'all'][i], ['primary', 'all'][j]; r = s.loc[(tr, td)]
            ax.text(j, i, f'{r.hn1_auc:.2f}\n({r.hn1_lo:.2f}–{r.hn1_hi:.2f})', ha='center', va='center', fontsize=7,
                    color='w' if r.hn1_auc > .82 else 'k', fontweight='bold' if (i, j) == (0, 1) else 'normal')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['primary', 'all GTVs']); ax.set_yticks([0, 1]); ax.set_yticklabels(['primary', 'all GTVs'])
    ax.set_xlabel('Test slice (HN1)'); ax.set_ylabel('Training slice' if tg == 'a' else ''); ax.set_title(tl, fontsize=7.5)
    if tg == 'b': ax.set_yticklabels(['', ''])
    for sp in ax.spines.values(): sp.set_visible(False)
ax = axs[2]; tag(ax, 'c')
d = S[(S.test == 'all minus primary') & (S.train == 'primary')]
for i, t in enumerate(['DM', 'OS', 'LR']):
    for j, (arch, mk) in enumerate([('published', 'o'), ('ours', 's')]):
        r = d[(d.arch == arch) & (d.task == t)].iloc[0]
        for k, (v, lo, hi, col) in enumerate([(r.canada_oof_auc, r.canada_lo, r.canada_hi, GREY), (r.hn1_auc, r.hn1_lo, r.hn1_hi, C[t])]):
            x = i + (j - .5) * .36 + (k - .5) * .14
            ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt=mk, color=col, ms=3.5, capsize=1.5, lw=.8)
ax.axhline(0, color='k', lw=.6); ax.set_xticks(range(3)); ax.set_xticklabels(['DM', 'OS', 'LR']); ax.set_xlim(-.6, 2.6)
ax.set_ylabel('ΔAUC (all-GTV − primary test slice)'); ax.set_title('Primary-trained models: effect of\nshowing nodes at test time', fontsize=7.5)
ax.scatter([], [], marker='o', color='k', s=8, label='published arch.'); ax.scatter([], [], marker='s', color='k', s=8, label='our network')
ax.scatter([], [], color=GREY, s=8, label='Canada, out-of-fold'); ax.scatter([], [], color=C['DM'], s=8, label='HN1')
ax.legend(frameon=False, fontsize=5.8, loc='upper right', ncol=1)
plt.savefig(O / 'Fig3.png', dpi=300, bbox_inches='tight'); plt.close()
print('figs 1-3 done')
