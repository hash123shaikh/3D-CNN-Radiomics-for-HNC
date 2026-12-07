"""Figures for the report (all from saved result files)."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import statsmodels.api as sm
from train import W
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
C = {'DM': '#1f5fa8', 'OS': '#2e8b57', 'LR': '#b5482d'}

# Fig A: published CNN probes
D = pd.read_csv(W / 'published_cnn.csv')
order = ['original', 'shuffled', 'silhouette', 'binary', 'disc', 'sizenorm', 'area only']
lab = {'original': 'Released PNG', 'shuffled': 'Texture shuffled', 'silhouette': 'Silhouette (mean HU)',
       'binary': 'Binary silhouette', 'disc': 'Equal-area disc', 'sizenorm': 'Size normalised', 'area only': 'PNG area alone'}
fig, ax = plt.subplots(figsize=(10, 3.6)); w = 0.26
for i, t in enumerate(['DM', 'OS', 'LR']):
    d = D[D.task == t].set_index('input').loc[order]
    x = np.arange(len(order)) + (i - 1) * w
    ax.bar(x, d.auc, w, color=C[t], label=f'{t} model', alpha=.9)
    ax.errorbar(x, d.auc, yerr=[d.auc - d.lo, d.hi - d.auc], fmt='none', ecolor='k', lw=.7, capsize=2)
ax.axhline(.5, color='grey', ls='--', lw=.8); ax.set_xticks(range(len(order))); ax.set_xticklabels([lab[o] for o in order])
ax.set_ylabel('External AUC (HN1)'); ax.set_ylim(.1, 1.12); ax.legend(ncol=3, frameon=False, loc='upper center')
ax.set_title('Published Mateus et al. CNNs (released weights) on modified versions of their released HN1 images')
plt.tight_layout(); plt.savefig(W / 'fig_published_probes.png', dpi=170); plt.close()

# Fig B: published model with vs without nodes
N = pd.read_csv(W / 'published_nodes.csv'); N = N[~N.hn1_input.str.startswith('difference')]
fig, ax = plt.subplots(figsize=(5.6, 3.4))
for i, t in enumerate(['DM', 'OS', 'LR']):
    d = N[N.task == t].set_index('hn1_input').loc[['primary', 'primary+nodal']]
    x = np.array([i - .17, i + .17])
    ax.bar(x, d.auc, .32, color=[C[t], C[t]], alpha=.45, edgecolor=C[t]); ax.bar(x[1], d.auc.iloc[1], .32, color=C[t])
    ax.errorbar(x, d.auc, yerr=[d.auc - d.lo, d.hi - d.auc], fmt='none', ecolor='k', lw=.7, capsize=2)
    for xx, v in zip(x, d.auc): ax.text(xx, .12, f'{v:.2f}', ha='center', fontsize=8)
ax.axhline(.5, color='grey', ls='--', lw=.8); ax.set_xticks(range(3)); ax.set_xticklabels(['DM model', 'OS model', 'LR model'])
ax.set_ylabel('External AUC (HN1)'); ax.set_ylim(.05, 1.0)
ax.set_title('HN1 test slices rebuilt from raw data:\nprimary only (light) vs primary + nodal GTVs (dark)', fontsize=9)
plt.tight_layout(); plt.savefig(W / 'fig_published_nodes.png', dpi=170); plt.close()

# Fig C: centre audit + size-outcome odds ratios
T = pd.read_csv(W / 'table.csv', index_col=0); G = pd.read_csv(W / 'geometry.csv', index_col=0)
T = T.loc[T.index.intersection(G.index)]; G = G.loc[T.index]
cent = ['HGJ', 'CHUS', 'HMR', 'CHUM', 'HN1']
sep = [(G.vol_nodal[T.centre == c] > 0).mean() for c in cent]; npos = [(1 - T.clin_n_n0[T.centre == c]).mean() for c in cent]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
x = np.arange(5); ax[0].bar(x - .2, npos, .4, color='#999', label='node-positive (N1-N3)'); ax[0].bar(x + .2, sep, .4, color='#1f5fa8', label='nodal GTV contoured separately')
ax[0].set_xticks(x); ax[0].set_xticklabels(cent); ax[0].set_ylabel('share of patients'); ax[0].legend(frameon=False, fontsize=8, ncol=2, loc='upper center'); ax[0].set_ylim(0, 1.15)
ax[0].set_title('Nodal disease vs separately contoured nodes, by centre')
T['lv'] = np.log2(G.vol_primary); T['lw'] = np.log2(G.vol_whole)
rows = []
for t in ['DM', 'OS', 'LR']:
    for name, cs in [('HGJ+CHUS', ['HGJ', 'CHUS']), ('HMR+CHUM', ['HMR', 'CHUM']), ('HN1', ['HN1'])]:
        d = T[T.centre.isin(cs) & T[f'{t}_incl']]
        m = sm.Logit(d[f'{t}_label'], sm.add_constant(d[['lw']])).fit(disp=0)
        rows.append((t, name, np.exp(m.params.lw), *np.exp(m.conf_int().loc['lw'])))
for y, (t, name, orr, lo, hi) in enumerate(rows):
    ax[1].errorbar(orr, -y, xerr=[[orr - lo], [hi - orr]], fmt='o', color=C[t], capsize=2)
ax[1].axvline(1, color='grey', ls='--', lw=.8); ax[1].set_xscale('log'); ax[1].set_xlim(.3, 20)
ax[1].set_yticks([-y for y in range(len(rows))]); ax[1].set_yticklabels([f'{t}  {n}' for t, n, *_ in rows], fontsize=8)
ax[1].set_xlabel('odds ratio per doubling of whole-tumour volume (95% CI)'); ax[1].set_title('Size-outcome association by cohort')
plt.tight_layout(); plt.savefig(W / 'fig_audit_or.png', dpi=170); plt.close()

# Fig D: 3D occlusion of the whole-disease CNN
O = pd.read_csv(W / 'occlusion3d.csv'); ords = ['intact', 'no_nodes', 'no_primary', 'masks_only', 'ct_only']
labs = ['Intact', 'Nodes removed', 'Primary removed', 'Masks only (CT blanked)', 'CT only (masks blanked)']
fig, ax = plt.subplots(figsize=(9, 3.4)); w = .26
for i, t in enumerate(['DM', 'OS', 'LR']):
    d = O[O.task == t].set_index('input').loc[ords]; x = np.arange(5) + (i - 1) * w
    ax.bar(x, d.auc_ens, w, color=C[t], label=f'{t} model'); ax.errorbar(x, d.auc_ens, yerr=[d.auc_ens - d.lo, d.hi - d.auc_ens], fmt='none', ecolor='k', lw=.7, capsize=2)
ax.axhline(.5, color='grey', ls='--', lw=.8); ax.set_xticks(range(5)); ax.set_xticklabels(labs, fontsize=8); ax.set_ylim(0, 1.1)
ax.set_ylabel('External AUC (HN1)'); ax.legend(ncol=3, frameon=False, loc='upper center')
ax.set_title('3D whole-disease CNN (8-run ensemble) re-scored on HN1 with parts of the input removed')
plt.tight_layout(); plt.savefig(W / 'fig_occlusion3d.png', dpi=170); plt.close()

# Fig E: overview heat map, external AUC (5-fold CV ensembles), * = adds to whole volume (LRT p<0.05, positive)
R = pd.read_csv(W / 'results.csv'); R = R[(R.design == 'cv') & (R.loss == 'bce')]
mods = [('base_vwhole', 'Whole-disease volume'), ('base_clin', 'Clinical (TNM, HPV, age...)'), ('base_clin_vwhole', 'Clinical + volume'),
        ('m2_masked', '2D Mateus-style (primary)'), ('c_sil2d', '2D silhouette control'), ('c_shuf2d', '2D texture-shuffled'), ('c_norm2d', '2D size-normalised'),
        ('m2u_masked', '2D all GTVs'), ('c_sil2du', '2D all-GTV silhouette'),
        ('m5_prim_mask', '3D primary'), ('m5_prim_ctx', '3D primary + context'), ('m6_whole_mask', '3D all GTVs'), ('m6_whole_ctx', '3D all GTVs + context'),
        ('c_mask3d', '3D masks only'), ('c_shuf3d', '3D texture-shuffled'), ('c_norm3d', '3D size-normalised'), ('mil', 'Attention MIL (slices)'),
        ('fm_ctfm_whole_glob', 'CT-FM foundation probe'), ('fm_dino_masked', 'DINOv2 foundation probe')]
M = np.full((len(mods), 3), np.nan); P = np.zeros_like(M, dtype=bool)
for i, (m, _) in enumerate(mods):
    for j, t in enumerate(['DM', 'OS', 'LR']):
        r = R[(R.model == m) & (R.task == t)]
        if len(r): M[i, j] = r.auc_ens.iloc[0]; P[i, j] = (r.p_add.iloc[0] < .05) and (r.b_add.iloc[0] > 0) and m != 'base_vwhole'
fig, ax = plt.subplots(figsize=(6.2, 7.2)); im = ax.imshow(M, cmap='RdBu_r', vmin=.3, vmax=.9, aspect='auto')
for i in range(len(mods)):
    for j in range(3):
        ax.text(j, i, f'{M[i, j]:.2f}' + ('*' if P[i, j] else ''), ha='center', va='center', fontsize=8, color='w' if abs(M[i, j] - .6) > .22 else 'k')
ax.set_xticks(range(3)); ax.set_xticklabels(['DM (2 y)', 'OS (4 y)', 'LR (2 y)']); ax.set_yticks(range(len(mods))); ax.set_yticklabels([n for _, n in mods], fontsize=8)
ax.xaxis.tick_top(); plt.colorbar(im, ax=ax, fraction=.04, label='External AUC (HN1)')
plt.tight_layout(); plt.savefig(W / 'fig_overview.png', dpi=170); plt.close()
print('figures done')
