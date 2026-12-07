"""Manuscript figures (Nature style, full width, lettered panels) from saved results.  -> ../work/ms/Fig*.png"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from train import W
import published_cnn as PC
from published_nodes_lib import build

O = W / 'ms'; O.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 8.5, 'axes.labelsize': 8})
C = {'DM': '#1f5fa8', 'OS': '#2e8b57', 'LR': '#b5482d'}
T = pd.read_csv(W / 'table.csv', index_col=0)
A = pd.read_csv(W / 'png_audit.csv', index_col=0)
SH = pd.read_csv(W / 'rev_audit_shape.csv', index_col=0)


def tag(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=11, fontweight='bold', va='bottom', ha='right')


def pngimg(p):
    c = A.at[p, 'centre'] if p in A.index else None
    f = PC.R / 'pre-processed' / ('maastro_c' if p.startswith('HN1') else 'canada_c') / (p + '.png' if p.startswith('HN1') else f'HN-{p}.png')
    return np.array(Image.open(f))


# ---------------- Figure 1: released images vs raw-data reconstructions ----------------
hn = A[(A.centre == 'HN1') & A.nodes & (A.png_blobs > 1)].copy()
hn = hn[hn.err_union < hn.err_prim].sort_values('err_union')
dm = [p for p in hn.index if T.at[p, 'DM_label'] == 1 and T.at[p, 'DM_incl']]
ex_h = (dm[:1] + [p for p in hn.index if p not in dm])[:2]
ca = A[(A.centre != 'HN1') & A.nodes].sort_values('err_prim')
ex_c = [ca.index[0]]
fig = plt.figure(figsize=(7.2, 7.4))
gs0 = fig.add_gridspec(2, 1, height_ratios=[3, 1.35], hspace=.22); gs = gs0[0].subgridspec(3, 4, hspace=.3, wspace=.06); gb = gs0[1].subgridspec(1, 2, wspace=.38)
cols = ['Released PNG', 'Rebuilt: primary GTV', 'Rebuilt: all GTVs']
for i, p in enumerate(ex_c + ex_h):
    ims = [pngimg(p), build(p, 'primary'), build(p, 'primary+nodal')]
    for j, im in enumerate(ims):
        ax = fig.add_subplot(gs[i, j]); ax.imshow(im[30:150, 30:150], cmap='gray', vmin=0, vmax=255); ax.set_xticks([]); ax.set_yticks([])
        if i == 0: ax.set_title(cols[j])
        if j == 0: ax.set_ylabel(('Canada, ' if i == 0 else 'HN1, ') + p.replace('HN1', 'HN1-'), fontsize=7.5)
        if i == 0 and j == 0: tag(ax, 'a')
    ax = fig.add_subplot(gs[i, 3]); ax.axis('off')
    r = SH.loc[p]
    ax.text(0.05, 0.5, f'Dice with released image\nprimary slice  {r.dice_primary:.2f}\nall-GTV slice  {r.dice_all:.2f}\n'
            f'closer to: {"all GTVs" if r.dice_all > r.dice_primary else "primary"}', fontsize=7, va='center')
# panel b: audit summary; panel c: published model on rebuilt slices
ax = fig.add_subplot(gb[0]); tag(ax, 'b')
cent = ['HGJ', 'CHUS', 'HMR', 'CHUM', 'HN1']; npos = SH[SH.differs]
fr = [(npos[npos.centre == c].dice_all > npos[npos.centre == c].dice_primary).mean() for c in cent]
nn = [(npos.centre == c).sum() for c in cent]
ax.bar(range(5), fr, color=['#999'] * 4 + ['#1f5fa8']); ax.set_xticks(range(5)); ax.set_xticklabels([f'{c}\n(n={n})' for c, n in zip(cent, nn)], fontsize=7)
ax.set_ylabel('Share of released images closer\nto the all-GTV slice (Dice)'); ax.set_ylim(0, 1.12)
ax.set_title('Nodes change the largest slice by >10%', fontsize=8)
for k, v in enumerate(fr): ax.text(k, v + .02, f'{v:.2f}', ha='center', fontsize=7)
ax = fig.add_subplot(gb[1]); tag(ax, 'c')
N = pd.read_csv(W / 'published_nodes.csv'); N = N[~N.hn1_input.str.startswith('difference')]
for i, t in enumerate(['DM', 'OS', 'LR']):
    d = N[N.task == t].set_index('hn1_input').loc[['primary', 'primary+nodal']]; x = np.array([i - .18, i + .18])
    ax.bar(x[0], d.auc.iloc[0], .34, color=C[t], alpha=.35); ax.bar(x[1], d.auc.iloc[1], .34, color=C[t])
    ax.errorbar(x, d.auc, yerr=[d.auc - d.lo, d.hi - d.auc], fmt='none', ecolor='k', lw=.6, capsize=2)
ax.axhline(.5, color='grey', ls='--', lw=.7); ax.set_xticks(range(3)); ax.set_xticklabels(['DM', 'OS', 'LR']); ax.set_ylim(0, 1.05)
ax.set_ylabel('External AUC (HN1)'); ax.set_title('Published models on rebuilt HN1 slices', fontsize=8)
plt.savefig(O / 'Fig1_v1.png', dpi=300, bbox_inches='tight'); plt.close()

# ---------------- Figure 2: published model probes ----------------
D = pd.read_csv(W / 'published_cnn.csv')
order = ['original', 'shuffled', 'silhouette', 'binary', 'disc', 'sizenorm', 'area only']
lab = ['Released', 'Texture\nshuffled', 'Silhouette', 'Binary', 'Equal-area\ndisc', 'Size\nnormalised', 'Area\nonly']
imgs = {p: np.array(Image.open(PC.R / 'pre-processed' / 'maastro_c' / f'{p}.png')) for p in ex_h[:1]}
med = np.median([(np.array(Image.open(f)) > 0).sum() for f in (PC.R / 'pre-processed' / 'maastro_c').glob('*.png')])
V = PC.variants(imgs[ex_h[0]], med)
fig = plt.figure(figsize=(7.2, 4.4)); gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.9], hspace=.3, wspace=.05)
for j, k in enumerate(order[:6]):
    ax = fig.add_subplot(gs[0, j]); ax.imshow(V[k][30:150, 30:150], cmap='gray', vmin=0, vmax=255); ax.axis('off'); ax.set_title(lab[j].replace('\n', ' '), fontsize=7)
    if j == 0: tag(ax, 'a')
ax = fig.add_subplot(gs[1, :]); tag(ax, 'b'); w = .26
for i, t in enumerate(['DM', 'OS', 'LR']):
    d = D[D.task == t].set_index('input').loc[order]; x = np.arange(len(order)) + (i - 1) * w
    ax.bar(x, d.auc, w, color=C[t], label=t); ax.errorbar(x, d.auc, yerr=[d.auc - d.lo, d.hi - d.auc], fmt='none', ecolor='k', lw=.6, capsize=1.5)
ax.axhline(.5, color='grey', ls='--', lw=.7); ax.set_xticks(range(len(order))); ax.set_xticklabels(lab); ax.set_ylim(0, 1.1)
ax.set_ylabel('External AUC (HN1)'); ax.legend(ncol=3, frameon=False, loc='upper center', title=None)
plt.savefig(O / 'EditsStrip.png', dpi=300, bbox_inches='tight'); plt.close()

# ---------------- Figure 3: centre audit and size-outcome ----------------
Image.open(W / 'fig_audit_or.png').save(O / 'Fig3_src.png')
G = pd.read_csv(W / 'geometry.csv', index_col=0); TT = T.loc[T.index.intersection(G.index)]; GG = G.loc[TT.index]
import statsmodels.api as sm
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={'width_ratios': [1, 1.1], 'wspace': .55})
sep = [(GG.vol_nodal[TT.centre == c] > 0).mean() for c in cent]; npos2 = [(1 - TT.clin_n_n0[TT.centre == c]).mean() for c in cent]
x = np.arange(5); ax[0].bar(x - .2, npos2, .4, color='#999', label='Node-positive (N1–N3)'); ax[0].bar(x + .2, sep, .4, color='#1f5fa8', label='Separate nodal GTV')
ax[0].set_xticks(x); ax[0].set_xticklabels(cent); ax[0].set_ylabel('Share of patients'); ax[0].set_ylim(0, 1.2); ax[0].legend(frameon=False, ncol=1, loc='upper left', fontsize=7); tag(ax[0], 'a')
TT = TT.assign(lw=np.log2(GG.vol_whole)); rows = []
for t in ['DM', 'OS', 'LR']:
    for name, cs in [('HGJ+CHUS', ['HGJ', 'CHUS']), ('HMR+CHUM', ['HMR', 'CHUM']), ('HN1', ['HN1'])]:
        d = TT[TT.centre.isin(cs) & TT[f'{t}_incl']]; m = sm.Logit(d[f'{t}_label'], sm.add_constant(d[['lw']])).fit(disp=0)
        rows.append((t, name, np.exp(m.params.lw), *np.exp(m.conf_int().loc['lw'])))
for y, (t, name, o, lo, hi) in enumerate(rows):
    ax[1].errorbar(o, -y, xerr=[[o - lo], [hi - o]], fmt='o', ms=3.5, color=C[t], capsize=2, lw=.8)
ax[1].axvline(1, color='grey', ls='--', lw=.7); ax[1].set_xscale('log'); ax[1].set_xlim(.4, 20)
ax[1].set_yticks([-y for y in range(len(rows))]); ax[1].set_yticklabels([f'{t}  {n}' for t, n, *_ in rows], fontsize=7)
ax[1].set_xlabel('Odds ratio per doubling\nof whole-disease volume'); ax[1].set_xticks([.5, 1, 2, 5, 10]); ax[1].set_xticklabels(['0.5', '1', '2', '5', '10']); tag(ax[1], 'b')
plt.savefig(O / 'Fig4.png', dpi=300, bbox_inches='tight'); plt.close()

# ---------------- Figure 4: learned representations + occlusion ----------------
R = pd.read_csv(W / 'results.csv'); R = R[(R.design == 'cv') & (R.loss == 'bce')]
MU = pd.read_csv(W / 'final_multiplicity.csv'); MU = MU[(MU.design == 'cv') & (MU.loss == 'bce')]
mods = [('base_vwhole', 'Whole-disease volume'), ('base_clin', 'Clinical'), ('base_clin_vwhole', 'Clinical + volume'),
        ('m2_masked', '2D primary (Mateus-type)'), ('c_sil2d', '2D primary silhouette'), ('c_shuf2d', '2D texture-shuffled'), ('c_norm2d', '2D size-normalised'),
        ('m2u_masked', '2D all GTVs'), ('c_sil2du', '2D all-GTV silhouette'),
        ('m5_prim_mask', '3D primary'), ('m5_prim_ctx', '3D primary + context'), ('m6_whole_mask', '3D all GTVs'), ('m6_whole_ctx', '3D all GTVs + context'),
        ('c_mask3d', '3D masks only'), ('c_shuf3d', '3D texture-shuffled'), ('c_norm3d', '3D size-normalised'), ('mil', 'Attention MIL'),
        ('fm_ctfm_whole_glob', 'CT-FM probe'), ('fm_dino_masked', 'DINOv2 probe')]
M = np.full((len(mods), 3), np.nan); S = np.full(M.shape, '', dtype=object)
for i, (m, _) in enumerate(mods):
    for j, t in enumerate(['DM', 'OS', 'LR']):
        r = R[(R.model == m) & (R.task == t)]
        if len(r):
            M[i, j] = r.auc_ens.iloc[0]
            q = MU[(MU.model == m) & (MU.task == t)]
            if m != 'base_vwhole' and r.p_add.iloc[0] < .05 and r.b_add.iloc[0] > 0:
                S[i, j] = '†' if (len(q) and q.p_bh.iloc[0] < .05) else '*'
fig = plt.figure(figsize=(7.2, 5.0)); gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.25], wspace=.75)
ax = fig.add_subplot(gs[0]); im = ax.imshow(M, cmap='RdBu_r', vmin=.3, vmax=.9, aspect='auto'); tag(ax, 'a')
for i in range(len(mods)):
    for j in range(3):
        ax.text(j, i, f'{M[i, j]:.2f}{S[i, j]}', ha='center', va='center', fontsize=6.5, color='w' if abs(M[i, j] - .6) > .22 else 'k')
ax.set_xticks(range(3)); ax.set_xticklabels(['DM', 'OS', 'LR']); ax.xaxis.tick_top(); ax.set_yticks(range(len(mods))); ax.set_yticklabels([n for _, n in mods], fontsize=7)
cb = plt.colorbar(im, ax=ax, fraction=.05, pad=.03); cb.set_label('External AUC (HN1)', fontsize=7); cb.ax.tick_params(labelsize=6.5)
ax = fig.add_subplot(gs[1]); tag(ax, 'b')
Oc = pd.read_csv(W / 'occlusion3d.csv'); ords = ['intact', 'no_nodes', 'no_primary', 'masks_only', 'ct_only']
labs = ['Intact', 'No\nnodes', 'No\nprimary', 'Masks\nonly', 'CT\nonly']; w = .26
for i, t in enumerate(['DM', 'OS', 'LR']):
    d = Oc[Oc.task == t].set_index('input').loc[ords]; x = np.arange(5) + (i - 1) * w
    ax.bar(x, d.auc_ens, w, color=C[t], label=t); ax.errorbar(x, d.auc_ens, yerr=[d.auc_ens - d.lo, d.hi - d.auc_ens], fmt='none', ecolor='k', lw=.6, capsize=1.5)
ax.axhline(.5, color='grey', ls='--', lw=.7); ax.set_xticks(range(5)); ax.set_xticklabels(labs, fontsize=7); ax.set_ylim(0, 1.1)
ax.set_ylabel('External AUC (HN1)'); ax.legend(ncol=3, frameon=False, loc='upper center', fontsize=7)
plt.savefig(O / 'Fig5.png', dpi=300, bbox_inches='tight'); plt.close()

# ---------------- Figure 5: disease extent ----------------
G2 = pd.read_csv(W / 'geometry2.csv', index_col=0); TT = T.loc[T.index.intersection(G2.index)]; fe = G2.loc[TT.index, 'feret']
dev = TT.index[TT.dataset == 'HNPET']; te = TT.index[TT.dataset == 'MAASTRO']; cuts = np.percentile(fe[dev], [33.3, 66.7])
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw={'wspace': .42})
for a, (lab_, ids_), tg in zip(ax[:2], [('Canada (development)', dev), ('HN1 (external)', te)], 'ab'):
    d = pd.DataFrame({'t': TT.loc[ids_, 'DM_time'], 'e': TT.loc[ids_, 'DM_event'], 'g': np.digitize(fe[ids_], cuts)}).dropna()
    for g, c in zip(range(3), ['#2b7a2b', '#d08c1a', '#a02020']):
        x = d[d.g == g]; KaplanMeierFitter().fit(x.t, x.e, label=f'{["<74", "74–104", ">104"][g]} mm ({int(x.e.sum())}/{len(x)})').plot_survival_function(ax=a, ci_show=False, color=c, lw=1.2)
    p = multivariate_logrank_test(d.t, d.g, d.e).p_value
    a.set_title(f'{lab_}\nlog-rank P = {p:.1g}', fontsize=7.5); a.set_xlim(0, 60); a.set_ylim(.5, 1.01); a.set_xlabel('Months'); a.legend(fontsize=6, frameon=False, loc='lower left')
    a.set_ylabel('Freedom from DM' if tg == 'a' else ''); tag(a, tg)
L = pd.read_csv(W / 'final_loco_extent.csv'); a = ax[2]; tag(a, 'c')
cs = ['HGJ', 'CHUS', 'HMR', 'CHUM', 'HN1']
for k, (mname, col) in enumerate([('N stage', '#999'), ('whole volume', '#1f5fa8'), ('Feret extent', '#a02020')]):
    v = [L[(L.held_out == c) & (L.model == mname)].cindex.iloc[0] for c in cs]
    a.plot(np.arange(5) + (k - 1) * .2, v, 'o', ms=4, color=col, label=mname.replace('Feret extent', 'Extent').capitalize())
a.set_xticks(range(5)); a.set_xticklabels(cs, fontsize=7); a.set_ylabel('Held-out C-index (DM)'); a.set_ylim(.5, .95); a.axhline(.5, color='grey', lw=.6)
a.legend(fontsize=6.5, frameon=False, loc='upper left'); a.set_title('Leave-one-centre-out', fontsize=7.5)
plt.savefig(O / 'SuppFig2.png', dpi=300, bbox_inches='tight'); plt.close()
print('ms figures done', ex_c, ex_h)
