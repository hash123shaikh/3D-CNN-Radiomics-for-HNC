"""
Figure of the LaTeX manuscript: planning CT with the primary and nodal GTVs of one development (training) patient and one
HN1 (test) patient, next to the image the published single-slice network was given for that patient.
  python fig_ct_cases.py -> ../manuscript/latex/figures/fig_ct_cases.pdf (+ .png)
"""
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import ndimage
from revision_checks_lib import released

W = Path(__file__).resolve().parents[1] / 'work'
OUT = Path(__file__).resolve().parents[1] / 'manuscript' / 'latex' / 'figures'; OUT.mkdir(parents=True, exist_ok=True)
RED, BLUE = '#d62728', '#1f77ff'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5})

CASES = [('HMR-004', 'Development cohort (training)', 'Published network input:\nprimary tumour only'),
         ('HN1519', 'HN1 cohort (external test)', 'Published network input:\nprimary + nodal tumour')]


def window(x, lo=-160, hi=240): return np.clip((x.astype(float) - lo) / (hi - lo), 0, 1)


def box(m, half, shape):         # fixed field of view (2*half mm at 1 mm voxels) centred on the disease
    c = np.round(ndimage.center_of_mass(m)).astype(int)
    return [slice(max(0, ci - half), min(s, ci + half)) for ci, s in zip(c, shape)]


def contours(ax, lab):
    for lv, col in [(1, RED), (2, BLUE)]:
        m = lab == lv
        if m.any(): ax.contour(m, levels=[.5], colors=[col], linewidths=1.0)


fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.9), gridspec_kw=dict(wspace=.06, hspace=.16))
for r, (p, title, rel_title) in enumerate(CASES):
    v = np.load(W / 'vol' / f'{p}.npz'); ct, lab = v['ct'], v['lab']
    z = int((lab > 0).reshape(lab.shape[0], -1).sum(1).argmax())
    sl = box(lab[z] > 0, 70, lab[z].shape)
    a = axs[r, 0]; a.imshow(window(ct[z][tuple(sl)]), cmap='gray'); contours(a, lab[z][tuple(sl)])
    y = int(ndimage.center_of_mass(lab > 0)[1])
    cor, cl = ct[:, y, :], lab[:, y, :]
    sl2 = box(cl > 0, 70, cl.shape)
    a = axs[r, 1]; a.imshow(window(cor[tuple(sl2)])[::-1], cmap='gray', aspect='equal'); contours(a, cl[tuple(sl2)][::-1])
    a = axs[r, 2]; a.imshow(released(p), cmap='gray')
    axs[r, 0].text(-.08, .5, title, transform=axs[r, 0].transAxes, rotation=90, ha='right', va='center', fontsize=8, fontweight='bold')
    axs[r, 2].set_title(rel_title, fontsize=7.5, pad=3)
    for a in axs[r]: a.set_xticks([]); a.set_yticks([])
axs[0, 0].set_title('Axial planning CT', fontsize=7.5, pad=3); axs[0, 1].set_title('Coronal planning CT', fontsize=7.5, pad=3)
for a, l in zip(axs.ravel(), 'abcdef'): a.text(.0, 1.02, l, transform=a.transAxes, fontsize=10, fontweight='bold', ha='left', va='bottom')
fig.legend(handles=[plt.Line2D([], [], color=RED, lw=1.5, label='Primary GTV'), plt.Line2D([], [], color=BLUE, lw=1.5, label='Nodal GTV')],
           loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(.37, .04))
fig.savefig(OUT / 'fig_ct_cases.pdf', bbox_inches='tight'); fig.savefig(OUT / 'fig_ct_cases.png', dpi=300, bbox_inches='tight')
print('saved', OUT)
