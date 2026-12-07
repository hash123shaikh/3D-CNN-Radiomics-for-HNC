"""Figure 1 of the method paper: architecture of the whole-disease 3D CNN, CT foundation-model branch, clinical
branch and late fusion. Drawn with matplotlib (isometric feature-map cuboids) on a real HN1 CT slice."""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch, FancyArrowPatch, Rectangle
from scipy import ndimage
from train import W

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7})
INK = '#222222'; BLUE = '#2f6db3'; BLUE_L = '#cfe0f3'; GREEN = '#2e8b57'; GREEN_L = '#d5eedf'; ORANGE = '#c46a1b'; ORANGE_L = '#f7e1cc'
GREY_L = '#ececec'; RED = '#d62728'; NODE = '#1f9be0'


def shade(c, f):
    c = np.array(matplotlib.colors.to_rgb(c)); return tuple(np.clip(c * f, 0, 1))


def cuboid(ax, x, y, w, h, d, color, label_top=None, label_bot=None, lw=.6):
    """Front face lower-left at (x, y), width w, height h, isometric depth d (drawn up-right)."""
    dx, dy = d * .55, d * .45
    front = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    top = [(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)]
    side = [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)]
    for poly, f in [(side, .78), (top, 1.12), (front, .95)]:
        ax.add_patch(Polygon(poly, closed=True, fc=shade(color, f), ec=INK, lw=lw, joinstyle='round'))
    if label_top: ax.text(x + (w + dx) / 2, y + h + dy + .06, label_top, ha='center', va='bottom', fontsize=6.3, color=INK)
    if label_bot: ax.text(x + w / 2 + dx / 2, y - .07, label_bot, ha='center', va='top', fontsize=5.8, color='#444', linespacing=1.1)
    return (x + w + dx, y + (h + dy) / 2)


def arrow(ax, a, b, color=INK, lw=.9, ls='-', cs='arc3'):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=7, lw=lw, color=color, ls=ls, connectionstyle=cs, shrinkA=1, shrinkB=1))


def box(ax, x, y, w, h, text, fc, ec, fs=6.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.06', fc=fc, ec=ec, lw=.8))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=INK, fontweight='bold' if bold else 'normal', linespacing=1.15)


def vector(ax, x, y, n, h, color, label=None):
    """Column of n small cells (a feature vector)."""
    c = h / n
    for i in range(n):
        ax.add_patch(Rectangle((x, y + i * c), .1, c, fc=shade(color, 1.0 - .25 * (i % 2)), ec=INK, lw=.35))
    if label: ax.text(x + .05, y + h + .05, label, ha='center', va='bottom', fontsize=6)
    return (x + .1, y + h / 2)


fig = plt.figure(figsize=(7.2, 4.6)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 14.4); ax.set_ylim(0, 9.2); ax.axis('off')

# ---------------------------------------------------------------- input: real CT with contours
v = np.load(W / 'vol' / 'HN1519.npz'); ct, lab = v['ct'], v['lab']
z = int((lab > 0).reshape(lab.shape[0], -1).sum(1).argmax())
img = np.clip((ct[z].astype(float) + 160) / 400, 0, 1)
iax = fig.add_axes([0.012, 0.50, 0.155, 0.30]); iax.imshow(img, cmap='gray', origin='upper')
for lv, col in [(1, RED), (2, NODE)]:
    m = lab[z] == lv
    if m.any(): iax.contour(m, levels=[.5], colors=[col], linewidths=.9)
iax.set_xticks([]); iax.set_yticks([])
for sp in iax.spines.values(): sp.set_color('#888'); sp.set_linewidth(.6)
ax.text(1.25, 8.1, 'Planning CT +\nRT contours', ha='center', fontsize=6.6, fontweight='bold')
ax.text(1.25, 4.42, 'primary GTV', color=RED, ha='center', fontsize=6.2); ax.text(1.25, 4.15, 'nodal GTV', color=NODE, ha='center', fontsize=6.2)

# ---------------------------------------------------------------- 3D CNN branch (top)
ax.text(2.7, 8.85, 'a  Whole-disease 3D CNN (trained from scratch)', fontsize=7.6, fontweight='bold', color=BLUE)
# input tensor: three stacked channels
for k, (nm, col) in enumerate([('nodal mask', NODE), ('primary mask', RED), ('CT (−50…300 HU)', '#9a9a9a')]):
    cuboid(ax, 2.75 + k * .14, 5.75 - k * .12, 1.05, 1.05, 1.05, col, lw=.5)
ax.text(3.6, 7.62, '96³ × 3\n(2 mm, 192 mm FOV)', ha='center', fontsize=6, linespacing=1.1)
ax.text(3.5, 5.3, 'CT · primary · nodal', ha='center', fontsize=5.8, color='#444')
arrow(ax, (2.65, 6.25), (2.78, 6.25)) if False else None
specs = [(4.95, 1.25, .30, '16 @ 48³'), (6.05, .95, .55, '32 @ 24³'), (7.0, .70, .62, '32 @ 12³'), (7.85, .48, .95, '64 @ 6³')]
prev = (4.35, 6.3)
for i, (x, s, d, lbl) in enumerate(specs):
    y = 6.3 - s / 2
    arrow(ax, prev, (x - .02, 6.3), color=BLUE)
    prev = cuboid(ax, x, y, d * .55, s, s * .9, BLUE_L if i % 2 == 0 else '#b9d2ee', label_top=lbl,
                  label_bot=f'block {i + 1}' if i else 'block 1')
ax.text(6.55, 5.05, 'each block: Conv 3×3×3 → BatchNorm → LeakyReLU → MaxPool 2³', ha='center', fontsize=5.9, color='#333')
arrow(ax, prev, (9.25, 6.3), color=BLUE)
p = vector(ax, 9.3, 5.75, 8, 1.1, BLUE_L, 'GAP\n64'); arrow(ax, p, (9.72, 6.3), color=BLUE)
p = vector(ax, 9.75, 5.95, 5, .7, BLUE_L, 'FC\n32'); arrow(ax, p, (10.2, 6.3), color=BLUE)
box(ax, 10.22, 6.02, .78, .56, 'CNN\nscore', BLUE_L, BLUE, fs=6.3, bold=True)
ax.text(10.4, 5.45, '5 CV-fold models', ha='center', fontsize=5.4, color='#444', linespacing=1.1)

# ---------------------------------------------------------------- CT-FM branch (middle)
ax.text(2.7, 4.75, 'b  CT foundation model (frozen)', fontsize=7.6, fontweight='bold', color=GREEN)
cuboid(ax, 2.95, 3.05, .95, .95, .95, '#bdbdbd', label_top='160³ CT, 1 mm', lw=.5)
arrow(ax, (4.45, 3.55), (4.9, 3.55), color=GREEN)
enc = [(4.95, 2.85), (6.95, 3.2), (6.95, 3.9), (4.95, 4.25)]
ax.add_patch(Polygon(enc, closed=True, fc=GREEN_L, ec=GREEN, lw=.9))
ax.text(5.95, 3.55, 'CT-FM encoder\n(SegResNet,\nself-supervised,\nfrozen)', ha='center', va='center', fontsize=5.6, linespacing=1.15)
arrow(ax, (6.97, 3.55), (7.4, 3.55), color=GREEN)
p = vector(ax, 7.45, 2.95, 10, 1.2, GREEN_L, 'GAP\n512'); arrow(ax, p, (8.05, 3.55), color=GREEN)
box(ax, 8.08, 3.22, .95, .66, 'PCA\n(train only)', GREEN_L, GREEN, fs=5.6)
arrow(ax, (9.05, 3.55), (9.45, 3.55), color=GREEN)
p = vector(ax, 9.5, 3.2, 8, .7, GREEN_L, '8'); arrow(ax, p, (10.2, 3.55), color=GREEN)
box(ax, 10.17, 3.27, .88, .56, 'FM\nfeatures', GREEN_L, GREEN, fs=5.9, bold=True)

# ---------------------------------------------------------------- clinical branch (bottom)
ax.text(2.7, 2.1, 'c  Clinical variables', fontsize=7.6, fontweight='bold', color=ORANGE)
items = ['age', 'sex', 'T', 'N', 'HPV', 'subsite', 'chemo']
for i, t in enumerate(items):
    box(ax, 2.75 + i * 1.03, .95, .95, .5, t, ORANGE_L, ORANGE, fs=5.9)
arrow(ax, (9.95, 1.2), (10.2, 1.2), color=ORANGE)
box(ax, 10.22, .92, .78, .56, 'clinical\n(16)', ORANGE_L, ORANGE, fs=6.3, bold=True)

# ---------------------------------------------------------------- fusion and outputs
for yy, col in [(6.3, BLUE), (3.55, GREEN), (1.2, ORANGE)]:
    arrow(ax, (11.02, yy), (11.55, 3.75), color=col, cs='arc3,rad=0')
box(ax, 11.55, 3.0, 1.42, 1.5, 'Late fusion\n\nL2 logistic\nregression\n(C by inner CV)', '#f3f3f3', INK, fs=5.9, bold=False)
arrow(ax, (12.99, 3.75), (13.15, 3.75))
for i, (t, s) in enumerate([('Distant\nmetastasis', '2 y'), ('Locoregional\nrecurrence', '2 y'), ('Overall\nsurvival', '4 y')]):
    box(ax, 13.18, 4.9 - i * 1.15, 1.12, .82, f'{t}\n({s})', 'white', INK, fs=5.9)
ax.text(13.74, 5.9, 'Risk', ha='center', fontsize=7, fontweight='bold')
ax.add_patch(Rectangle((0.15, .2), 14.1, .42, fc='#f8f8f8', ec='#bbb', lw=.5))
ax.text(7.2, .41, 'Development: Head-Neck-PET-CT, 4 Canadian centres (n = 294), 5-fold cross-validation   ·   '
        'External test: HN1, MAASTRO (n = 137), used once', ha='center', va='center', fontsize=6.2)
# link CT to branches
arrow(ax, (2.3, 6.3), (2.72, 6.3), color='#666'); arrow(ax, (1.25, 4.05), (2.9, 3.55), color='#666', cs='arc3,rad=0.15')
plt.savefig(W / 'ms' / 'P2_Fig1_architecture.png', dpi=300, bbox_inches='tight'); plt.close()
print('architecture done')
