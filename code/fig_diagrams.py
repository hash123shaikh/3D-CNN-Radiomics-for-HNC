"""
Two schematic diagrams for the manuscript.
  Fig. 1  Study overview: data, image preparation, audit, models and evaluation  -> ../work/ms/P2_overview.png
  Fig. 2  The combined model: 3D CNN, frozen CT-FM and clinical variables      -> ../work/ms/P2_model.png
  python fig_diagrams.py
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parent.parent / 'work' / 'ms'
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7.5})

BG = '#F3F6FA'                     # page panel
C = {  # fill, edge, title colour per stage
    'data':  ('#DCEAF7', '#2E5C8A'),
    'prep':  ('#E3F0EF', '#2F7A73'),
    'audit': ('#FCEBD5', '#B5651D'),
    'model': ('#E2F2E6', '#2E7D4F'),
    'eval':  ('#ECE4F5', '#5B3F8C'),
    'grey':  ('#FFFFFF', '#7A8796'),
}
INK = '#1D2733'


def box(ax, x, y, w, h, kind, title=None, body=None, tsize=8, bsize=7, r=0.012, lw=1.0):
    f, e = C[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=f, ec=e, lw=lw, zorder=2))
    if title and body:
        ax.text(x + w / 2, y + h - 0.012, title, ha='center', va='top', fontsize=tsize, fontweight='bold', color=e, zorder=3)
        ax.text(x + w / 2, y + (h - 0.03) / 2, body, ha='center', va='center', fontsize=bsize, color=INK, zorder=3, linespacing=1.35)
    elif title:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center', fontsize=tsize, fontweight='bold', color=e, zorder=3, linespacing=1.3)


def arrow(ax, p, q, color='#5A6878', lw=1.2, style='-|>', ms=9, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, zorder=1,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0))


def header(ax, x, w, y, n, text, kind):
    e = C[kind][1]
    ax.add_patch(FancyBboxPatch((x, y), w, 0.05, boxstyle='round,pad=0,rounding_size=0.012', fc=e, ec=e, zorder=2))
    ax.text(x + w / 2, y + 0.025, f'{n}  {text}', ha='center', va='center', fontsize=8.5, fontweight='bold', color='white', zorder=3)


def canvas(w_in, h_in, aspect):
    fig = plt.figure(figsize=(w_in, h_in), dpi=300, facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, aspect); ax.axis('off')
    ax.add_patch(FancyBboxPatch((0.008, 0.008), 0.984, aspect - 0.016, boxstyle='round,pad=0,rounding_size=0.015',
                                fc=BG, ec='#C9D3DF', lw=0.8, zorder=0))
    return fig, ax


# ------------------------------------------------------------------------------------------------ Fig. 1 overview
def overview():
    A = 0.62
    fig, ax = canvas(7.0, 7.0 * A, A)
    cols = [(0.025, 0.215), (0.268, 0.215), (0.511, 0.215), (0.754, 0.221)]
    top = A - 0.085
    for (x, w), (n, t, k) in zip(cols, [(1, 'Data', 'data'), (2, 'Image preparation', 'prep'), (3, 'Models', 'model'), (4, 'Evaluation', 'eval')]):
        header(ax, x, w, top, n, t, k)

    # 1 data
    x, w = cols[0]
    box(ax, x, 0.36, w, 0.14, 'data', 'Development cohort', 'Head-Neck-PET-CT\n294 patients\n4 Canadian centres')
    box(ax, x, 0.20, w, 0.14, 'data', 'External test cohort', 'HN1 (the Netherlands)\n137 patients\nnot used for fitting')
    box(ax, x, 0.035, w, 0.145, 'grey', 'Endpoints', 'Distant metastasis, 2 y\nLocoregional recurrence, 2 y\nOverall survival, 4 y')

    # 2 preparation
    x, w = cols[1]
    box(ax, x, 0.36, w, 0.14, 'prep', 'Planning CT and contours', 'Radiotherapy CT with\ngross tumour volumes (GTVs)')
    box(ax, x, 0.20, w, 0.14, 'prep', 'Resampling and masks', 'CT resampled to 1 mm\nPrimary GTV mask\nNodal GTV mask')
    box(ax, x, 0.035, w, 0.145, 'audit', 'Audit of published inputs', 'Do the released test images\nmatch the training images?\n(volumes, Dice, node erasure)')
    arrow(ax, (x + w / 2, 0.36), (x + w / 2, 0.34))

    # 3 models
    x, w = cols[2]
    names = [('Published 2D CNN', 'single slice, released weights'), ('3D CNN', 'whole tumour, trained here'),
             ('CT foundation model', 'frozen CT-FM features'), ('Clinical model', 'clinical variables + volume'),
             ('Combined model', '3D CNN + CT-FM + clinical')]
    ys = [0.415, 0.325, 0.235, 0.145, 0.035]
    for (t, b), yy in zip(names, ys):
        kind = 'grey' if t.startswith('Published') else 'model'
        box(ax, x, yy, w, 0.08 if yy > 0.04 else 0.09, kind, t, b, tsize=7.8, bsize=6.8)
    ax.text(x + w / 2, 0.0175, 'plus ablations and simple baselines', ha='center', va='center', fontsize=6.6, style='italic', color='#4A5868')

    # 4 evaluation
    x, w = cols[3]
    box(ax, x, 0.36, w, 0.14, 'eval', 'Internal validation', 'Five-fold cross-validation\nin the development cohort')
    box(ax, x, 0.20, w, 0.14, 'eval', 'External validation', 'Fit on all development\npatients, test on HN1')
    box(ax, x, 0.035, w, 0.145, 'eval', 'Measures', 'AUC with bootstrap CI\nCalibration, decision curves\nAblations and occlusion')

    # arrows between columns
    for i in range(3):
        x0 = cols[i][0] + cols[i][1]; x1 = cols[i + 1][0]
        for yy in (0.43, 0.27):
            arrow(ax, (x0 + 0.004, yy), (x1 - 0.004, yy))
    arrow(ax, (cols[2][0] + cols[2][1] + 0.004, 0.08), (cols[3][0] - 0.004, 0.08))
    fig.savefig(OUT / 'P2_overview.png', dpi=300, facecolor='white'); plt.close(fig)


# ------------------------------------------------------------------------------------------------ Fig. 2 model
def tumour_icon(ax, x, y, s):
    """Schematic axial CT with primary (red) and nodal (blue) GTV."""
    from matplotlib.patches import Ellipse, Circle
    ax.add_patch(Ellipse((x, y), s * 1.0, s * 0.82, fc='#3A3F46', ec='#20242A', lw=0.6, zorder=3))
    ax.add_patch(Ellipse((x, y - 0.002), s * 0.78, s * 0.62, fc='#6C737C', ec='none', zorder=3))
    ax.add_patch(Circle((x + 0.0, y + s * 0.12), s * 0.07, fc='#2A2E33', ec='none', zorder=4))       # airway
    ax.add_patch(Ellipse((x - s * 0.12, y + s * 0.02), s * 0.2, s * 0.15, fc='none', ec='#E0453A', lw=1.3, zorder=5))
    ax.add_patch(Circle((x + s * 0.24, y - s * 0.08), s * 0.07, fc='none', ec='#3C7DD9', lw=1.3, zorder=5))
    ax.add_patch(Circle((x + s * 0.27, y + s * 0.09), s * 0.05, fc='none', ec='#3C7DD9', lw=1.3, zorder=5))


def conv_stack(ax, x, y, h):
    """Shrinking feature maps of the 3D CNN."""
    xs = x
    for i, (hh, ww) in enumerate([(1.0, 0.016), (0.78, 0.018), (0.58, 0.02), (0.4, 0.024)]):
        for k in range(2):
            ax.add_patch(Rectangle((xs + k * 0.004, y - hh * h / 2 + k * 0.004), ww, hh * h, fc=['#7FC097', '#4E9E6C', '#2E7D4F', '#1F5C39'][i],
                                   ec='white', lw=0.4, zorder=3 + k))
        xs += ww + 0.012
    return xs


def model():
    A = 0.50
    fig, ax = canvas(7.0, 7.0 * A, A)
    ax.text(0.03, A - 0.04, 'Inputs', fontsize=8.5, fontweight='bold', color=INK, va='center')
    ax.text(0.30, A - 0.04, 'Feature extraction', fontsize=8.5, fontweight='bold', color=INK, va='center')
    ax.text(0.645, A - 0.04, 'Fusion', fontsize=8.5, fontweight='bold', color=INK, va='center')
    ax.text(0.83, A - 0.04, 'Output', fontsize=8.5, fontweight='bold', color=INK, va='center')

    rows = [0.355, 0.215, 0.075]; hh = 0.11
    # inputs
    box(ax, 0.03, rows[0] - hh / 2, 0.22, hh, 'prep')
    tumour_icon(ax, 0.075, rows[0], 0.07)
    ax.text(0.17, rows[0] + 0.022, 'CT + primary mask\n+ nodal mask', ha='center', va='center', fontsize=7, color=INK, fontweight='bold')
    ax.text(0.17, rows[0] - 0.03, '96³ voxels at 2 mm', ha='center', va='center', fontsize=6.6, color='#4A5868')
    box(ax, 0.03, rows[1] - hh / 2, 0.22, hh, 'prep')
    tumour_icon(ax, 0.075, rows[1], 0.07)
    ax.text(0.17, rows[1] + 0.012, 'CT around the\nwhole tumour', ha='center', va='center', fontsize=7, color=INK, fontweight='bold')
    ax.text(0.17, rows[1] - 0.035, '160³ voxels at 1 mm', ha='center', va='center', fontsize=6.6, color='#4A5868')
    box(ax, 0.03, rows[2] - hh / 2, 0.22, hh, 'data', 'Clinical record', 'age, sex, T and N category,\nHPV status, subsite,\nchemotherapy', tsize=7.5, bsize=6.6)

    # feature extraction
    box(ax, 0.30, rows[0] - hh / 2, 0.30, hh, 'model')
    xe = conv_stack(ax, 0.315, rows[0] - 0.005, 0.075)
    ax.text(xe + 0.005 + (0.585 - xe) / 2, rows[0] + 0.02, '3D CNN', ha='center', va='center', fontsize=8, fontweight='bold', color=C['model'][1])
    ax.text(xe + 0.005 + (0.585 - xe) / 2, rows[0] - 0.022, '4 conv blocks\n15 networks → score', ha='center', va='center', fontsize=6.6, color=INK)
    box(ax, 0.30, rows[1] - hh / 2, 0.30, hh, 'model', 'CT foundation model (frozen)', '512 image features\n→ 8 principal components', tsize=7.8, bsize=6.8)
    box(ax, 0.30, rows[2] - hh / 2, 0.30, hh, 'data', '16 coded variables', 'optional: whole-tumour volume', tsize=7.8, bsize=6.8)

    # fusion and output
    fx, fw = 0.645, 0.15
    box(ax, fx, rows[2] - hh / 2, fw, rows[0] - rows[2] + hh, 'eval', 'L2-regularised\nlogistic\nregression', tsize=8)
    ax.text(fx + fw / 2, rows[2] - 0.02, 'strength chosen by\ninner cross-validation', ha='center', va='center', fontsize=6.3, color='#4A5868')
    box(ax, 0.835, rows[2] - hh / 2, 0.14, rows[0] - rows[2] + hh, 'audit')
    ax.text(0.905, rows[1] + 0.07, 'Predicted\nrisk', ha='center', va='center', fontsize=8.5, fontweight='bold', color=C['audit'][1])
    for i, t in enumerate(['Distant\nmetastasis, 2 y', 'Locoregional\nrecurrence, 2 y', 'Overall\nsurvival, 4 y']):
        ax.text(0.905, rows[1] + 0.0 - i * 0.07, t, ha='center', va='center', fontsize=6.6, color=INK)

    for r in rows:
        arrow(ax, (0.252, r), (0.298, r)); arrow(ax, (0.602, r), (fx - 0.002, r))
    arrow(ax, (fx + fw + 0.002, rows[1]), (0.833, rows[1]))
    fig.savefig(OUT / 'P2_model.png', dpi=300, facecolor='white'); plt.close(fig)


def model_svg():
    """Fig. 2 as published: vector source fig2_architecture.svg (drafted with Gemini, edited by hand), rendered with cairosvg.
    Falls back to the matplotlib version from model() if cairosvg is not installed."""
    try:
        import cairosvg
    except ImportError:
        print('cairosvg not installed: keeping the matplotlib Fig. 2'); return
    src = Path(__file__).with_name('fig2_architecture.svg')
    cairosvg.svg2png(url=str(src), write_to=str(OUT / 'P2_model.png'), output_width=3600, background_color='white')


if __name__ == '__main__':
    overview(); model(); model_svg(); print('ok')
