"""Tables of the protocol v2 analysis, generated only from result files in work/v2 (or another folder, for tests)."""
from pathlib import Path
import pandas as pd

V2 = Path(__file__).resolve().parents[1] / 'work' / 'v2'
TASK = {'DM': 'Distant metastasis', 'LR': 'Locoregional recurrence', 'OS': 'Overall survival'}
NAME = {'clinvol': 'Clinical + volume', 'C1': 'Multi-task 3D CNN', 'C2': '3D ResNet-18', 'C3': 'Fine-tuned CT-FM',
        'C4': 'Radiomics', 'C5': 'Radiomics, ComBat-harmonised'}


def candidates(d=V2):
    """Main table: development AUC, HN1 AUC and the primary comparison (final model of each endpoint only)."""
    D = pd.read_csv(d / 'selection_dev.csv').set_index(['task', 'candidate']); P = pd.read_csv(d / 'final_primary.csv').set_index('task')
    S = pd.read_csv(d / 'final_secondary.csv').set_index(['task', 'model'])
    rows = [['Endpoint', 'Model', 'Internal AUC', 'External AUC (95% CI)', 'Difference vs clinical + volume (95% CI)', 'P (Holm)']]
    for t in TASK:
        for i, c in enumerate(NAME):
            s, p = S.loc[(t, c)], P.loc[t]; f = p.final == c
            rows.append([TASK[t] if i == 0 else '', NAME[c] + (' *' if f else ''), f'{D.loc[(t, c)].cv_auc:.2f}', f'{s.auc:.2f} ({s.lo:.2f}–{s.hi:.2f})',
                         f'{p.d_auc:+.2f} ({p.lo:+.2f} to {p.hi:+.2f})' if f else '–', f'{p.p:.3f} ({p.p_holm:.3f})' if f else '–'])
    return rows


def secondary(d=V2):
    """Supplement: C-index, calibration and Brier score in HN1."""
    S = pd.read_csv(d / 'final_secondary.csv')
    return [['Endpoint', 'Model', 'C-index', 'Calibration intercept', 'Calibration slope', 'Brier score', 'Events / n']] + \
           [[r.task, NAME[r.model] + (' *' if r.final else ''), f'{r.cindex:.2f}', f'{r.calib_intercept:.2f}', f'{r.calib_slope:.2f}', f'{r.brier:.3f}', f'{r.events} / {r.n}'] for r in S.itertuples()]


def loco(d=V2):
    """Supplement: leave-one-centre-out AUC in the development cohort, for information only."""
    D = pd.read_csv(d / 'selection_dev.csv'); D = D[D.candidate != 'clinvol']; f = lambda x: '–' if pd.isna(x) else f'{x:.2f}'
    return [['Endpoint', 'Model', 'Score evaluated', 'HGJ', 'CHUS', 'HMR', 'CHUM']] + \
           [[r.task, NAME[r.candidate], r.loco_of, *(f(getattr(r, f'loco{k}_auc')) for k in LOCO_ORDER)] for r in D.itertuples()]


LOCO_ORDER = (1, 2, 3, 4)          # checked against train.CENTRES by code/v2_figure.py


def settings():
    return [['Candidate', 'Fixed settings'],
            ['Multi-task 3D CNN', 'Network and 96³ input of the main 3D CNN; one shared encoder with three outputs (DM, LR, OS); sum of class-weighted binary cross-entropy over the endpoints for which a patient is evaluable; patients of the held-out fold excluded from all three outputs; AdamW, lr 10⁻³, weight decay 10⁻⁴; batch 16; 80 epochs'],
            ['3D ResNet-18', 'MONAI ResNet-18, random initialisation, same 96³ input; flips, rotation ±15° about each axis, scaling 0.85–1.15, translation ±8 voxels, CT intensity scale 0.9–1.1 and shift ±0.05, Gaussian noise SD 0.02; AdamW, lr 3×10⁻⁴, weight decay 10⁻², cosine schedule; batch 8; 80 epochs'],
            ['Fine-tuned CT-FM', 'CT-FM encoder, 128³ crop at 1 mm, HU −1,024 to 2,048 scaled to [0, 1]; last stage fine-tuned (lr 10⁻⁵), earlier stages frozen; global and whole-disease-mask average pooling (1,024 features), dropout 0.3, linear output (lr 10⁻³); flips, translation ±8 voxels; AdamW, weight decay 10⁻²; batch 4; 30 epochs'],
            ['Radiomics', 'PyRadiomics 3.0.1; primary and whole-disease GTV; original image and Laplacian of Gaussian (sigma 1 and 3 mm); shape, first-order, GLCM, GLRLM, GLSZM, GLDM and NGTDM features (586 per patient); bin width 25 HU; elastic-net logistic regression with the clinical variables and log volume, C ∈ {0.01, 0.03, 0.1, 0.3, 1} and L1 ratio ∈ {0.2, 0.5, 0.8} by inner 5-fold CV'],
            ['Radiomics, ComBat-harmonised', 'As above after parametric ComBat (neuroCombat 0.2.12) by centre, estimated on the features of all patients including HN1, without outcomes']]
