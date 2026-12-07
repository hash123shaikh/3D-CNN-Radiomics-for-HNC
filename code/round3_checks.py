"""
Checks added in revision 3.
  1. Paired bootstrap difference between the 3D whole-disease CNN and the published network on matched input
     (HN1 slices of the primary tumour rebuilt with the released preprocessing code, dilation 1).
  2. Seed-to-seed and fold-to-fold variability of the 3D CNN's external AUC (each seed's five-fold ensemble, and each
     fold's three-seed ensemble, scored exactly as in fusion_model.cnn_feature).
  3. Crop truncation: share of patients whose whole-disease mask touches the border of the 96^3 (192 mm) crop, and the
     share of whole-disease volume outside it.
  4. 3D CNN external AUC in HN1 patients with and without a separately contoured nodal GTV (descriptive).
  python round3_checks.py -> ../work/r3_*.csv
"""
import json
import numpy as np, pandas as pd
from evaluate import fauc, bauc
from train import W
import rebuild_faithful as RF
from revision_checks_lib import released

rng = np.random.default_rng(31)
T = pd.read_csv(W / 'table.csv', index_col=0)
S = pd.read_csv(W / 'fusion_scores.csv', index_col=0)
te = list(S.index)

# 1. matched-input contrast
rows = []
for t in ['DM', 'LR', 'OS']:
    inc = [p for p in te if T.at[p, f'{t}_incl'] and released(p) is not None]
    y = T.loc[inc, f'{t}_label'].values
    a = RF.score([RF.build_faithful(p, 'primary', 1) for p in inc], t)
    b = S.loc[inc, f'{t}|3D CNN'].values
    bi = rng.integers(0, len(y), (4000, len(y))); A, oka = bauc(y, a, bi); B, okb = bauc(y, b, bi); d = (B - A)[oka & okb]
    rows.append(dict(task=t, auc_matched_published=fauc(y, a), auc_3d=fauc(y, b), d=fauc(y, b) - fauc(y, a),
                     lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), p=2 * min((d <= 0).mean(), (d >= 0).mean()), n=len(y), events=int(y.sum())))
M = pd.DataFrame(rows); M.to_csv(W / 'r3_matched_contrast.csv', index=False); print(M.round(3).to_string(index=False))

# 2. seed and fold variability
rows = []
for t in ['DM', 'LR', 'OS']:
    inc = [p for p in te if T.at[p, f'{t}_incl']]; y = T.loc[inc, f'{t}_label'].values
    Z = {}
    for k in range(1, 6):
        for s in (1, 2, 3):
            P = pd.read_csv(W / 'preds' / f'm6_whole_ctx__{t}__cv{k}__s{s}__bce__last.csv', index_col=0)
            Z[k, s] = P
    for s in (1, 2, 3):
        f = np.mean([((Z[k, s].score[inc]) - Z[k, s].score[Z[k, s].part == 'val'].mean()) / Z[k, s].score[Z[k, s].part == 'val'].std() for k in range(1, 6)], 0)
        rows.append(dict(task=t, unit=f'seed {s}', auc=fauc(y, f)))
    for k in range(1, 6):
        P = pd.concat([Z[k, s].score for s in (1, 2, 3)], axis=1).mean(1); va = Z[k, 1].part == 'val'
        rows.append(dict(task=t, unit=f'fold {k}', auc=fauc(y, ((P[inc] - P[va].mean()) / P[va].std()).values)))
V = pd.DataFrame(rows); V.to_csv(W / 'r3_seed_fold.csv', index=False)
print(V.assign(kind=V.unit.str[:4]).groupby(['task', 'kind']).auc.agg(['min', 'max', 'mean', 'std']).round(3))

# 3. crop truncation
ids = json.load(open(W / 'inputs' / 'ids.json')); A = np.load(W / 'inputs' / 'm6_whole_ctx.npy', mmap_mode='r')
rows = []
for i, p in enumerate(ids):
    m = np.asarray(A[i, 1:], dtype=np.float32).max(0) > .5
    border = m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any() or m[:, :, 0].any() or m[:, :, -1].any()
    rows.append(dict(patient=p, cohort='HN1' if p.startswith('HN1') else 'Canada', touches_border=bool(border), crop_ml=m.sum() * 8 / 1000))
C = pd.DataFrame(rows).set_index('patient')


C.to_csv(W / 'r3_crop.csv'); print(C.groupby('cohort').touches_border.agg(['sum', 'count', 'mean']).round(3))

# 4. nodal-contour subgroup in HN1

rows = []
hasn = {p: bool((np.asarray(A[i, 2]) > .5).any()) for i, p in enumerate(ids)}
for t in ['DM', 'LR', 'OS']:
    for g in (True, False):
        inc = [p for p in te if T.at[p, f'{t}_incl'] and hasn.get(p) == g]; y = T.loc[inc, f'{t}_label'].values
        rows.append(dict(task=t, separate_nodal_gtv=g, n=len(y), events=int(y.sum()),
                         auc_3d=fauc(y, S.loc[inc, f'{t}|3D CNN'].values) if 0 < y.sum() < len(y) else np.nan,
                         auc_clinvol=fauc(y, S.loc[inc, f'{t}|Clinical + volume'].values) if 0 < y.sum() < len(y) else np.nan))
N = pd.DataFrame(rows); N.to_csv(W / 'r3_nodal_subgroup.csv', index=False); print(N.round(3).to_string(index=False))
print('dev with nodal mask', np.mean([hasn[p] for p in ids if not p.startswith('HN1')]).round(3))
