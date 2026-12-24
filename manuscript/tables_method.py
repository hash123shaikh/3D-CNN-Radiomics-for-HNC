"""Tables of the method paper, generated from the result files."""
from pathlib import Path
import numpy as np, pandas as pd

W = Path(__file__).resolve().parents[1] / 'work'


def pct(x): return f'{100 * x:.0f}'


def cohort_table():
    T = pd.read_csv(W / 'table.csv', index_col=0); G = pd.read_csv(W / 'geometry.csv', index_col=0)
    T = T.loc[T.index.intersection(G.index)]; G = G.loc[T.index]
    cs = ['HGJ', 'CHUS', 'HMR', 'CHUM', 'HN1']
    rows = [['Characteristic'] + cs]
    g = {c: T[T.centre == c] for c in cs}; gg = {c: G[T.centre == c] for c in cs}
    rows.append(['Patients, n'] + [str(len(g[c])) for c in cs])
    rows.append(['Age, median (years)'] + [f'{g[c].clin_age.median():.0f}' for c in cs])
    rows.append(['Male sex, %'] + [pct(g[c].clin_sex_male.mean()) for c in cs])
    rows.append(['Oropharynx, %'] + [pct(g[c].clin_subsite_oropharynx.mean()) for c in cs])
    rows.append(['Larynx, %'] + [pct(g[c].clin_subsite_larynx.mean()) for c in cs])
    rows.append(['HPV positive / negative / unknown, %'] + [f'{pct(g[c].clin_hpv_positive.mean())} / {pct(g[c].clin_hpv_negative.mean())} / {pct(g[c].clin_hpv_unknown.mean())}' for c in cs])
    rows.append(['T3–T4, %'] + [pct((g[c].clin_t_t3 + g[c].clin_t_t4).mean()) for c in cs])
    rows.append(['Node positive (N1–N3), %'] + [pct(1 - g[c].clin_n_n0.mean()) for c in cs])
    rows.append(['Separate nodal GTV contoured, %'] + [pct((gg[c].vol_nodal > 0).mean()) for c in cs])
    rows.append(['Concurrent chemotherapy, %'] + [pct(g[c].clin_concurrent_chemo.mean()) for c in cs])
    rows.append(['Whole-disease volume, median (cm³)'] + [f'{gg[c].vol_whole.median():.1f}' for c in cs])
    for t, lab in [('DM', 'Distant metastasis ≤2 y, events / evaluable'), ('LR', 'Locoregional recurrence ≤2 y, events / evaluable'),
                   ('OS', 'Death ≤4 y, events / evaluable')]:
        rows.append([lab] + [f'{int(g[c][g[c][f"{t}_incl"] == 1][f"{t}_label"].sum())} / {int((g[c][f"{t}_incl"] == 1).sum())}' for c in cs])
    return rows


ORDER = ['Published CNN (Mateus et al.)', 'Clinical', 'Clinical + volume', '2D CNN (retrained)', '2D CNN, all GTVs', '3D CNN, primary only',
         '3D CNN, masks only', '3D CNN',
         'CT-FM', '3D CNN + CT-FM', 'Clinical + 3D CNN', 'Proposed (3D CNN + CT-FM + clinical)', 'Proposed + volume']
NAME = {'Published CNN (Mateus et al.)': 'Published 2D CNN', 'Proposed (3D CNN + CT-FM + clinical)': 'Combined: 3D CNN + CT-FM + clinical',
        'Proposed + volume': 'Combined + whole-disease volume', '2D CNN (retrained)': '2D CNN, retrained (published design)',
        '3D CNN': '3D CNN, whole disease', '2D CNN, all GTVs': '2D CNN, retrained, all GTVs'}


def results():
    R = pd.read_csv(W / 'fusion_results.csv')
    rows = [['Endpoint', 'Model', 'Internal AUC', 'External AUC (95% CI)', 'Difference vs published (95% CI)', 'Difference vs clinical + volume (95% CI)']]
    lab = {'DM': 'Distant metastasis', 'LR': 'Locoregional recurrence', 'OS': 'Overall survival'}
    for t in ['DM', 'LR', 'OS']:
        for i, m in enumerate(ORDER):
            x = R[(R.task == t) & (R.model == m)].iloc[0]
            rows.append([lab[t] if i == 0 else '', NAME.get(m, m), '–' if pd.isna(x.internal_cv_auc) else f'{x.internal_cv_auc:.2f}',
                         f'{x.external_auc:.2f} ({x.lo:.2f}–{x.hi:.2f})',
                         '–' if pd.isna(x.get('d_vs_published')) else f'{x.d_vs_published:+.2f} ({x.dp_lo:+.2f} to {x.dp_hi:+.2f})',
                         '–' if pd.isna(x.get('d_vs_clinvol')) else f'{x.d_vs_clinvol:+.2f} ({x.dc_lo:+.2f} to {x.dc_hi:+.2f})'])
    return rows


def make(key):
    import v2_tables
    return {'COHORT': cohort_table, 'RESULTS': results, 'V2': v2_tables.candidates}[key]()
