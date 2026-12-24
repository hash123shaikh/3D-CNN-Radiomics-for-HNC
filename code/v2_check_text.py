"""Check every protocol v2 number written in manuscript.txt against work/v2/*.csv. Each expected sentence fragment is generated
from the result files and must occur in the text; qualitative statements are tested as conditions. Exit code 1 if any check fails.
  python v2_check_text.py"""
import json, sys
import pandas as pd
from train import W
V = W / 'v2'; M = (W.parent / 'manuscript' / 'manuscript.txt').read_text()
D = pd.read_csv(V / 'selection_dev.csv').set_index(['task', 'candidate']).cv_auc
P = pd.read_csv(V / 'final_primary.csv').set_index('task'); S = pd.read_csv(V / 'final_secondary.csv').set_index(['task', 'model']).auc
n = lambda x, k=2: f'{x:.{k}f}'.replace('-', '−')
dm, lr, os_ = (P.loc[t] for t in ('DM', 'LR', 'OS')); C = ['C1', 'C2', 'C3', 'C4', 'C5']; sel = {t: P.loc[t].final for t in P.index}
ci = lambda r, k=2: f'{n(r.lo, k)} to {n(r.hi, k)}'
text = {
    'abstract': f'by {n(dm.d_auc)} (95% confidence interval {ci(dm)}), {n(lr.d_auc)} ({ci(lr)}) and {n(os_.d_auc)} ({ci(os_)})',
    'development': f'distant metastasis ({n(D["DM", "C1"])}) and locoregional recurrence ({n(D["LR", "C1"])}) and the ResNet-18 for overall survival ({n(D["OS", "C2"])})',
    'development baseline': 'against ' + f'{n(D["DM", "clinvol"])}, {n(D["LR", "clinvol"])} and {n(D["OS", "clinvol"])} for the clinical model with volume (Table 3)',
    'tie margin': f'exceeded the multi-task CNN by {n(D["OS", "C2"] - D["OS", "C1"], 4)}', 'tie margin, discussion': f'a margin of {n(D["OS", "C2"] - D["OS", "C1"], 4)} decided',
    'DM': f'difference was {n(dm.d_auc)} (95% CI {ci(dm)}; Holm-adjusted P = {n(dm.p_holm)})', 'LR': f'recurrence {n(lr.d_auc)} ({ci(lr)}; P = {n(lr.p_holm)})',
    'OS': f'from {n(os_.auc_clinvol, 3)} to {n(os_.auc_final, 3)} ({n(os_.d_auc, 3)}, {ci(os_, 3)}; P = {n(os_.p_holm, 3)})',
    'C3 and C4': f'reached {n(S["LR", "C3"])} for locoregional recurrence and radiomics {n(S["OS", "C4"])} for overall survival, against {n(S["LR", "clinvol"])} for',
    'C3, discussion': f'prediction from {n(S["LR", "clinvol"])} to {n(S["LR", "C3"])}'}
cond = {
    'frozen selection equals tested models': json.load(open(V / 'selection.json'))['final'] == sel == {'DM': 'C1', 'LR': 'C1', 'OS': 'C2'},
    'C1 best in development for DM and LR, C2 for OS': all(D[t][C].idxmax() == sel[t] for t in sel),
    'OS margin above 0.005': D['OS', 'C2'] - D['OS', 'C1'] >= .005,
    'final model never best in HN1': all(S[t][C].idxmax() != sel[t] for t in sel),
    'C3 is the best LR candidate in HN1': S['LR'][C].idxmax() == 'C3',
    'OS final model lowest of all candidates': S['OS'][C].idxmin() == 'C2',
    'baseline rounds to 0.70 for LR and OS': n(S['LR', 'clinvol']) == n(S['OS', 'clinvol']) == '0.70',
    'C3 (LR) and C4 (OS) below baseline in development': D['LR', 'C3'] < D['LR', 'clinvol'] and D['OS', 'C4'] < D['OS', 'clinvol'],
    'ComBat gave no consistent gain in HN1': len({S[t, 'C5'] > S[t, 'C4'] for t in sel}) == 2,
    'C3 never selected': 'C3' not in sel.values(),
    'DM, LR inconclusive; OS excludes 0 and is worse': all(r.lo < 0 < r.hi and (r.lo < -.05 or r.hi > .05) for r in (dm, lr)) and os_.hi < 0,
    'results/v2_* identical to work/v2': all((V / f).read_bytes() == (W.parent / 'repo' / 'results' / f'v2_{f}').read_bytes() for f in
                                            ('selection.json', 'selection_dev.csv', 'selection_oof.csv', 'hn1_frozen.csv', 'final_primary.csv', 'final_secondary.csv'))}
bad = [k for k, x in text.items() if x not in M] + [k for k, x in cond.items() if not x]
for k in bad: print('FAILED:', k, '|', text.get(k, ''))
print(f'{len(text) + len(cond) - len(bad)} of {len(text) + len(cond)} checks passed'); sys.exit(bool(bad))
