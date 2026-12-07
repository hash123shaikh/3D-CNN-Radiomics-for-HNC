"""
Step 2. One table per patient: cohort/centre, Mateus binary labels (+ inclusion), survival time/event for
LR, DM, OS (all patients, censored kept), harmonised clinical variables, and Mateus split membership.

  python build_table.py   -> ../work/table.csv
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / '1_Idea'))
from hnc_popgraph.data.clinical import compute_labels, encode_clinical   # noqa: E402

rows = {}
for ds in ['HNPET', 'MAASTRO']:
    enc, _ = encode_clinical(ds, harmonized=True)
    for task in ['LR', 'DM', 'OS']:
        lab = compute_labels(ds, task, verbose=False)
        for p, r in lab.iterrows():
            d = rows.setdefault(p, {'patient_id': p, 'dataset': ds,
                                    'centre': 'HN1' if ds == 'MAASTRO' else p.split('-')[0]})
            d[f'{task}_label'] = int(r['label'])
            d[f'{task}_incl'] = bool(r['included'])
            d[f'{task}_event'] = float(r['event']) if pd.notna(r['event']) else np.nan
            d[f'{task}_time'] = float(r['time_months']) if pd.notna(r['time_months']) else np.nan
    for p, r in enc.iterrows():
        if p in rows:
            rows[p].update({f'clin_{c}': v for c, v in r.items()})
T = pd.DataFrame(rows.values()).set_index('patient_id')

sp = ROOT / '1_Idea' / 'outputs' / 'splits'
for task in ['LR', 'DM', 'OS']:
    s = json.load(open(sp / f'MATEUS_COHORT_{task}.json'))
    T[f'{task}_cohort'] = ''
    for part in ['train', 'val', 'test']:
        T.loc[s[part], f'{task}_cohort'] = part
    T[f'{task}_cvfold'] = 0
    for k in range(1, 6):
        f = json.load(open(sp / f'MATEUS_CV_{task}_fold{k}.json'))
        T.loc[f['val'], f'{task}_cvfold'] = k          # fold k: these patients are the validation fold
out = ROOT / '2_Idea' / 'work' / 'table.csv'
out.parent.mkdir(parents=True, exist_ok=True)
T.to_csv(out)
print(T.shape)
print(T.groupby('centre').size())
print([c for c in T.columns if c.startswith('clin_')])
for t in ['LR', 'DM', 'OS']:
    print(t, 'cohort parts', T[f'{t}_cohort'].value_counts().to_dict(), 'cv folds', T[f'{t}_cvfold'].value_counts().to_dict())
