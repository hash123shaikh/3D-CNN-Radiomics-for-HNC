"""
CT acquisition parameters per centre from the DICOM headers of the planning CT used for each analysed patient
(one header per series; tag values as stored).  python acquisition_params.py -> ../work/acquisition.csv
"""
import json, sys
from pathlib import Path
import pandas as pd, pydicom
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / '1_Idea'))
from hnc_popgraph import config
from hnc_popgraph.data.loader import HNSCCDataLoader
from train import W

ids = set(json.load(open(W / 'inputs' / 'ids.json'))); rows = []
for ds in config.DATASETS:
    L = HNSCCDataLoader(ds)
    for pid in L.eligible_patients_any_task():
        if pid not in ids: continue
        d = L._patient_dir(pid); h = None
        for f in sorted(d.rglob('*')) if d else []:
            if not f.is_file(): continue
            try:
                x = pydicom.dcmread(str(f), stop_before_pixels=True, specific_tags=['Modality', 'Manufacturer', 'ManufacturerModelName', 'SliceThickness', 'KVP', 'ConvolutionKernel', 'PixelSpacing', 'ContrastBolusAgent', 'XRayTubeCurrent'])
            except Exception:
                continue
            if getattr(x, 'Modality', '') == 'CT': h = x; break
        g = lambda k: (str(getattr(h, k, '')).strip() if h is not None else '')
        rows.append(dict(patient=pid, centre=pid.split('-')[0] if not pid.startswith('HN1') else 'HN1', manufacturer=g('Manufacturer'), model=g('ManufacturerModelName'),
                         slice_mm=g('SliceThickness'), kvp=g('KVP'), kernel=g('ConvolutionKernel'),
                         pixel_mm=(float(h.PixelSpacing[0]) if h is not None and 'PixelSpacing' in h else None), contrast=g('ContrastBolusAgent')))
A = pd.DataFrame(rows); A.to_csv(W / 'acquisition.csv', index=False); print(len(A))
for c in ['manufacturer', 'slice_mm', 'kvp', 'contrast']:
    print(pd.crosstab(A.centre, A[c].replace('', 'missing')).to_string(), '\n')
print(A.groupby('centre').pixel_mm.describe().round(2))
