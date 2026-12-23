"""
Protocol v2, candidates C4/C5: PyRadiomics features of the primary GTV and the whole-disease GTV (primary + nodal).
Reads only images and masks (work/vol/<pid>.npz: ct in HU at 1 mm, lab 1=primary 2=nodal); never reads outcomes.
Settings (PROTOCOL_v2.md): original + LoG sigma 1 and 3 mm; shape, first-order, GLCM, GLRLM, GLSZM, GLDM, NGTDM;
bin width 25 HU.
  python v2_radiomics.py --n_jobs 12   -> ../work/v2/radiomics.csv (one row per patient)
"""
import argparse, logging
from pathlib import Path
import numpy as np, pandas as pd, SimpleITK as sitk
from joblib import Parallel, delayed

W = Path(__file__).resolve().parents[1] / 'work'
SETTINGS = dict(binWidth=25, resampledPixelSpacing=None, interpolator='sitkBSpline', label=1,
                minimumROIDimensions=1, correctMask=True)
CLASSES = ['shape', 'firstorder', 'glcm', 'glrlm', 'glszm', 'gldm', 'ngtdm']


def extractor():
    from radiomics import featureextractor
    logging.getLogger('radiomics').setLevel(logging.ERROR)
    e = featureextractor.RadiomicsFeatureExtractor(**SETTINGS)
    e.disableAllImageTypes(); e.enableImageTypeByName('Original'); e.enableImageTypeByName('LoG', customArgs={'sigma': [1.0, 3.0]})
    e.disableAllFeatures()
    for c in CLASSES: e.enableFeatureClassByName(c)
    return e


def one(pid):
    d = np.load(W / 'vol' / f'{pid}.npz'); ct, lab = d['ct'].astype(np.float32), d['lab']
    img = sitk.GetImageFromArray(ct); img.SetSpacing((1.0, 1.0, 1.0))
    e = extractor(); row = {'patient_id': pid}
    for name, m in [('prim', lab == 1), ('whole', lab > 0)]:
        if m.sum() == 0:
            continue
        msk = sitk.GetImageFromArray(m.astype(np.uint8)); msk.CopyInformation(img)
        for k, v in e.execute(img, msk).items():
            if not k.startswith('diagnostics'):
                row[f'{name}__{k}'] = float(v)
    return row


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n_jobs', type=int, default=12); a = ap.parse_args()
    ids = sorted(p.stem for p in (W / 'vol').glob('*.npz'))
    rows = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(one)(p) for p in ids)
    (W / 'v2').mkdir(exist_ok=True)
    df = pd.DataFrame(rows).set_index('patient_id'); df.to_csv(W / 'v2' / 'radiomics.csv')
    print(df.shape, 'patients x features;', int(df.isna().any(axis=1).sum()), 'patients with missing features')
