"""
Step 1. 3D preprocessing from the raw DICOM for the 'beyond the largest slice' study.

For every patient with a primary GTV (both cohorts):
  CT (HU) and a label map (1 = primary GTV, 2 = nodal GTV) on a 1 mm isotropic grid, cropped to the
  bounding box of primary + nodal GTVs with a 60 mm margin (clipped to the scan). Primary wins on overlap.
Primary / nodal structure definitions are the validated ones of the first study (hnc_popgraph):
  Head-Neck-PET-CT primary = gtv_primary_rois.csv, nodal = TCIA 'Name GTV Lymph Nodes';
  HN1 primary = GTV-1, nodal = GTV-2..n.

  python prep3d.py --n_jobs 8   -> ../work/vol/<pid>.npz
"""
import argparse, re, sys, traceback
from pathlib import Path
import numpy as np, pydicom, SimpleITK as sitk
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / '1_Idea'))
from hnc_popgraph import config                                   # noqa: E402
from hnc_popgraph.data.loader import HNSCCDataLoader, rtstruct_mask_by_coordinates  # noqa: E402
from hnc_popgraph.data.delineations import nodal_map              # noqa: E402

OUT = ROOT / '2_Idea' / 'work' / 'vol'
MARGIN = 60


def resample(img, interp, default):
    sp = (1.0, 1.0, 1.0)
    size = [int(round(s * p / n)) for s, p, n in zip(img.GetSize(), img.GetSpacing(), sp)]
    return sitk.Resample(img, size, sitk.Transform(), interp, img.GetOrigin(), sp, img.GetDirection(),
                         default, img.GetPixelID())


def one(dataset, pid, nodes):
    out = OUT / f'{pid}.npz'
    if out.exists():
        return pid, 'skip'
    try:
        L = HNSCCDataLoader(dataset)
        ct = L.load_ct_scan(pid)
        prim, prim_name = L.extract_gtv_mask(pid, ct)
        rs = pydicom.dcmread(str(L._find_rtstruct(pid, L._patient_dir(pid))))
        names = [r.ROIName for r in rs.StructureSetROISequence]
        if dataset == 'MAASTRO':
            nrois = sorted(n for n in names if re.fullmatch(r'GTV-[2-9]\d*', n))
        else:
            low = {n.lower(): n for n in names}
            nrois = [low[n.lower()] for n in nodes if n.lower() in low]
        nod = np.zeros(sitk.GetArrayViewFromImage(ct).shape, np.uint8)
        for r in dict.fromkeys(nrois):
            try:
                nod |= rtstruct_mask_by_coordinates(rs, [r], ct)
            except ValueError:
                pass
        lab = (sitk.GetArrayFromImage(prim) > 0).astype(np.uint8)
        lab[(nod > 0) & (lab == 0)] = 2
        labimg = sitk.GetImageFromArray(lab); labimg.CopyInformation(ct)
        ct1 = resample(sitk.Cast(ct, sitk.sitkInt16), sitk.sitkLinear, -1024)
        lab1 = resample(labimg, sitk.sitkNearestNeighbor, 0)
        a_ct, a_lab = sitk.GetArrayFromImage(ct1), sitk.GetArrayFromImage(lab1)
        zz, yy, xx = np.where(a_lab > 0)
        if len(zz) == 0 or not (a_lab == 1).any():
            return pid, 'empty'
        lo = [max(0, int(v.min()) - MARGIN) for v in (zz, yy, xx)]
        hi = [min(s, int(v.max()) + MARGIN + 1) for v, s in zip((zz, yy, xx), a_lab.shape)]
        sl = tuple(slice(l, h) for l, h in zip(lo, hi))
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, ct=a_ct[sl].astype(np.int16), lab=a_lab[sl].astype(np.uint8),
                            dataset=dataset, primary=prim_name, nodal='+'.join(nrois),
                            n_nodal=len(nrois), crop_lo=np.array(lo), full_shape=np.array(a_lab.shape))
        return pid, 'ok'
    except Exception as e:
        return pid, 'ERR ' + repr(e)[:200] + traceback.format_exc()[-300:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n_jobs', type=int, default=8)
    a = ap.parse_args()
    nm = nodal_map()
    jobs = []
    for ds in config.DATASETS:
        ids = HNSCCDataLoader(ds).eligible_patients_any_task()
        jobs += [(ds, p, nm.get(p, [])) for p in ids]
    print('patients', len(jobs), flush=True)
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(one)(*j) for j in jobs)
    from collections import Counter
    print(Counter(r[1][:5] for r in res))
    for p, r in res:
        if not r.startswith(('ok', 'skip')):
            print(p, r)


if __name__ == '__main__':
    main()
