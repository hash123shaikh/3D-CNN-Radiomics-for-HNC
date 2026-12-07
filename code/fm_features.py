"""
Step 7. Foundation-model embeddings (frozen, no fine-tuning).

CT-FM (project-lighter/ct_fm_feature_extractor; SegResNet encoder, contrastive SSL on 148k CTs):
  input: 1 mm CT, SPL orientation (our z,y,x arrays), HU [-1024, 2048] -> [0,1];
  crop 128^3 around the primary centroid (prim) and around the primary+nodal centroid (whole, 160^3);
  embeddings: global average of the last feature map, and the average inside the (downsampled) GTV mask.
DINOv2-base (facebook/dinov2-base; natural images): CLS embedding of
  (a) the Mateus masked largest slice and (b) the unmasked slice; (c) mean CLS over all primary slices.
  python fm_features.py   -> ../work/fm_<name>.npz  (ids + feature matrix)
"""
import json
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from scipy import ndimage

W = Path(__file__).resolve().parents[1] / 'work'
DEV = 'cuda'
ids = sorted(p.stem for p in (W / 'vol').glob('*.npz'))


def crop_c(a, centre, size, fill):
    out = np.full(size, fill, dtype=a.dtype)
    src, dst = [], []
    for c, s, n in zip(centre, size, a.shape):
        lo = int(c) - s // 2
        a0, a1 = max(lo, 0), min(lo + s, n)
        src.append(slice(a0, a1)); dst.append(slice(a0 - lo, a1 - lo))
    out[tuple(dst)] = a[tuple(src)]
    return out


def ctfm():
    from lighter_zoo import SegResEncoder
    m = SegResEncoder.from_pretrained('project-lighter/ct_fm_feature_extractor').to(DEV).eval()
    feats = {k: [] for k in ['ctfm_prim_glob', 'ctfm_prim_mask', 'ctfm_whole_glob', 'ctfm_whole_mask']}
    for i, p in enumerate(ids):
        d = np.load(W / 'vol' / f'{p}.npz'); ct, lab = d['ct'], d['lab']
        x = np.clip((ct.astype(np.float32) + 1024) / 3072, 0, 1)
        P, U = (lab == 1).astype(np.float32), (lab > 0).astype(np.float32)
        for name, M, size in [('prim', P, 128), ('whole', U, 160)]:
            c = [int(round(v)) for v in ndimage.center_of_mass(M)]
            xc = torch.tensor(crop_c(x, c, (size,) * 3, 0.0))[None, None].to(DEV)
            mc = torch.tensor(crop_c(M, c, (size,) * 3, 0.0))[None, None].to(DEV)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                f = m(xc)[-1].float()
            mm = F.interpolate(mc, size=f.shape[2:], mode='trilinear')
            feats[f'ctfm_{name}_glob'].append(f.mean((2, 3, 4))[0].cpu().numpy())
            feats[f'ctfm_{name}_mask'].append(((f * mm).sum((2, 3, 4)) / mm.sum().clamp(min=1e-3))[0].cpu().numpy())
        if i % 50 == 0:
            print('ctfm', i, flush=True)
    for k, v in feats.items():
        np.savez(W / f'fm_{k}.npz', ids=np.array(ids), X=np.stack(v))


def dino():
    from transformers import AutoModel
    m = AutoModel.from_pretrained('facebook/dinov2-base').to(DEV).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEV)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=DEV)[:, None, None]

    def emb(imgs):                                       # imgs: (n, H, W) in [0,1]
        x = torch.tensor(np.asarray(imgs, np.float32), device=DEV)[:, None].repeat(1, 3, 1, 1)
        x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        x = (x - mean) / std
        with torch.no_grad():
            return m(pixel_values=x).pooler_output.cpu().numpy()

    m2 = np.load(W / 'inputs' / 'm2_masked.npy', mmap_mode='r')
    m3 = np.load(W / 'inputs' / 'm3_context.npy', mmap_mode='r')
    order = json.load(open(W / 'inputs' / 'ids.json'))
    B = np.load(W / 'inputs' / 'bags.npz')
    out = {'dino_masked': [], 'dino_context': [], 'dino_allslices': []}
    for i in range(0, len(order), 32):
        out['dino_masked'].append(emb(m2[i:i + 32])); out['dino_context'].append(emb(m3[i:i + 32]))
    for p in order:
        out['dino_allslices'].append(emb(B[p]).mean(0))
    for k in ['dino_masked', 'dino_context']:
        np.savez(W / f'fm_{k}.npz', ids=np.array(order), X=np.concatenate(out[k]))
    np.savez(W / 'fm_dino_allslices.npz', ids=np.array(order), X=np.stack(out['dino_allslices']))
    print('dino done')


if __name__ == '__main__':
    import sys
    if 'ctfm' in sys.argv: ctfm()
    if 'dino' in sys.argv: dino()
