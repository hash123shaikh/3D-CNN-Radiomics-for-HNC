"""Helpers shared by the revision checks."""
import numpy as np
from PIL import Image
from scipy import ndimage
import published_cnn as PC


def released(p):
    f = PC.R / 'pre-processed' / ('maastro_c' if p.startswith('HN1') else 'canada_c') / (p + '.png' if p.startswith('HN1') else f'HN-{p}.png')
    return np.array(Image.open(f)) if f.exists() else None


def best_dice(a, b):
    """Dice of two binary masks after centring both on their centroids, best over 8 in-plane orientations."""
    def centre(m):
        c = np.array(ndimage.center_of_mass(m)); return ndimage.shift(m.astype(float), np.array(m.shape) / 2 - c, order=0) > .5
    A = centre(a); best = 0
    for k in range(4):
        for fl in (False, True):
            B = np.rot90(b, k); B = B[:, ::-1] if fl else B; B = centre(B)
            best = max(best, 2 * (A & B).sum() / (A.sum() + B.sum()))
    return best


