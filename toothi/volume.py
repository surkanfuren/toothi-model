"""Loading scans. Everything is in RAS: x to the patient's right, y to the front, z up, in mm."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Volume:
    data: np.ndarray      # indexed [x, y, z]
    spacing: np.ndarray   # mm per voxel
    origin: np.ndarray    # mm position of voxel (0, 0, 0)

    def to_mm(self, ijk):
        return np.asarray(ijk) * self.spacing + self.origin

    def to_voxel(self, mm):
        return (np.asarray(mm) - self.origin) / self.spacing


def load_nifti(path, is_label=False):
    import nibabel as nib

    img = nib.as_closest_canonical(nib.load(str(path)))
    affine = img.affine
    off_axis = affine[:3, :3] - np.diag(np.diag(affine[:3, :3]))
    if np.abs(off_axis).max() > 1e-3:
        raise ValueError(f"{path}: rotated scan axes are not supported")
    data = np.asarray(img.dataobj)
    data = np.rint(data).astype(np.int16) if is_label else data.astype(np.float32)
    return Volume(data, np.diag(affine)[:3].copy(), affine[:3, 3].copy())


def centroids(teeth):
    """{fdi: centroid in mm} for a Volume of whole-tooth labels."""
    from scipy import ndimage

    ids = [int(t) for t in np.unique(teeth.data) if t]
    if not ids:
        return {}
    c = ndimage.center_of_mass(np.ones_like(teeth.data, np.uint8), teeth.data, ids)
    return {t: teeth.to_mm(p) for t, p in zip(ids, c)}


def left_right_ok(cents):
    """Quadrants 1 and 4 are the patient's right, so they must have the larger x."""
    right = [c[0] for t, c in cents.items() if t // 10 in (1, 4)]
    left = [c[0] for t, c in cents.items() if t // 10 in (2, 3)]
    if not right or not left:
        return None
    return bool(np.mean(right) > np.mean(left))
