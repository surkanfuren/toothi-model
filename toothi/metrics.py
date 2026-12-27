"""3D accuracy, per tooth and per mouth, in overlap and in mm.

A panoramic X-ray does not fix where the head was, so a prediction may be shifted or
turned as a whole. `evaluate(align=True)` first removes that with one rigid move for the
whole mouth. It never rescales, so size errors still count.
"""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .volume import Volume, centroids


def rigid_fit(src, dst):
    """Rotation R and shift t minimising |R src + t - dst|."""
    a, b = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src - a).T @ (dst - b))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1, 1, d]) @ u.T
    return r, b - r @ a


def move_onto(pred, truth):
    """Resample pred on truth's grid after the best rigid move. Needs 4 shared teeth.

    Returns the moved Volume and the exact moved tooth centres. Each tooth is
    interpolated, since taking the nearest voxel would shift every tooth by up to half
    a voxel and cost several points of overlap.
    """
    cp, ct = centroids(pred), centroids(truth)
    both = sorted(set(cp) & set(ct))
    r, t = np.eye(3), np.zeros(3)
    if len(both) >= 4:
        r, t = rigid_fit(np.array([cp[k] for k in both]), np.array([ct[k] for k in both]))
    # truth voxel -> mm -> undo the move -> pred voxel
    m = np.diag(1 / pred.spacing) @ r.T @ np.diag(truth.spacing)
    off = (r.T @ (truth.origin - t) - pred.origin) / pred.spacing
    shape = np.array(truth.data.shape)
    data = np.zeros(truth.data.shape, np.uint8)
    strongest = np.full(truth.data.shape, 0.5, np.float32)
    boxes = ndimage.find_objects(pred.data.astype(np.int32))
    for f in cp:
        box = boxes[f - 1]
        corners = np.array(np.meshgrid(*[(x.start - 1, x.stop) for x in box])).reshape(3, -1)
        there = np.linalg.solve(m, corners - off[:, None])
        lo = np.clip(np.floor(there.min(1)).astype(int), 0, shape)
        hi = np.clip(np.ceil(there.max(1)).astype(int) + 1, 0, shape)
        if (hi <= lo).any():
            continue  # moved right out of the scan
        src = np.pad((pred.data[box] == f).astype(np.float32), 1)
        shift = np.array([x.start - 1 for x in box])
        part = ndimage.affine_transform(src, m, m @ lo + off - shift, tuple(hi - lo), order=1)
        at = tuple(slice(i, j) for i, j in zip(lo, hi))
        win = part >= strongest[at]
        data[at][win] = f
        strongest[at][win] = part[win]
    return Volume(data, truth.spacing, truth.origin), {k: r @ v + t for k, v in cp.items()}


def _surface(mask, spacing):
    m = np.pad(mask, 1)
    edge = m & ~ndimage.binary_erosion(m)
    return (np.argwhere(edge) - 1) * spacing


def tooth_scores(p, g, spacing):
    inter = np.count_nonzero(p & g)
    np_, ng = np.count_nonzero(p), np.count_nonzero(g)
    sp, sg = _surface(p, spacing), _surface(g, spacing)
    a = cKDTree(sg).query(sp)[0]
    b = cKDTree(sp).query(sg)[0]
    d = np.concatenate([a, b])
    return dict(iou=inter / (np_ + ng - inter), dice=2 * inter / (np_ + ng),
                assd_mm=float(d.mean()), hd95_mm=float(np.percentile(d, 95)),
                volume_ratio=np_ / ng)


def evaluate(pred, truth, align=True, arch=None):
    """Compare two whole-tooth label Volumes. A missed tooth scores 0 overlap."""
    if align:
        pred, cp = move_onto(pred, truth)
    elif pred.data.shape != truth.data.shape or not (
            np.allclose(pred.spacing, truth.spacing) and np.allclose(pred.origin, truth.origin)):
        raise ValueError("without align, both volumes must share one grid")
    else:
        cp = centroids(pred)
    in_p = {int(t) for t in np.unique(pred.data) if t}
    in_t = {int(t) for t in np.unique(truth.data) if t}
    boxes = {}
    for v in (pred, truth):
        for i, s in enumerate(ndimage.find_objects(v.data.astype(np.int32)), 1):
            if s:
                o = boxes.get(i, s)
                boxes[i] = tuple(slice(min(x.start, y.start), max(x.stop, y.stop)) for x, y in zip(s, o))
    ct = centroids(truth)
    teeth = {}
    for f in sorted(in_t):
        if f not in in_p:
            teeth[f] = dict(iou=0.0, dice=0.0, found=False)
            continue
        b = boxes[f]
        row = tooth_scores(pred.data[b] == f, truth.data[b] == f, truth.spacing)
        err = cp[f] - ct[f]
        row["center_mm"] = float(np.linalg.norm(err))
        if arch:  # split the error into the direction the X-ray cannot see, and the rest
            n = np.array([-2 * arch["a"] * (ct[f][0] - arch["x0"]), 1.0, 0.0])
            depth = float(err @ (n / np.linalg.norm(n)))
            row["depth_mm"] = abs(depth)
            row["in_view_mm"] = float(np.sqrt(max(err @ err - depth**2, 0)))
        teeth[f] = dict(row, found=True)

    def mean(k):
        x = [r[k] for r in teeth.values() if k in r]
        return float(np.mean(x)) if x else None

    keys = ["iou", "dice", "assd_mm", "hd95_mm", "center_mm"] + (["depth_mm", "in_view_mm"] if arch else [])
    return dict(teeth=teeth, missed=sorted(in_t - in_p), invented=sorted(in_p - in_t),
                mean={k: mean(k) for k in keys})
