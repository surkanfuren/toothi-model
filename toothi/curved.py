"""The 3D target, stored in the X-ray's own frame: [row, column, depth].

Every X-ray pixel gets a short stack of labels along its ray, from 14 mm behind the arch
to 13.5 mm in front. Image and target then line up pixel for pixel, which is what lets a
network learn the depth. `decode` bends the result back into a normal 3D mouth.
"""
import numpy as np

from .panoramic import Geometry, _labels_along, arch_points, rays
from .volume import Volume

DEPTHS = np.arange(-14, 14, 0.5)  # mm, 56 steps


def encode(teeth, arch, geo):
    start, step, _ = rays(arch, geo)
    return _labels_along(teeth, teeth.to_voxel(start), step / teeth.spacing, DEPTHS)


def decode(curved, a, geo=None, mm=0.4):
    """Label Volume in a frame centred on the front of the arch. `a` is the arch curvature."""
    geo = geo or Geometry()
    if geo.yaw_deg or geo.pitch_deg or geo.arch_shift:
        raise ValueError("decode assumes a well positioned patient")
    p, n = arch_points(dict(a=a), geo)
    used = np.flatnonzero(curved.any((0, 2)))
    rows = np.flatnonzero(curved.any((1, 2)))
    if len(used) == 0:
        return Volume(np.zeros((8, 8, 8), np.uint8), np.full(3, mm), np.zeros(3))
    ends = np.concatenate([p[used] + n[used] * t for t in (DEPTHS[0], DEPTHS[-1])])
    lo, hi = ends.min(0), ends.max(0)
    x = np.arange(lo[0], hi[0] + mm, mm)
    y = np.arange(lo[1], hi[1] + mm, mm)
    half = (geo.height - 1) / 2
    z = np.arange((half - rows.max()) * geo.pixel - 4, (half - rows.min()) * geo.pixel + 4, mm)

    # Which column's ray passes through each (x, y), and how deep along it?
    gx, gy = np.meshgrid(x, y, indexing="ij")
    best = np.full(gx.shape, np.inf)
    col = np.zeros(gx.shape, int)
    depth = np.zeros(gx.shape)
    for u in range(max(used.min() - 1, 0), min(used.max() + 2, geo.width)):
        dx, dy = gx - p[u, 0], gy - p[u, 1]
        t = dx * n[u, 0] + dy * n[u, 1]
        off = np.abs(dx * n[u, 1] - dy * n[u, 0])
        better = (off < best) & (t >= DEPTHS[0] - 0.25) & (t < DEPTHS[-1] + 0.25)
        best[better], col[better], depth[better] = off[better], u, t[better]
    ok = best < 0.6 * mm + geo.pixel / 2
    k = np.clip(np.rint((depth - DEPTHS[0]) / 0.5).astype(int), 0, len(DEPTHS) - 1)
    tilt = np.tan(np.deg2rad(geo.tilt_deg))
    v = (z[None, None] - tilt * depth[..., None]) / (1 + depth[..., None] / geo.source_distance)
    row = np.rint(half - v / geo.pixel).astype(int)
    inside = ok[..., None] & (row >= 0) & (row < geo.height)
    out = np.where(inside, curved[np.clip(row, 0, geo.height - 1), col[..., None], k[..., None]], 0)
    return Volume(out.astype(np.uint8), np.full(3, mm), np.array([x[0], y[0], z[0]]))
