"""Simulate a panoramic X-ray from a CBCT scan.

Each image column looks through one point of the dental arch. Rays start at a point
source behind the patient, tilt slightly upward, and are summed over a small range of
angles, so structures on the arch stay sharp and structures away from it blur, as in a
real machine. The image is the attenuation sum (the log of Beer-Lambert transmission).

Approximations: the source follows the fitted arch and not a vendor's exact path, tissue
outside the scan is missing (no spine shadow), and there is no scatter. Structures far
behind the arch are dimmed by `ghost` instead of being blurred by the full rotation.
"""
from dataclasses import asdict, dataclass

import numpy as np
from numba import njit, prange

from .volume import Volume, centroids

MU_WATER = 0.02  # per mm, near 70 keV


@dataclass
class Geometry:
    width: int = 480
    height: int = 256
    pixel: float = 0.4            # mm on the arch
    source_distance: float = 380  # mm from source to arch
    tilt_deg: float = 6.0         # beam points upward
    blur_deg: float = 6.0         # half range of angles summed per column
    n_angles: int = 7
    behind: float = 80.0          # mm sampled behind the arch
    front: float = 20.0           # mm sampled in front of it
    step: float = 0.5
    ghost_start: float = 22.0     # mm behind the arch where dimming starts
    ghost: float = 0.15
    # patient positioning error
    arch_shift: float = 0.0       # mm, forward positive
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    midline: float = 0.0          # columns between the image centre and the middle of the mouth

    @classmethod
    def jittered(cls, rng, **kw):
        return cls(arch_shift=float(rng.uniform(-3, 3)), yaw_deg=float(rng.uniform(-4, 4)),
                   pitch_deg=float(rng.uniform(-5, 5)), tilt_deg=float(rng.uniform(4, 8)),
                   ghost=float(rng.uniform(0.05, 0.3)), **kw)


def fit_arch(cents):
    """Parabola y = a (x - x0)^2 + c through the tooth centres, seen from above."""
    if len(cents) < 6:
        raise ValueError("fewer than 6 teeth: cannot fit the arch")
    p = np.array(list(cents.values()))
    # Upper and lower arches differ slightly, so each tooth counts equally.
    a, b, c = np.polyfit(p[:, 0], p[:, 1], 2)
    if a >= -1e-4:
        raise ValueError("tooth centres do not form an arch open to the back")
    x0 = -b / (2 * a)
    up = [v[2] for t, v in cents.items() if t < 30]
    low = [v[2] for t, v in cents.items() if t > 30]
    if len(up) >= 3 and len(low) >= 3:  # midway, however many teeth each jaw has
        z = (np.mean(up) + np.mean(low)) / 2
    else:  # one jaw: the bite is about 11 mm from its tooth centres
        z = np.mean(up) - 11 if len(up) > len(low) else np.mean(low) + 11
    return dict(a=a, x0=x0, c=c - b * b / (4 * a), z=float(z))


def arch_points(arch, geo):
    """Position and outward direction per column. Column 0 is the patient's right."""
    x = np.linspace(-120, 120, 9601)
    y = arch["a"] * x**2
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    s -= np.interp(0, x, s)
    want = -(np.arange(geo.width) - (geo.width - 1) / 2 - geo.midline) * geo.pixel  # right side first
    px = np.interp(want, s, x)
    slope = 2 * arch["a"] * px
    n = np.stack([-slope, np.ones_like(px)], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    p = np.stack([px, arch["a"] * px**2 + geo.arch_shift], 1)
    return p, n


def _rot2(v, deg):
    r = np.deg2rad(deg)
    c, s = np.cos(r), np.sin(r)
    return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


def rays(arch, geo, angle_deg=0.0):
    """Each ray as start + t * step, in mm. Returns start [H, W, 3], step [H, W, 3], t.

    t = 0 is on the arch. The steps spread with height because the source is a point.
    """
    p2, n2 = arch_points(arch, geo)
    d2 = _rot2(n2, angle_deg)
    v = ((geo.height - 1) / 2 - np.arange(geo.height)) * geo.pixel  # top row is up
    start = np.empty((geo.height, geo.width, 3))
    step = np.empty_like(start)
    start[..., :2], start[..., 2] = p2[None], v[:, None]
    step[..., :2] = d2[None]
    step[..., 2] = v[:, None] / geo.source_distance + np.tan(np.deg2rad(geo.tilt_deg))
    # Head pose: rotate about the front of the arch, then move to scan coordinates.
    for a in (start, step):
        a[..., :2] = _rot2(a[..., :2], geo.yaw_deg)
        a[..., 1:] = _rot2(a[..., 1:], geo.pitch_deg)
    start += [arch["x0"], arch["c"], arch["z"]]
    return start, step, np.arange(-geo.behind, geo.front + 1e-6, geo.step)


@njit(parallel=True, fastmath=True, cache=True)
def _ray_sums(data, start, step, t, weight):
    """Weighted sum along each ray (in voxel units), reading the volume with trilinear interpolation."""
    h, w, _ = start.shape
    nx, ny, nz = data.shape
    out = np.zeros((h, w), np.float32)
    for r in prange(h):
        for c in range(w):
            total = 0.0
            for k in range(len(t)):
                x = start[r, c, 0] + t[k] * step[r, c, 0]
                y = start[r, c, 1] + t[k] * step[r, c, 1]
                z = start[r, c, 2] + t[k] * step[r, c, 2]
                if not (0 <= x < nx - 1 and 0 <= y < ny - 1 and 0 <= z < nz - 1):
                    continue
                i, j, l = int(x), int(y), int(z)
                fx, fy, fz = x - i, y - j, z - l
                v = 0.0
                for di, wx in ((0, 1 - fx), (1, fx)):
                    for dj, wy in ((0, 1 - fy), (1, fy)):
                        v += wx * wy * (data[i + di, j + dj, l] * (1 - fz) + data[i + di, j + dj, l + 1] * fz)
                total += v * weight[k]
            out[r, c] = total
    return out


def _labels_along(vol, start, step, t):
    """Nearest label at each point of each ray, 0 outside the scan."""
    out = np.zeros(start.shape[:2] + (len(t),), vol.data.dtype)
    for k, tk in enumerate(t):
        idx = np.rint(start + tk * step).astype(np.int32)
        inside = np.all((idx >= 0) & (idx < vol.data.shape), axis=-1)
        out[inside, k] = vol.data[tuple(idx[inside].T)]
    return out


def simulate(scan, teeth, geo=None, arch=None):
    """Return (image, masks, info).

    image: float32 [H, W], attenuation sum. masks: {fdi: bool [H, W]}, exact tooth
    outlines for the central ray. info: arch and geometry, enough to rebuild every ray.
    """
    geo = geo or Geometry()
    arch = arch or fit_arch(centroids(teeth))
    mu = Volume(np.clip((scan.data + 1000) / 1000, 0, 4).astype(np.float32) * MU_WATER,
                scan.spacing, scan.origin)
    image = np.zeros((geo.height, geo.width), np.float32)
    angles = np.linspace(-geo.blur_deg, geo.blur_deg, geo.n_angles) if geo.n_angles > 1 else [0.0]
    for a in angles:
        start, step, t = rays(arch, geo, a)
        fade = np.clip((-t - geo.ghost_start) / 10, 0, 1)
        w = (1 - fade * (1 - geo.ghost)) * geo.step
        length = np.linalg.norm(step, axis=-1)  # a tilted ray crosses more tissue per step
        image += _ray_sums(mu.data, scan.to_voxel(start), step / scan.spacing, t, w) * length
    image /= len(angles)

    start, step, t = rays(arch, geo, 0.0)
    hit = _labels_along(teeth, teeth.to_voxel(start), step / teeth.spacing, t[np.abs(t) <= 20])
    masks = {int(f): (hit == f).any(-1) for f in np.unique(hit) if f}
    return image, masks, dict(arch={k: float(v) for k, v in arch.items()}, geometry=asdict(geo))


def to_uint8(image, lo=1, hi=99.7):
    a, b = np.percentile(image, [lo, hi])
    return (np.clip((image - a) / max(b - a, 1e-6), 0, 1) * 255).astype(np.uint8)
