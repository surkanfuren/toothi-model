"""A made-up mouth with known tooth positions, to test the code without patient data."""
import numpy as np

from toothi.volume import Volume

WIDTHS = [8.0, 6.8, 7.6, 7.0, 6.8, 10.2, 9.6, 8.8]  # mm along the arch, incisor to wisdom tooth


def make(missing=(18, 28, 38, 48, 36), spacing=0.4, a=-0.022, size=1.0):
    n = np.round(np.array([100, 90, 84]) / spacing).astype(int)
    origin = np.array([-50.0, -62.0, -42.0])
    x, y, z = np.meshgrid(*[origin[i] + np.arange(n[i]) * spacing for i in range(3)], indexing="ij", sparse=True)
    hu = np.full(n, -1000.0, np.float32)
    # distance from the arch, near enough for a wide band
    off = (y - a * x**2) / np.sqrt(1 + (2 * a * x) ** 2)
    hu[np.broadcast_to((off < 14) & (y > -58), n)] = 40                      # soft tissue
    bone = (np.abs(off) < 6) & (np.abs(z) > 9) & (np.abs(z) < 32)
    hu[np.broadcast_to(bone, n)] = 700
    lab = np.zeros(n, np.int16)
    xs = np.linspace(0, 48, 4801)
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(xs), np.diff(a * xs**2)))])
    centers = {}
    for q in (1, 2, 3, 4):
        side = 1 if q in (1, 4) else -1
        up = 1 if q in (1, 2) else -1
        pos = 0.0
        for k, w in enumerate(WIDTHS, 1):
            w = w * size
            mid, pos = pos + w / 2, pos + w
            f = q * 10 + k
            if f in missing:
                continue
            px = side * np.interp(mid, s, xs)
            py = a * px**2
            tan = np.array([1, 2 * a * px]) / np.hypot(1, 2 * a * px)
            u = (x - px) * tan[0] + (y - py) * tan[1]
            v = -(x - px) * tan[1] + (y - py) * tan[0]
            h = z * up  # 1 mm gap, 8 mm crown, 13 mm root
            taper = np.clip((22 - h) / 13, 0.0, 1.0)
            r = np.where(h < 9, 1.0, 0.25 + 0.6 * taper)
            m = ((u / (w * 0.47 * r)) ** 2 + (v / ((3.2 if k < 4 else 4.0 if k < 6 else 5.2) * size * r)) ** 2 <= 1) & (h >= 1) & (h <= 22)
            lab[m] = f
            hu[m] = 1700
            hu[m & (h < 7)] = 2600
            centers[f] = np.array([px, py])
    sp = np.full(3, spacing)
    return Volume(hu, sp, origin), Volume(lab.astype(np.uint8), sp, origin), centers
