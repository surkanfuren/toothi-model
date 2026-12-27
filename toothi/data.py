"""Training samples from the folder that prepare.py writes."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

from .labels import FDI
from .model import MEAN_CURVE

SMALL = slice(16, 464, 2)      # 224 columns: the network needs a multiple of 32
INDEX = np.zeros(256, np.int64)  # FDI number -> 1..32
for _i, _t in enumerate(FDI, 1):
    INDEX[_t] = _i
# In a mirrored mouth, right and left teeth swap numbers.
MIRROR = [FDI.index({1: 20, 2: 10, 3: 40, 4: 30}[t // 10] + t % 10) for t in FDI]


def normalise(img):
    """Same scaling for training and for uploads: 0 mean, unit spread."""
    x = np.asarray(img, np.float32)
    lo, hi = np.percentile(x, [1, 99])
    x = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)
    return ((x - x.mean()) / max(x.std(), 1e-3)).astype(np.float32)


def degrade(x, rng):
    """Make a clean simulated image look more like real ones: contrast, blur, noise, shading, marks."""
    x = np.asarray(x, np.float32) / 255
    h, w = x.shape
    x = x ** rng.uniform(0.6, 1.7)
    if rng.random() < 0.5:
        x = gaussian_filter(x, rng.uniform(0.3, 1.2))
    if rng.random() < 0.5:  # local contrast filter, as many machines apply
        x = x + rng.uniform(0.3, 1.2) * (x - gaussian_filter(x, rng.uniform(4, 12)))
    # uneven exposure, and the spine's bright shadow in the middle
    gx = np.linspace(-1, 1, w)
    x = x * (1 + rng.uniform(-0.25, 0.25) * gx + rng.uniform(-0.2, 0.2) * np.linspace(-1, 1, h)[:, None])
    x = x + rng.uniform(0, 0.25) * np.exp(-((gx / rng.uniform(0.1, 0.25)) ** 2))
    x = x + rng.normal(0, rng.uniform(0.005, 0.05), x.shape)
    if rng.random() < 0.3:  # letters or labels burned into a corner
        r, c = rng.integers(0, h // 6), rng.integers(0, w - 40)
        x[r:r + rng.integers(6, 16), c:c + rng.integers(10, 40)] = rng.uniform(0, 1.2)
    return x


def reframe(arrays, zoom, stretch, right, down):
    """Enlarge around the centre and shift, by picking rows and columns. Edges repeat."""
    h, w = arrays[0].shape[-2:]
    r = (np.arange(h) - (h - 1) / 2 - down) / (zoom * stretch) + (h - 1) / 2
    c = (np.arange(w) - (w - 1) / 2 - right) / zoom + (w - 1) / 2
    out_r, out_c = (r < 0) | (r > h - 1), (c < 0) | (c > w - 1)
    r, c = np.clip(np.rint(r), 0, h - 1).astype(int), np.clip(np.rint(c), 0, w - 1).astype(int)
    done = [a[..., r[:, None], c[None]].copy() for a in arrays]
    for a in done[:-1]:             # the last one says what is judged, and stays as it is
        a[..., out_r, :] = 0
        a[..., out_c] = 0
    return done


class Views(torch.utils.data.Dataset):
    """Each item is one X-ray. A view without view*_curved.npz trains only the outlines."""

    def __init__(self, root, train, small=False):
        self.files = sorted(Path(root).glob("*/view*.png"))
        flat = [f for f in self.files if not Path(str(f)[:-4] + "_curved.npz").exists()]
        solid = len(self.files) - len(flat)
        if train and solid:
            # Most scans show only the lower jaw. Repeat those with both, up to 4 times, so that
            # upper teeth are learned from about a third of an epoch or more.
            flat_set = set(flat)
            both = [f for f in self.files if f not in flat_set
                    and len(json.loads(f.with_suffix(".json").read_text()).get("jaws", "xx")) == 2]
            if both:
                more = both * (min(4, max(1, round((solid - len(both)) / len(both)))) - 1)
                self.files += more
                solid += len(more)
        if train and flat and solid:
            # Real X-rays are few, so repeat them until they are about a quarter of an epoch.
            self.files += flat * max(0, round(solid / 3 / len(flat)) - 1)
        self.train = train
        self.small = small   # half size, for training without a GPU
        if not self.files:
            raise FileNotFoundError(f"no prepared X-rays in {root}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]
        base = str(f)[:-4]
        img = np.asarray(Image.open(f).convert("L"))
        info = json.loads(Path(base + ".json").read_text())
        z = np.load(base + "_masks.npz")
        masks = np.unpackbits(z["masks"], axis=-1, count=img.shape[1]).astype(np.float32)
        jaws = info.get("jaws", ["upper", "lower"])
        # Teeth cut off by the edge of the scan are not judged either.
        tooth_ok = np.array([("upper" if t < 30 else "lower") in jaws and t not in info.get("cut", ())
                             for t in FDI], np.float32)
        has3d = Path(base + "_curved.npz").exists()
        if has3d:
            curved = INDEX[np.load(base + "_curved.npz")["labels"]].transpose(2, 0, 1)
        else:
            curved = np.zeros((56, *img.shape), np.int64)
        # Where a jaw is cut off by the scan edge, its half of the image is not judged.
        voxel_ok = np.ones((1, *img.shape), np.float32)
        half = img.shape[0] // 2
        if "upper" not in jaws:
            voxel_ok[:, :half] = 0
        if "lower" not in jaws:
            voxel_ok[:, half:] = 0
        bad = masks[tooth_ok == 0].any(0) if (tooth_ok == 0).any() else None
        if bad is not None:
            voxel_ok[0][bad] = 0
        if self.train:
            rng = np.random.default_rng(torch.randint(2**31, (1,)).item())
            img = degrade(img, rng)
            if rng.random() < 0.5:
                img, masks, curved, voxel_ok = (v[..., ::-1] for v in (img, masks, curved, voxel_ok))
                masks, tooth_ok = masks[MIRROR], tooth_ok[MIRROR]
                curved = np.concatenate([[0], np.array(MIRROR) + 1])[curved]
        zoom, midline = 1.0, 0.0
        if self.train:
            # Real machines enlarge by different amounts, and uploads are cropped differently.
            zoom, right = float(np.exp(rng.uniform(-0.4, 0.15))), rng.uniform(-20, 20)
            img, masks, curved, voxel_ok = reframe(
                [img, masks, curved, voxel_ok], zoom, rng.uniform(0.95, 1.05), right, rng.uniform(-15, 15))
            midline = right / img.shape[1]
        curve = info["arch"]["a"] if "arch" in info else -MEAN_CURVE
        if self.small:
            img, masks, curved, voxel_ok = (v[..., ::2, SMALL] for v in (img, masks, curved, voxel_ok))
            midline *= 480 / 448
        t = lambda v: torch.from_numpy(np.ascontiguousarray(v))
        return dict(image=t(normalise(img))[None], masks=t(masks), tooth_ok=t(tooth_ok), curved=t(curved),
                    voxel_ok=t(voxel_ok), curve=torch.tensor(curve, dtype=torch.float32),
                    zoom=torch.tensor(zoom, dtype=torch.float32), midline=torch.tensor(midline, dtype=torch.float32),
                    has3d=torch.tensor(float(has3d)))
