"""Is this upload a usable panoramic X-ray? Simple tests that run before the model does.

They catch wrong files and poor photos, not every bad X-ray. `few_teeth` is a second
check on what the model found.
"""
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

WIDTH, HEIGHT = 480, 256
MAX_PIXELS = 60_000_000


class Unusable(ValueError):
    """The message is written for patients."""


def check(img, corner=False):
    """Return the X-ray in grey with plain borders removed, or raise Unusable.

    With corner=True, also where the kept part starts in the original, as (x, y).
    """
    if img.width * img.height > MAX_PIXELS:
        raise Unusable("This image is too large. Please use one under 60 megapixels.")
    img = ImageOps.exif_transpose(img)
    if img.mode.startswith(("I", "F")):  # 16-bit files from X-ray software
        a = np.asarray(img, np.float32)
        lo, hi = np.percentile(a, [0.5, 99.5])
        img = Image.fromarray((np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8))
    small = np.asarray(img.convert("RGB").resize((256, 128)), np.float32)
    if np.percentile(small.max(-1) - small.min(-1), 90) > 60:
        raise Unusable("This looks like a colour photo. Please upload the X-ray image itself.")
    g = np.asarray(img.convert("L"), np.float32)
    # Cut away plain borders: rows and columns with almost no variation.
    rows, cols = np.flatnonzero(g.std(1) > 4), np.flatnonzero(g.std(0) > 4)
    if len(rows) < 50 or len(cols) < 50:
        raise Unusable("This image is almost blank.")
    g = g[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    x, y = int(cols[0]), int(rows[0])
    # Then the white frame that some X-ray software adds, with its ruler and letters.
    white = g > 235
    for _ in range(2):  # again, since the frame's rows hide its columns at first
        # the wide median skips thin things in the frame, such as a ruler line
        rows = np.flatnonzero(ndimage.median_filter(white.mean(1), white.shape[0] // 30 | 1) < 0.6)
        cols = np.flatnonzero(ndimage.median_filter(white.mean(0), white.shape[1] // 30 | 1) < 0.6)
        if len(rows) < 50 or len(cols) < 50:
            raise Unusable("This image is almost blank.")
        cut = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        g, white = g[cut], white[cut]
        x, y = x + int(cols[0]), y + int(rows[0])
    h, w = g.shape
    if w < 600:
        raise Unusable("This image is too small. Please use the original file, at least 600 pixels wide.")
    if not 1.5 <= w / h <= 2.8:
        raise Unusable("This doesn't have the wide shape of a panoramic X-ray, which shows the whole mouth in one image.")
    if np.subtract(*np.percentile(g, [95, 5])) < 40:
        raise Unusable("This X-ray has too little contrast to read. Please try the original file.")
    s = np.asarray(Image.fromarray(g.astype(np.uint8)).resize((960, round(960 * h / w)), Image.LANCZOS), np.float32)
    detail = (s - ndimage.gaussian_filter(s, 2)).std() / s.std()
    if detail < 0.025:
        raise Unusable("This X-ray is too blurred. Please use the original file, not a photo of a screen.")
    kept = Image.fromarray(g.astype(np.uint8))
    return (kept, (x, y)) if corner else kept


def box(img):
    """The centred part of the image that the model sees, as (left, top, right, bottom)."""
    w, h = img.size
    want = WIDTH / HEIGHT
    if w / h > want:
        cut = (w - h * want) / 2
        return cut, 0, w - cut, h
    cut = (h - w / want) / 2
    return 0, cut, w, h - cut


def frame(img, k=1):
    return np.asarray(img.resize((WIDTH * k, HEIGHT * k), Image.LANCZOS, box=box(img)))


def few_teeth(confidence):
    """A mouth can have few teeth, but fewer than 6 cannot fix the shape of the arch."""
    sure = [t for t, s in confidence.items() if s >= 0.5]
    if len(sure) < 6:
        raise Unusable("I couldn't find enough teeth in this image to build a 3D mouth.")
