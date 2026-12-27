"""Real panoramic X-rays with outlined teeth, prepared for training and testing.

    python -m toothi.real --data data/xrays --out prepared

Data: "Panoramic Dental Xray Dataset", Mendeley Data 73n3kz2k4k, CC BY 4.0. Its file
Secondpart.rar holds 60 X-rays with every tooth outlined and named by type (canine, first
molar...). The FDI number follows from the type and the place in the image. These X-rays have
no 3D truth, so they teach the outlines, the numbers and where a tooth is, but not depth.
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .check import HEIGHT, WIDTH, box, check
from .labels import FDI

TYPES = {"central incisor": 1, "lateral incisor": 2, "canine": 3, "first premolar": 4,
         "second premolar": 5, "first molar": 6, "second molar": 7, "third molar": 8}
FINE = 4  # outlines are drawn this much larger, then reduced


def number(teeth):
    """teeth: [(type 1..8, x, y)] of one X-ray. Returns FDI numbers, or raises ValueError when they don't add up."""
    kind, x, y = (np.array(v, float) for v in zip(*teeth))
    if len(kind) < 12:
        raise ValueError("too few teeth outlined")
    # Split the jaws with two parallel parabolas, one through each row of teeth.
    s = (x - x.mean()) / x.std()
    low = y > np.median(y)
    for _ in range(20):
        m = np.stack([s * s, s, np.ones_like(s), low], 1)
        a, b, c, gap = np.linalg.lstsq(m, y, rcond=None)[0]
        new = y > a * s * s + b * s + c + gap / 2
        if (new == low).all():
            break
        low = new
    out = np.zeros(len(kind), int)
    for jaw, (right, left) in ((~low, (1, 2)), (low, (4, 3))):
        i = np.flatnonzero(jaw)
        i = i[np.argsort(x[i])]
        k = kind[i]
        # The patient's right is on the image's left: types must fall to 1 and rise again.
        good = [m for m in range(len(i) + 1) if (np.diff(k[:m]) < 0).all() and (np.diff(k[m:]) > 0).all()]
        if len(good) != 1:
            raise ValueError("tooth names out of order")
        out[i[:good[0]]] = right * 10 + k[:good[0]]
        out[i[good[0]:]] = left * 10 + k[good[0]:]
    return out.tolist()


def read_coco(root):
    """Yield (name, image path, [(type, polygon)]) from every _annotations.coco.json under root."""
    for f in sorted(Path(root).rglob("_annotations.coco.json")):
        j = json.loads(f.read_text())
        names = {c["id"]: c["name"] for c in j["categories"]}
        by = defaultdict(list)
        for a in j["annotations"]:
            by[a["image_id"]].append((TYPES[names[a["category_id"]]], np.reshape(a["segmentation"][0], (-1, 2))))
        for im in j["images"]:
            yield "R" + im["file_name"].split("_")[0].zfill(3), f.parent / "imgs" / im["file_name"], by[im["id"]]


def without_specks(teeth):
    """The drawing tool left some tiny outlines behind."""
    size = [abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1))) / 2 for _, p in teeth]
    return [t for t, s in zip(teeth, size) if s > 0.1 * np.median(size)]


def split(names):
    """{name: train, val or test}. A fifth is for the final test and a tenth for tuning."""
    order = sorted(names, key=lambda n: hashlib.sha256(n.encode()).hexdigest())
    return {n: "test" if i < len(order) // 5 else "val" if i < 3 * len(order) // 10 else "train" for i, n in enumerate(order)}


def prepare(path, teeth):
    """The X-ray as the model sees it, and [32, H, W] outlines in FDI order."""
    img = Image.open(path).convert("L")
    teeth = without_specks(teeth)
    fdi = number([(k, *((p.min(0) + p.max(0)) / 2)) for k, p in teeth])
    cut, (dx, dy) = check(img, corner=True)
    left, top, right, _ = box(cut)
    scale = WIDTH / (right - left)
    masks = np.zeros((32, HEIGHT, WIDTH), bool)
    for f, (_, p) in zip(fdi, teeth):
        big = Image.new("L", (WIDTH * FINE, HEIGHT * FINE))
        q = (p - [dx + left, dy + top]) * scale * FINE
        ImageDraw.Draw(big).polygon([tuple(v) for v in q], fill=255)
        masks[FDI.index(f)] = np.asarray(big.resize((WIDTH, HEIGHT), Image.BOX)) >= 128
    return cut.resize((WIDTH, HEIGHT), Image.LANCZOS, box=box(cut)), masks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    found = sorted(read_coco(a.data), key=lambda c: hashlib.sha256(c[0].encode()).hexdigest())
    if not found:
        raise SystemExit(f"no _annotations.coco.json under {a.data}. Unpack Secondpart.rar there first.")
    where = split([c[0] for c in found])
    count, dropped = defaultdict(int), {}
    for name, path, teeth in found:
        try:
            img, masks = prepare(path, teeth)
        except ValueError as e:
            dropped[name] = str(e)
            continue
        d = a.out / where[name] / name
        d.mkdir(parents=True, exist_ok=True)
        img.save(d / "view0.png")
        np.savez_compressed(d / "view0_masks.npz", masks=np.packbits(masks, axis=-1), fdi=FDI)
        (d / "view0.json").write_text(json.dumps(dict(real=True, jaws=["upper", "lower"])))
        count[where[name]] += 1
    print(f"kept {dict(count)}, dropped {dropped}")


if __name__ == "__main__":
    main()
