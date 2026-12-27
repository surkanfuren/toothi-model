"""Numbering and preparing real X-rays with drawn outlines."""
import json

import numpy as np
import pytest
from PIL import Image

from toothi import real
from toothi.labels import FDI

NAME = {v: k for k, v in real.TYPES.items()}


def layout(missing=()):
    """Tooth centres on two smile-shaped rows in a 1024 x 512 picture, as {fdi: (x, y)}."""
    out = {}
    for t in FDI:
        if t not in missing:
            side = -1 if t // 10 in (1, 4) else 1
            u = side * (t % 10 - 0.5) / 8
            out[t] = (512 + 300 * u, (290 if t > 30 else 220) - 50 * u * u)
    return out


@pytest.mark.parametrize("missing", [(), (18, 28, 38, 48), (15, 25, 36, 46, 47), (12, 32)])
def test_numbers_follow_type_and_place(missing):
    want = layout(missing)
    assert real.number([(t % 10, *p) for t, p in want.items()]) == list(want)


def test_one_missing_front_tooth_is_refused():
    """2 1 2: the names alone don't say whether the 1 is on the right or the left."""
    with pytest.raises(ValueError, match="out of order"):
        real.number([(t % 10, *p) for t, p in layout((11,)).items()])


def test_wrong_names_are_refused():
    teeth = [(t % 10, *p) for t, p in layout().items()]
    teeth[4] = (3, *teeth[4][1:])  # 15 named as a second canine
    with pytest.raises(ValueError, match="out of order"):
        real.number(teeth)


def test_outlines_stay_on_their_teeth_when_borders_are_cut(tmp_path):
    rng = np.random.default_rng(0)
    img = np.zeros((512, 1024), np.uint8)
    img[40:480, 90:930] = rng.integers(40, 90, (440, 840))
    images, notes = [dict(id=0, file_name="7_jpg.x.png")], []
    for t, (x, y) in layout().items():
        x, y = round(x), round(y)
        img[y - 25:y + 25, x - 14:x + 14] = 220
        box = [x - 14, y - 25, x + 14, y - 25, x + 14, y + 25, x - 14, y + 25]
        notes.append(dict(image_id=0, category_id=t % 10, segmentation=[box]))
    (tmp_path / "in" / "imgs").mkdir(parents=True)
    Image.fromarray(img).save(tmp_path / "in" / "imgs" / "7_jpg.x.png")
    (tmp_path / "in" / "_annotations.coco.json").write_text(json.dumps(dict(
        images=images, annotations=notes, categories=[dict(id=i, name=n) for i, n in NAME.items()])))
    real.main(["--data", str(tmp_path / "in"), "--out", str(tmp_path / "out")])
    d = tmp_path / "out" / "train" / "R007"
    shown = np.asarray(Image.open(d / "view0.png"))
    masks = np.unpackbits(np.load(d / "view0_masks.npz")["masks"], axis=-1, count=480).astype(bool)
    assert shown.shape == (256, 480) and masks.any((1, 2)).all()
    assert (shown[masks.any(0)] > 150).mean() > 0.93
    assert (shown[~masks.any(0)] > 150).mean() < 0.02
