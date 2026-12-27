"""The sharp outlines: numbers survive the mirror, contours land where the tooth is, both training sets are read alike."""
import json

import numpy as np
import torch
from PIL import Image

from toothi.data import MIRROR
from toothi.labels import FDI
from toothi.outline import Outliner, chances, polygon
from toothi.train_outline import H, W, draw, loss_fn, many, train, vary


def test_contour_is_at_the_tooths_edge():
    chance = np.zeros((512, 960), np.float32)
    chance[100:200, 300:360] = 1
    x, y = np.array(polygon(chance)).T
    assert np.allclose([x.min(), x.max(), y.min(), y.max()], [150, 180, 50, 100], atol=0.3)
    assert polygon(np.zeros((512, 960))) == []


def test_mirrored_xray_gives_mirrored_teeth():
    net = Outliner().eval()
    x = torch.randn(1, 1, 64, 96)
    with torch.no_grad():
        a, b = chances(net, x), chances(net, x.flip(-1))
    assert a.shape == (32, 64, 96) and torch.allclose(a, b.flip(-1)[MIRROR], atol=1e-4)


def test_training_data_and_one_step(tmp_path):
    (tmp_path / "d2/ann").mkdir(parents=True)
    (tmp_path / "d2/img").mkdir()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (512, 960), np.uint8)).save(tmp_path / "d2/img/1.png")
    square = lambda k: [[60 + 100 * k, 100], [120 + 100 * k, 100], [120 + 100 * k, 200], [60 + 100 * k, 200]]
    objects = [dict(classTitle=str(k + 1), points=dict(exterior=square(k), interior=[])) for k in range(8)]
    (tmp_path / "d2/ann/1.png.json").write_text(json.dumps(dict(objects=objects)))
    (x, lab), = many(tmp_path)
    assert x.shape == (H, W) and lab[0, 150, 90] == FDI.index(18) + 1 and lab[0, 150, 790] == FDI.index(11) + 1
    _, over = draw(x, [(0, square(0)), (1, [[90, 100], [150, 100], [150, 200], [90, 200]])])
    assert over[0, 150, 100] == 1 and over[1, 150, 100] == 2  # both teeth are kept where they overlap
    a, y = vary(torch.from_numpy(x)[None], torch.from_numpy(lab)[None], "cpu")
    assert a.shape == (1, 1, H, W) and y.shape == (1, 32, H, W) and y.any()
    assert torch.isfinite(loss_fn(torch.randn_like(y), y))
    assert isinstance(train(Outliner(), [(x, lab)], 1, 1, 1e-4, 0.9, "cpu"), Outliner)
