"""Checks on an X-ray before the model sees it."""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import phantom  # noqa: E402
from toothi.check import HEIGHT, WIDTH, Unusable, check, few_teeth, frame  # noqa: E402
from toothi.panoramic import Geometry, fit_arch, simulate, to_uint8  # noqa: E402
from toothi.volume import centroids  # noqa: E402


@pytest.fixture(scope="module")
def xray():
    scan, teeth, _ = phantom.make(spacing=0.6)
    image = to_uint8(simulate(scan, teeth, Geometry(n_angles=1), fit_arch(centroids(teeth)))[0])
    # the drawn mouth has plain edges of its own, so cut those away before the tests add theirs
    return check(Image.fromarray(image).convert("L").resize((960, 512), Image.BICUBIC)).convert("L")


def test_xray_passes_and_fits(xray):
    assert frame(check(xray)).shape == (HEIGHT, WIDTH)


def test_borders_are_removed(xray):
    x = xray
    big = Image.new("L", (x.width + 400, x.height + 300), 0)
    big.paste(x, (200, 150))
    got = check(big)
    assert abs(got.width - x.width) < 12 and abs(got.height - x.height) < 12


def test_white_frame_is_removed(xray):
    x = xray
    big = Image.new("L", (x.width + 200, x.height + 260), 0)
    big.paste(255, (0, 80, big.width, 180 + x.height))
    big.paste(x, (100, 130))
    got = check(big)
    assert abs(got.width - x.width) < 12 and abs(got.height - x.height) < 12


def test_16_bit_file_passes(xray):
    a = np.asarray(xray).astype(np.uint16) * 200
    check(Image.fromarray(a))


def bad(kind, x):
    rng = np.random.default_rng(0)
    if kind == "blank":
        return Image.new("L", (1000, 500), 90)
    if kind == "small":
        return x.resize((400, 200))
    if kind == "square":
        return x.resize((900, 900))
    if kind == "blurred":
        return x.resize((40, 20)).resize((960, 440), Image.BICUBIC)
    if kind == "flat":
        return x.point(lambda v: 100 + v // 10)
    # patches of colour, as in a photo
    return Image.fromarray(rng.integers(0, 255, (11, 24, 3), np.uint8)).resize((960, 440), Image.BICUBIC)


@pytest.mark.parametrize("kind", ["blank", "small", "square", "blurred", "flat", "colour"])
def test_unusable_images_are_refused(kind, xray):
    with pytest.raises(Unusable):
        check(bad(kind, xray))


def test_too_few_teeth():
    with pytest.raises(Unusable):
        few_teeth({11: 0.9, 12: 0.8, 13: 0.3})
