"""Does the training code run, save, resume and produce a 3D file? Uses a tiny run, so it says nothing about accuracy."""
import json
import shutil

import numpy as np
import pytest
import torch
from PIL import Image

import phantom
from toothi import predict, train, train_shape
from toothi.curved import DEPTHS, encode
from toothi.data import INDEX, MIRROR, Views
from toothi.labels import FDI
from toothi.model import DEPTH, ToothNet, loss_fn
from toothi.panoramic import Geometry, fit_arch, simulate, to_uint8
from toothi.volume import centroids


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp("prepared")
    scan, teeth, _ = phantom.make(spacing=0.6)
    arch = fit_arch(centroids(teeth))
    d = root / "train" / "X1"
    d.mkdir(parents=True)
    image, masks, info = simulate(scan, teeth, Geometry(n_angles=1), arch)
    stack = np.stack([masks.get(f, np.zeros(image.shape, bool)) for f in FDI])
    for v in range(2):
        Image.fromarray(to_uint8(image)).save(d / f"view{v}.png")
        np.savez_compressed(d / f"view{v}_masks.npz", masks=np.packbits(stack, axis=-1), fdi=FDI)
        np.savez_compressed(d / f"view{v}_curved.npz", labels=encode(teeth, arch, Geometry()))
        (d / f"view{v}.json").write_text(json.dumps(dict(info, jaws=["upper", "lower"])))
    np.savez_compressed(d / "teeth.npz", data=teeth.data, spacing=teeth.spacing, origin=teeth.origin)
    for s in ("val", "test"):
        shutil.copytree(root / "train", root / s)
    return root


def test_depth_settings_agree():
    assert DEPTH == len(DEPTHS)


def test_mirror_swaps_sides():
    assert [FDI[MIRROR[FDI.index(t)]] for t in (11, 26, 38, 41)] == [21, 16, 48, 31]


def test_mirrored_sample_stays_consistent(prepared):
    data = Views(prepared / "train", True)
    seen = set()
    for i in range(12):
        torch.manual_seed(i)
        y = data[0]
        flipped = not y["masks"][FDI.index(36)].any() and y["masks"][FDI.index(46)].any()
        seen.add(bool(flipped))
        for f in (11, 26, 43):  # the 3D labels must follow the outlines through a flip
            m3 = (y["curved"] == INDEX[f]).any(0)
            m2 = y["masks"][FDI.index(f)] > 0
            assert (m3 & ~m2).float().mean() < 0.002 and m3.any()
        assert 0.6 < y["zoom"] < 1.2
        assert (y["masks"][FDI.index(16)].nonzero()[:, 1].float().mean()
                < y["masks"][FDI.index(26)].nonzero()[:, 1].float().mean())
    assert seen == {True, False}


def test_outline_only_batch_teaches_number_and_place_but_no_depth():
    torch.manual_seed(0)
    net = ToothNet("resnet18")
    out = net(torch.randn(2, 1, 64, 64))
    y = dict(masks=torch.zeros(2, 32, 64, 64), tooth_ok=torch.ones(2, 32),
             curved=torch.zeros(2, DEPTH, 64, 64, dtype=torch.long), voxel_ok=torch.ones(2, 1, 64, 64),
             curve=torch.full((2,), -0.022), zoom=torch.ones(2), midline=torch.zeros(2), has3d=torch.zeros(2))
    loss, parts = loss_fn(out, y)
    assert set(parts) == {"outline", "real_shape", "real_number"} and torch.isfinite(loss)
    y["masks"][:, 3, 20:40, 20:40] = 1
    right, wrong = (dict(out, cls=torch.zeros_like(out["cls"]).index_fill_(1, torch.tensor([i]), 9.0)) for i in (3, 4))
    assert loss_fn(right, y)[1]["real_number"] < 0.1 < 5 < loss_fn(wrong, y)[1]["real_number"]
    y["masks"][:] = 0
    y["has3d"][:] = 1  # labelled in 3D but with no teeth: still finite
    assert torch.isfinite(loss_fn(out, y)[0])


def test_train_resume_and_predict(prepared, tmp_path, monkeypatch):
    base = ["--data", str(prepared), "--out", str(tmp_path / "run"), "--batch", "2", "--backbone", "resnet18",
            "--no-pretrained", "--workers", "0", "--epochs", "2"]
    real, calls = train.validate, []

    def once(*a):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt  # the session dies in epoch 2
        return real(*a)

    monkeypatch.setattr(train, "validate", once)
    with pytest.raises(KeyboardInterrupt):
        train.main(base)
    monkeypatch.setattr(train, "validate", real)
    train.main(base)
    log = json.loads((tmp_path / "run" / "log.json").read_text())
    assert [r["epoch"] for r in log] == [1, 2]
    predict.main(["--model", str(tmp_path / "run" / "best.pt"), "--test", str(prepared / "test"),
                  "--out", str(tmp_path / "scores.json")])
    assert len(json.loads((tmp_path / "scores.json").read_text())["scans"]["xrays"]) == 2


def test_glb_names_and_size(tmp_path):
    import trimesh

    _, teeth, _ = phantom.make(spacing=0.6)
    (tmp_path / "m.glb").write_bytes(predict.to_glb(teeth, {11: 0.9, 26: 0.4}))
    s = trimesh.load(tmp_path / "m.glb")
    assert set(s.geometry) == {"11", "26"}
    assert s.geometry["26"].metadata["sure"] == 0.4
    true = (teeth.data == 26).sum() * 0.6**3
    assert s.geometry["26"].volume == pytest.approx(true, rel=0.12)
    assert s.geometry["11"].centroid[0] < 0 < s.geometry["26"].centroid[0]  # patient's right on viewer's left


def test_zoomed_and_shifted_target_still_gives_the_same_mouth():
    """The true zoom and midline must undo what reframe did, or real X-rays come out the wrong size."""
    from toothi.curved import decode
    from toothi.data import reframe
    from toothi.metrics import evaluate

    _, teeth, _ = phantom.make(spacing=0.5)
    arch = fit_arch(centroids(teeth))
    lab = encode(teeth, arch, Geometry()).transpose(2, 0, 1)
    lab, _ = reframe([lab, lab], 0.8, 1.0, 15.0, -8.0)
    back = decode(lab.transpose(1, 2, 0), arch["a"], Geometry(pixel=0.4 / 0.8, midline=15.0))
    m = evaluate(back, teeth)["mean"]
    assert m["iou"] > 0.83 and m["center_mm"] < 0.25


def test_small_mode_predicts_in_full_size():
    """A half-size model must still answer in the full 480 x 256 frame, or outlines land in the wrong place."""
    torch.manual_seed(0)
    net = ToothNet("resnet18").eval()
    net.small, net.shape, net.outline = True, None, None
    seen = {}

    def fake(x):
        seen["shape"] = tuple(x.shape)
        n, _, h, w = x.shape
        occ = torch.full((n, DEPTH, h, w), -9.0)
        occ[:, 20:36, 40:60, 100:110] = 9
        cls = torch.zeros(n, 32, 8, h // 2, w // 2)
        cls[:, FDI.index(11)] = 9
        occ[1], cls[1] = occ[1].flip(-1), cls[1].flip(-1)[MIRROR]  # the second one is the mirror image
        return dict(occ=occ, cls=cls, masks=occ[:, 25:26].repeat(1, 32, 1, 1), curve=torch.full((n,), -0.022), zoom=torch.ones(n), midline=torch.zeros(n))

    net.forward = fake
    _, sure, lab, _ = predict.predict(net, np.random.default_rng(0).integers(0, 255, (256, 480)), "cpu")
    assert seen["shape"] == (2, 1, 128, 224) and lab.shape == (DEPTH, 256, 480) and set(sure) == {11}
    rows, cols = np.nonzero((lab == 11).any(0))
    assert abs(rows.mean() - 99.5) < 1 and abs(cols.mean() - (16 + 209.5)) < 1


def test_shapes_land_where_the_teeth_are(prepared):
    """If the shape network answers perfectly, every tooth must come back in place, on both sides of the mouth."""
    from toothi.shape import solids

    v = prepared / "train" / "X1" / "view0"
    truth = np.load(f"{v}_curved.npz")["labels"].transpose(2, 0, 1)
    outlines = np.stack([(truth == t).any(0) for t in FDI])
    teeth = train_shape.collect(prepared / "train")
    n = len(teeth[0]) // 2
    known = train_shape.batch(teeth, np.arange(n))

    def perfect(own, others, x, y, kind, upper, zoom):
        off = [float((known[0][i] - own[0]).abs().sum() + (known[3][i] - x[0]).abs()) if known[5][i] == kind[0] and known[6][i] == upper[0] else 1e9
               for i in range(n)]
        return known[2][[int(np.argmin(off))]] * 18 - 9

    back = solids(perfect, outlines, 0.0, 1.0)
    whole = np.isin(truth, FDI) & outlines.any(0)
    assert (back == truth)[whole].mean() > 0.97


def test_learn_shapes_and_store_them(prepared, tmp_path):
    torch.manual_seed(0)
    net = ToothNet("resnet18")
    torch.save(dict(backbone="resnet18", small=False, net=net.state_dict()), tmp_path / "a.pt")
    train_shape.main(["--data", str(prepared), "--model", str(tmp_path / "a.pt"), "--out", str(tmp_path / "b.pt"), "--steps", "2"])
    assert predict.load_model(tmp_path / "b.pt", "cpu").shape is not None
    assert predict.load_model(tmp_path / "a.pt", "cpu").shape is None
