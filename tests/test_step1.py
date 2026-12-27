import json
import shutil
import subprocess
import sys

import numpy as np
import pytest
import phantom
from scipy import ndimage

from toothi.labels import FDI, whole_teeth
from toothi.metrics import evaluate
from toothi.panoramic import Geometry, arch_points, fit_arch, simulate
from toothi.volume import Volume, centroids, left_right_ok
from toothi.curved import decode, encode


@pytest.fixture(scope="module")
def mouth():
    return phantom.make()


@pytest.fixture(scope="module")
def xray(mouth):
    return simulate(mouth[0], mouth[1])


def test_arch_matches_the_known_curve(mouth):
    arch = fit_arch(centroids(mouth[1]))
    assert abs(arch["a"] + 0.022) < 0.001 and abs(arch["x0"]) < 0.5 and abs(arch["c"]) < 0.7


def test_each_tooth_lands_in_its_own_column(mouth, xray):
    _, _, centers = mouth
    _, masks, info = xray
    geo = Geometry()
    p, _ = arch_points(info["arch"], geo)
    p = p + [info["arch"]["x0"], info["arch"]["c"]]
    assert set(masks) == set(centers)
    for f, c in centers.items():
        want = np.argmin(np.linalg.norm(p - c, axis=1))
        got = np.argwhere(masks[f])[:, 1].mean()
        assert abs(got - want) * geo.pixel < 1.0, f


def test_patient_right_is_image_left_and_upper_is_up(xray):
    _, masks, _ = xray
    pos = {f: np.argwhere(m).mean(0) for f, m in masks.items()}
    assert pos[16][1] < pos[11][1] < pos[21][1] < pos[26][1]
    assert pos[46][1] < pos[41][1] < pos[31][1]
    assert pos[11][0] < pos[41][0]


def test_attenuation_of_a_tooth_matches_beer_lambert(mouth):
    """Removing tooth 46 must change the image by its thickness times its extra density."""
    scan, teeth, centers = mouth
    arch = fit_arch(centroids(teeth))
    geo = Geometry(n_angles=1, tilt_deg=0)
    without = Volume(np.where(teeth.data == 46, 40, scan.data).astype(np.float32), scan.spacing, scan.origin)
    diff = simulate(scan, teeth, geo, arch)[0] - simulate(without, teeth, geo, arch)[0]
    p, _ = arch_points(arch, geo)
    col = np.argmin(np.linalg.norm(p + [arch["x0"], arch["c"]] - centers[46], axis=1))
    row = round((geo.height - 1) / 2 + (arch["z"] + 4) / geo.pixel)  # 4 mm below the bite: crown
    expected = 10.4 * 0.02 * (2600 - 40) / 1000  # 10.4 mm thick crown
    assert diff[row, col] == pytest.approx(expected, rel=0.08)


def test_arch_height_ignores_uneven_tooth_counts(mouth):
    c = {f: p for f, p in centroids(mouth[1]).items() if f not in (31, 32, 33, 34, 35)}
    assert abs(fit_arch(c)["z"]) < 1.0


def test_blur_grows_away_from_the_arch(mouth):
    arch = fit_arch(centroids(mouth[1]))

    def spread(depth):
        d = np.full(mouth[0].data.shape, -1000, np.float32)
        v = Volume(d, mouth[0].spacing, mouth[0].origin)
        i, j, k = np.round(v.to_voxel([arch["x0"], arch["c"] + depth, arch["z"]])).astype(int)
        d[i - 1:i + 2, j - 1:j + 2, k - 1:k + 2] = 3000
        im, _, _ = simulate(v, mouth[1], Geometry(tilt_deg=0), arch)
        col = im.sum(0)
        x = np.arange(len(col))
        mid = (col * x).sum() / col.sum()
        return np.sqrt((col * (x - mid) ** 2).sum() / col.sum())

    assert spread(-18) > 2 * spread(0)


def test_perfect_prediction(mouth):
    r = evaluate(mouth[1], mouth[1], align=False)
    assert r["mean"]["iou"] == 1 and r["mean"]["assd_mm"] == 0 and not r["missed"] and not r["invented"]


def test_known_depth_shift(mouth):
    t = mouth[1]
    arch = fit_arch(centroids(t))
    p = Volume(np.roll(t.data, 5, axis=1), t.spacing, t.origin)  # 2 mm forward
    r = evaluate(p, t, align=False, arch=arch)
    assert r["teeth"][11]["center_mm"] == pytest.approx(2, abs=0.01)
    assert r["teeth"][11]["depth_mm"] == pytest.approx(2, abs=0.1)
    assert r["teeth"][11]["in_view_mm"] < 0.4
    assert evaluate(p, t, align=True)["mean"]["iou"] > 0.98


def test_alignment_undoes_a_turn_but_not_a_size_error(mouth):
    t = mouth[1]
    th = np.deg2rad(8)
    m = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    c = np.array(t.data.shape) / 2
    p = Volume(ndimage.affine_transform(t.data, m, c - m @ c, order=0), t.spacing, t.origin)
    assert evaluate(p, t, align=False)["mean"]["iou"] < 0.6
    assert evaluate(p, t, align=True)["mean"]["iou"] > 0.9
    big = Volume(t.data, t.spacing * 1.15, t.origin)
    assert evaluate(big, t, align=True)["mean"]["iou"] < 0.75


def test_missed_and_invented_teeth(mouth):
    t = mouth[1]
    d = t.data.copy()
    d[d == 11] = 0
    d[d == 27] = 28
    r = evaluate(Volume(d, t.spacing, t.origin), t, align=False)
    assert r["missed"] == [11, 27] and r["invented"] == [28]
    assert r["mean"]["iou"] == pytest.approx((len(r["teeth"]) - 2) / len(r["teeth"]))


def test_pulp_joins_its_tooth():
    out = whole_teeth(np.array([0, 1, 7, 11, 111, 148, 60, 160], np.int16))
    assert out.tolist() == [0, 0, 0, 11, 11, 48, 0, 0]


def test_left_right_check(mouth):
    c = centroids(mouth[1])
    assert left_right_ok(c)
    assert left_right_ok({f: p * [-1, 1, 1] for f, p in c.items()}) is False


def test_prepare_end_to_end(mouth, tmp_path):
    """Files stored in LAS, like ToothFairy3, plus one mirrored scan that must be dropped."""
    import nibabel as nib

    scan, teeth, _ = mouth
    root = tmp_path / "data"
    (root / "imagesTr").mkdir(parents=True)
    (root / "labelsTr").mkdir()
    names = {"background": 0, **{f"tooth {f}": f for f in FDI}}
    (root / "dataset.json").write_text(json.dumps({"labels": names}))
    s = scan.spacing[0]
    las = np.diag([-s, s, s, 1.0])
    for case, flip in (("F001", False), ("F002", True)):
        for vol, name in ((scan, f"imagesTr/{case}_0000"), (teeth, f"labelsTr/{case}")):
            d = vol.data if flip else vol.data[::-1]
            nib.save(nib.Nifti1Image(d.astype(np.int16), las), root / f"{name}.nii.gz")
    out = tmp_path / "out"
    subprocess.run([sys.executable, "-m", "toothi.prepare", "--data", root, "--out", out, "--views", "2"], check=True)
    rows = {r["case"]: r for r in json.loads((out / "report.json").read_text())}
    assert "swapped" in rows["F002"]["dropped"]
    assert "dropped" not in rows["F001"] and rows["F001"]["jaws"] == ["upper", "lower"]
    d = out / rows["F001"]["split"] / "F001"
    z = np.load(d / "view1_masks.npz")
    masks = np.unpackbits(z["masks"], axis=-1, count=480).astype(bool)
    assert masks[FDI.index(11)].any() and not masks[FDI.index(36)].any()
    assert (d / "view0.png").exists() and (d / "teeth.npz").exists()

    # The same data still zipped gives the same result.
    zipped = shutil.make_archive(str(tmp_path / "scans"), "zip", tmp_path, "data")
    again = tmp_path / "again"
    subprocess.run([sys.executable, "-m", "toothi.prepare", "--data", zipped, "--out", again, "--views", "2"], check=True)
    assert (again / "report.json").read_text() == (out / "report.json").read_text()
    for f in sorted(d.iterdir()):
        assert f.read_bytes() == (again / d.relative_to(out) / f.name).read_bytes() or f.suffix == ".npz"


def test_curved_target_bends_back_to_the_same_mouth(mouth):
    """Upper limit on accuracy set by the storage format itself."""
    arch = fit_arch(centroids(mouth[1]))
    back = decode(encode(mouth[1], arch, Geometry()), arch["a"])
    r = evaluate(back, mouth[1])
    print(r["mean"])
    assert r["mean"]["iou"] > 0.88 and r["mean"]["assd_mm"] < 0.25 and not r["missed"]


def test_a_lost_root_tip_is_fine_but_a_cut_tooth_is_not():
    from toothi.prepare import whole_ids

    d = np.zeros((30, 30, 40), np.uint8)
    for t, x, top in ((11, 2, 38), (12, 12, 48), (13, 22, 60)):  # cones, 40 high at most
        for z in range(10, 40):
            r = 4 * min(1, (top - z) / 25)
            if r > 0:
                d[int(x + 3 - r):int(x + 4 + r), int(15 - r):int(16 + r), z] = t
    assert (d[:, :, -1] == 12).any() and (d[:, :, -1] == 13).any()
    assert whole_ids(Volume(d, np.ones(3), np.zeros(3))) == [11, 12]


def test_a_crown_goes_to_its_tooth_and_a_bridge_over_a_gap_to_none():
    from toothi.labels import add_crowns

    d = np.zeros((40, 12, 30), np.int16)
    d[2:10, 2:10, 2:15] = 45                    # a ground-down tooth
    d[1:11, 1:11, 15:21] = 9                    # and its crown
    d[14:24, 1:11, 15:21] = 8                   # a bridge over the gap
    d[27:35, 2:10, 2:15] = 47
    d[26:36, 1:11, 15:21] = 8                   # carried by this tooth
    t = add_crowns(whole_teeth(d), d, np.ones(3) * 0.5)
    assert (t[1:11, 1:11, 15:21] == 45).all() and (t[26:36, 1:11, 15:21] == 47).all()
    assert not t[16:22, :, :].any()
