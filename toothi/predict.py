"""From a panoramic X-ray to a 3D mouth.

    python -m toothi.predict --model best.pt --image xray.png --out mouth.glb
    python -m toothi.predict --model best.pt --test prepared/test --out scores.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from .check import check, frame
from .curved import decode
from .data import MIRROR, normalise
from .labels import FDI
from .metrics import evaluate
from .model import ToothNet
from .outline import Outliner, chances
from .panoramic import Geometry
from .shape import ToothShape, solids
from .train import pick_device
from .volume import Volume

SMALLEST = 250  # voxels of 0.4 x 0.4 x 0.5 mm, so 20 mm3. The smallest root left in a real jaw is about that; less is noise
SURE = 0.45     # below this, 7 of 10 teeth found in held-back X-rays were wrong


def load_model(path, device):
    """The 3D network from `path`, and the outline network from outline.pt in the same folder if it is there."""
    s = torch.load(path, map_location=device, weights_only=True)
    net = ToothNet(s["backbone"]).to(device)
    net.load_state_dict(s["net"])
    net.small = s["small"]
    net.shape = None
    if "shape" in s:
        net.shape = ToothShape().to(device)
        net.shape.load_state_dict(s["shape"])
    net.outline = None
    sharp = Path(path).with_name("outline.pt")
    if sharp.exists():
        net.outline = Outliner().to(device)
        net.outline.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(sharp, map_location=device, weights_only=True).items()})
    return net.eval()


def answers(net, x):
    """The network's view of the X-ray and of its mirror image, averaged. x: [1, 1, H, W]."""
    out = net(torch.cat([x, x.flip(-1)]))
    both = lambda a, b: (a + b) / 2
    return dict(occ=both(out["occ"][0], out["occ"][1].flip(-1)),
                cls=both(out["cls"][0].softmax(0), out["cls"][1].softmax(0).flip(-1)[MIRROR]),
                masks=both(out["masks"][0], out["masks"][1].flip(-1)[MIRROR]).sigmoid(),
                curve=out["curve"].mean(), zoom=out["zoom"].mean(), midline=both(out["midline"][0], -out["midline"][1]))


@torch.no_grad()
def predict(net, img, device, sharp=None):
    """Return (label Volume, {fdi: confidence 0..1}, labels in the X-ray's own frame [D, H, W], {fdi: chance [H, W]}).

    img is [256, 480] grey. `sharp` is the same X-ray at [512, 960], for the sharper outlines. Without it the 3D
    network's own outlines are used, which is right for simulated X-rays: the outline network never saw those."""
    x = torch.from_numpy(normalise(img)).float()[None, None].to(device)
    full = x.shape[-1]
    if net.small:
        x = torch.nn.functional.avg_pool2d(x, 2)[..., 8:232]
    out = answers(net, x)
    occ, masks = out["occ"][None], out["masks"][None]
    if net.small:  # back to full size before cutting, for smooth surfaces
        occ, masks = (torch.nn.functional.interpolate(v, scale_factor=2, mode="bilinear", align_corners=False) for v in (occ, masks))
    if net.outline is None:
        sharp = None
    if sharp is not None:
        fine = chances(net.outline, torch.from_numpy(normalise(sharp)).float()[None, None].to(device))
        masks = torch.nn.functional.avg_pool2d(fine, 2)[None]
        if net.small:
            masks = masks[..., 16:464]
    else:
        fine = masks[0]
    occ, masks, fine = occ[0].sigmoid().cpu().numpy(), masks[0].cpu().numpy(), fine.cpu().numpy()  # [D, H, W], [32, H, W]
    # Whose tooth is each spot? One answer knows depth but is coarse, the outlines are sharp.
    who, best = np.zeros(occ.shape, np.uint8), np.zeros(occ.shape, np.float32)
    for i in range(len(FDI)):
        c = torch.nn.functional.interpolate(out["cls"][i][None, None], size=occ.shape, mode="trilinear", align_corners=False)
        c = c[0, 0].cpu().numpy() * (masks[i] + 1e-3)
        who[c > best] = i
        np.maximum(best, c, out=best)
    sure = np.sqrt(best) * occ
    lab = np.zeros(occ.shape, np.uint8)
    confidence = {}
    for i, f in enumerate(FDI):
        m = biggest((occ > 0.5) & (who == i))
        if m.sum() < SMALLEST or sure[m].mean() < SURE:
            continue
        lab[m] = f
        confidence[f] = float(sure[m].mean())
    h, w = lab.shape[1:]
    middle, zoom = float(out["midline"]) * w, float(out["zoom"])
    if net.shape is not None:  # depth read from the X-ray does not hold on real X-rays, see shape.py
        outlines = np.stack([biggest(m > 0.5) if f in confidence else np.zeros((h, w), bool) for f, m in zip(FDI, masks)])
        lab = solids(net.shape, outlines, middle, zoom, device)
        confidence = {f: c for f, c in confidence.items() if (lab == f).any()}
    side = (full - w) // 2  # a half-size model does not look at the outer columns
    lab = np.pad(lab, ((0, 0), (0, 0), (side, side)))
    fine = {f: np.pad(fine[FDI.index(f)], ((0, 0), (side if sharp is None else 0,) * 2)) for f in confidence}
    geo = Geometry(width=full, height=h, pixel=0.4 / zoom, midline=middle)
    return decode(lab.transpose(1, 2, 0), float(out["curve"]), geo), confidence, lab, fine


def biggest(mask):
    """One tooth is one piece: the largest one."""
    parts, n = ndimage.label(mask)
    return parts == np.bincount(parts.ravel())[1:].argmax() + 1 if n else mask


def to_glb(vol, confidence, smooth_mm=0.45):
    """The .glb file as bytes. One named mesh per tooth ("16"), in mm, y up as glTF expects. `sure` rides along as extras."""
    import trimesh
    from skimage.measure import marching_cubes

    scene = trimesh.Scene()
    for f in sorted(confidence):
        box = ndimage.find_objects((vol.data == f).astype(np.int8))
        if not box:
            continue
        m = np.pad((vol.data[box[0]] == f).astype(np.float32), 4)
        m = ndimage.gaussian_filter(m, smooth_mm / vol.spacing)
        if m.max() <= 0.5:
            continue
        v, faces, normals, _ = marching_cubes(m, 0.5)
        v = (v - 4 + [s.start for s in box[0]]) * vol.spacing + vol.origin
        # patient right (+x here) goes to the viewer's left, up becomes +y, front becomes +z
        v = np.stack([-v[:, 0], v[:, 2], v[:, 1]], 1)
        mesh = trimesh.Trimesh(v, faces, process=False)
        if mesh.volume < 0:
            mesh.invert()
        mesh.metadata["sure"] = round(confidence[f], 3)
        scene.add_geometry(mesh, node_name=str(f), geom_name=str(f))
    return scene.export(file_type="glb")


def score_folder(net, root, device):
    rows = {}
    for d in sorted(p for p in Path(root).iterdir() if (p / "teeth.npz").exists()):
        z = np.load(d / "teeth.npz")
        info = json.loads((d / "view0.json").read_text())
        ok = [t for t in FDI if ("upper" if t < 30 else "lower") in info["jaws"] and t not in info.get("cut", ())]
        truth = Volume(np.where(np.isin(z["data"], ok), z["data"], 0).astype(np.uint8), z["spacing"], z["origin"])
        for f in sorted(d.glob("view*.png")):
            vol, *_ = predict(net, np.asarray(Image.open(f).convert("L")), device)
            vol.data[~np.isin(vol.data, ok)] = 0
            r = evaluate(vol, truth, arch=info["arch"])
            rows[f"{d.name}/{f.stem}"] = dict(r["mean"], missed=r["missed"], invented=r["invented"], teeth=r["teeth"])
    keys = ["iou", "dice", "assd_mm", "hd95_mm", "center_mm", "depth_mm", "in_view_mm"]
    mean = {}
    for k in keys:
        v = [r[k] for r in rows.values() if r[k] is not None]
        mean[k] = float(np.mean(v)) if v else None
    return dict(mean=mean, xrays=rows)


def score_outlines(net, root, device):
    """Real X-rays have no 3D truth. Compare the 3D result, seen from the front, with the drawn outlines."""
    rows = {}
    for f in sorted(p for p in Path(root).glob("*/view0.png") if not (p.parent / "teeth.npz").exists()):
        z = np.load(f.with_name("view0_masks.npz"))
        img = np.asarray(Image.open(f).convert("L"))
        truth = np.unpackbits(z["masks"], axis=-1, count=img.shape[1]).astype(bool)
        lab = predict(net, img, device)[2]
        got = np.stack([(lab == t).any(0) for t in FDI])
        there, found = truth.any((1, 2)), got.any((1, 2))
        dice = 2 * (got & truth).sum((1, 2)) / np.maximum(got.sum((1, 2)) + truth.sum((1, 2)), 1)
        any_got, any_truth = got.any(0), truth.any(0)
        rows[f.parent.name] = dict(
            teeth=int(there.sum()), dice=float(dice[there].mean()),
            right=int((there & (dice > 0.5)).sum()),  # right number in the right place
            invented=[t for t, a, b in zip(FDI, there, found) if b and not a],
            all_teeth_dice=float(2 * (any_got & any_truth).sum() / max(any_got.sum() + any_truth.sum(), 1)))
    n = max(len(rows), 1)
    return dict(mean=dict(xrays=len(rows), tooth_dice=sum(r["dice"] for r in rows.values()) / n,
                          right_share=sum(r["right"] for r in rows.values()) / max(sum(r["teeth"] for r in rows.values()), 1),
                          all_teeth_dice=sum(r["all_teeth_dice"] for r in rows.values()) / n,
                          invented=sum(len(r["invented"]) for r in rows.values())), xrays=rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--image", type=Path)
    ap.add_argument("--test", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if (a.image is None) == (a.test is None):
        ap.error("give either --image or --test")
    device = pick_device()
    net = load_model(a.model, device)
    if a.test:
        r = dict(scans=score_folder(net, a.test, device), real=score_outlines(net, a.test, device))
        a.out.write_text(json.dumps(r, indent=1))
        print(json.dumps({k: v["mean"] for k, v in r.items()}, indent=1))
    else:
        img = check(Image.open(a.image))
        vol, sure, *_ = predict(net, frame(img), device, frame(img, 2))
        a.out.write_bytes(to_glb(vol, sure))
        print(json.dumps({t: round(s, 2) for t, s in sure.items()}))


if __name__ == "__main__":
    main()
