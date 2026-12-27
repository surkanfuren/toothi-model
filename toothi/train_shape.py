"""Teach ToothShape (shape.py) from the prepared real scans, then store it inside a trained model.

    python -m toothi.train_shape --data prepared --model best.pt --out best-with-shapes.pt

Needs no GPU: about half an hour on four processor cores.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .labels import FDI
from .shape import D, H, W, ToothShape, window


def collect(root):
    """Every whole tooth in every view: its window, true solid, number and place."""
    rows = []
    for f in sorted(Path(root).glob("*/view*_curved.npz")):
        base = str(f)[:-len("_curved.npz")]
        info = json.loads(Path(base + ".json").read_text())
        outlines = np.unpackbits(np.load(base + "_masks.npz")["masks"], axis=-1, count=480).astype(bool)
        lab = np.pad(np.load(f)["labels"].transpose(2, 0, 1), ((0, 0), (H, H), (W, W)))
        for i, t in enumerate(FDI):
            if t in info.get("cut", ()) or ("upper" if t < 30 else "lower") not in info["jaws"] or outlines[i].sum() < 60:
                continue
            own, others, x, y, r0, c0 = window(outlines, i, 0.0)  # these views have the mouth in the middle
            solid = lab[:, r0 + H:r0 + 2 * H, c0 + W:c0 + 2 * W] == t
            if solid.sum() < 250:
                continue
            if t // 10 in (2, 3):
                solid = solid[..., ::-1]
            rows.append((np.packbits(own), np.packbits(others), np.packbits(solid), x, y, t % 10 - 1, t < 30))
    return [np.array(v) for v in zip(*rows)]


def batch(teeth, i):
    bits = lambda v, *s: torch.from_numpy(np.unpackbits(v, axis=1, count=int(np.prod(s))).reshape(len(v), *s)).float()
    own, others, solid, x, y, kind, upper = (v[i] for v in teeth)
    return (bits(own, H, W), bits(others, H, W), bits(solid, D, H, W), torch.from_numpy(x).float(), torch.from_numpy(y).float(),
            torch.from_numpy(kind).long(), torch.from_numpy(upper).float())


def vary(own, others, solid, x, y, kind, upper):
    """Other sizes and positions, and outlines as imperfect as the ones the first network draws."""
    n = len(own)
    zoom = torch.exp(torch.empty(n).uniform_(-0.3, 0.12))
    th = torch.zeros(n, 2, 3)
    th[:, 0, 0] = th[:, 1, 1] = 1 / zoom
    v = F.grid_sample(torch.cat([own[:, None], others[:, None], solid], 1),
                      F.affine_grid(th, (n, 1, H, W), align_corners=False), mode="nearest", align_corners=False)
    own, others, solid = v[:, 0], v[:, 1], v[:, 2:]
    soft = own[:, None]
    for _ in range(2):
        soft = F.avg_pool2d(F.pad(soft, (1, 1, 1, 1)), 3, 1)
    waves = F.interpolate(torch.randn(n, 1, H // 6, W // 6 + 1), size=(H, W), mode="bicubic", align_corners=False)
    waves = waves * torch.empty(n, 1, 1, 1).uniform_(0, 0.45) + torch.empty(n, 1, 1, 1).uniform_(-0.12, 0.12)
    own = ((soft + waves > 0.5) & (soft > 0.02)).float()[:, 0]
    return (own, others * (1 - own), solid * own[:, None],
            x * zoom + 3 * torch.randn(n), y * zoom + 8 * torch.randn(n), kind, upper, zoom)


def loss_fn(out, solid, own):
    w = own[:, None]
    bce = (F.binary_cross_entropy_with_logits(out, solid, reduction="none") * w).sum() / (w.sum() * D)
    p = out.sigmoid() * w
    dice = (2 * (p * solid).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + solid.sum((1, 2, 3)) + 1)
    return 4 * bce + (1 - dice).mean()


@torch.no_grad()
def overlap(net, teeth):
    """Mean overlap (IoU) with the true solids, for upper and lower teeth."""
    net.eval()
    got = []
    for j in range(0, len(teeth[0]), 64):
        own, others, solid, *where = batch(teeth, np.arange(j, min(j + 64, len(teeth[0]))))
        p, t = (net(own, others, *where, torch.ones(len(own))) > 0) & (own[:, None] > 0), solid > 0
        got.append((p & t).sum((1, 2, 3)) / (p | t).sum((1, 2, 3)))
    net.train()
    got, upper = torch.cat(got).numpy(), teeth[-1]
    return float(got[upper].mean()), float(got[~upper].mean())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=3600)
    a = ap.parse_args(argv)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    teeth, held = collect(a.data / "train"), collect(a.data / "val")
    jaws = [np.flatnonzero(teeth[-1]), np.flatnonzero(~teeth[-1])]  # few scans show the upper jaw, so take both evenly
    net = ToothShape()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.steps, pct_start=0.1)
    for step in range(1, a.steps + 1):
        pick = np.concatenate([rng.choice(j, n) for j, n in zip(jaws, (11, 13)) if len(j)])
        own, others, solid, *where = vary(*batch(teeth, pick))
        loss = loss_fn(net(own, others, *where), solid, own)
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
        if step % 400 == 0 or step == a.steps:
            print("step %d: loss %.3f, overlap upper %.3f, lower %.3f" % (step, loss.item(), *overlap(net, held)), flush=True)
    s = torch.load(a.model, map_location="cpu", weights_only=True)
    s["shape"] = {k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}
    torch.save(s, a.out)


if __name__ == "__main__":
    main()
