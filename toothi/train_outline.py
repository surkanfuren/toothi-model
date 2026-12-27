"""Teach the sharp outlines (outline.py), first from many X-rays, then from the few that were outlined carefully.

    python -m toothi.train_outline --many <Teeth Segmentation JSON> --careful data/xrays --out runs/real/outline.pt

--many is the Humans in the Loop set (598 X-rays, CC0, on Kaggle). Its outlines were drawn by trainees and are looser,
so they teach where teeth are and the careful ones teach where exactly the edge is. The first part needs a GPU (about
half an hour), the second also runs on a CPU (about 40 minutes). --start skips the first part.
"""
import argparse
import base64
import io
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from .check import box, check
from .data import MIRROR
from .labels import FDI
from .outline import Outliner, chances
from .real import number, read_coco, split, without_specks

H, W = 512, 960
# The Humans in the Loop set counts teeth 1 to 32, from the patient's upper right round to the lower right.
UNIVERSAL = [*range(18, 10, -1), *range(21, 29), *range(38, 30, -1), *range(41, 49)]


def draw(x, polygons):
    """Two layers of labels 1-32, because neighbouring teeth overlap in an X-ray. polygons: [(index, points)]"""
    lab = np.zeros((2, H, W), np.uint8)
    for i, p in polygons:
        m = Image.new("L", (W, H))
        ImageDraw.Draw(m).polygon([tuple(v) for v in p], fill=1)
        m = np.asarray(m) > 0
        free = lab[0] == 0
        lab[0][m & free] = i + 1
        lab[1][m & ~free & (lab[0] != i + 1)] = i + 1
    return x, lab


def many(root):
    for f in sorted(Path(root).glob("d2/ann/*.json")):  # the set holds every X-ray twice, once per folder
        img = Image.open(f.parent.parent / "img" / f.stem).convert("L")
        b, polygons = box(img), []
        for o in json.loads(f.read_text())["objects"]:
            if "points" not in o or not o["classTitle"].isdigit() or len(o["points"]["exterior"]) < 3:
                continue
            p = (np.array(o["points"]["exterior"], float) - b[:2]) * W / (b[2] - b[0])
            polygons.append((FDI.index(UNIVERSAL[int(o["classTitle"]) - 1]), p))
        if len(polygons) > 5:
            yield draw(np.asarray(img.resize((W, H), Image.LANCZOS, box=b)), polygons)


def careful(root, part="train"):
    """The same X-rays and the same split as real.py, so the test ones stay unseen."""
    found = list(read_coco(root))
    where = split([c[0] for c in found])
    for name, path, teeth in found:
        if where[name] != part:
            continue
        try:
            teeth = without_specks(teeth)
            fdi = number([(q, *((p.min(0) + p.max(0)) / 2)) for q, p in teeth])
        except ValueError:  # its teeth are named wrongly
            continue
        img, (dx, dy) = check(Image.open(path).convert("L"), corner=True)
        b = box(img)
        polygons = [(FDI.index(f), (p - [dx + b[0], dy + b[1]]) * W / (b[2] - b[0])) for f, (_, p) in zip(fdi, teeth)]
        yield draw(np.asarray(img.resize((W, H), Image.LANCZOS, box=b)), polygons)


def some(n, a, b):
    return torch.empty(n, 1, 1, 1).uniform_(a, b)


def blur(x, s):
    k = torch.exp(-0.5 * (torch.arange(-7, 8) / s) ** 2).to(x.device)
    k = k / k.sum()
    return F.conv2d(F.conv2d(F.pad(x, (7,) * 4, mode="replicate"), k[None, None, None]), k[None, None, :, None])


def vary(x, lab, device):
    """Turn, stretch and shift the X-rays, change their contrast and sharpness, add noise."""
    n, r = len(x), W / H
    x, lab = x.float()[:, None].to(device) / 255, lab.float().to(device)
    z, turn, tall = torch.empty(n).uniform_(-0.2, 0.2).exp(), torch.empty(n).uniform_(-0.1, 0.1), torch.empty(n).uniform_(-0.1, 0.1).exp()
    dx, dy = torch.empty(n).uniform_(-0.1, 0.1), torch.empty(n).uniform_(-0.12, 0.12)
    m = torch.stack([torch.stack([turn.cos() / z, -turn.sin() / z / r, dx], 1), torch.stack([turn.sin() / z * r, turn.cos() / z * tall, dy], 1)], 1)
    grid = F.affine_grid(m, (n, 1, H, W), align_corners=False).to(device)
    x, lab = F.grid_sample(x, grid, align_corners=False), F.grid_sample(lab, grid, mode="nearest", align_corners=False).round()
    index = torch.arange(1, 33, device=device)[None, :, None, None]
    y = ((lab[:, :1] == index) | (lab[:, 1:] == index)).float()
    if torch.rand(1) < 0.5:
        x, y = x.flip(-1), y.flip(-1)[:, MIRROR]
    to = lambda v: v.to(device)
    x = x.clamp(0, 1) ** to(some(n, 0.55, 1.7))
    x = torch.where(to(some(n, 0, 1)) < 0.35, blur(x, float(some(1, 0.4, 2))), x)
    x = torch.where(to(some(n, 0, 1)) < 0.4, x + to(some(n, 0.2, 1.3)) * (x - blur(x, float(some(1, 2, 6)))), x)
    across, down = torch.linspace(-1, 1, W, device=device), torch.linspace(-1, 1, H, device=device)[:, None]
    x = x * (1 + to(some(n, -0.25, 0.25)) * across + to(some(n, -0.25, 0.25)) * down)
    x = x + torch.randn_like(x) * to(some(n, 0, 0.05))
    lo, hi = torch.quantile(x.flatten(1)[:, ::7], torch.tensor([0.01, 0.99], device=device), dim=1)
    x = ((x - lo.view(-1, 1, 1, 1)) / (hi - lo).clamp(min=1e-4).view(-1, 1, 1, 1)).clamp(0, 1)
    return (x - x.mean((1, 2, 3), True)) / x.std((1, 2, 3), keepdim=True).clamp(min=1e-3), y


def loss_fn(out, y):
    p, there = out.sigmoid(), y.flatten(2).any(-1).float()
    dice = 1 - (2 * (p * y).sum((2, 3)) + 1) / (p.sum((2, 3)) + y.sum((2, 3)) + 1)
    return 10 * F.binary_cross_entropy_with_logits(out, y) + (dice * there).sum() / there.sum().clamp(min=1) + 0.1 * (dice * (1 - there)).mean()


def train(net, data, steps, batch, rate, keep, device):
    """Returns the running average of the network, which is steadier than its last state."""
    xs, labs = (torch.from_numpy(np.stack(v)) for v in zip(*data))
    net = net.to(device).to(memory_format=torch.channels_last).train()
    opt = torch.optim.AdamW(net.parameters(), rate, weight_decay=0.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, rate, total_steps=steps, pct_start=0.1)
    mean = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(keep), use_buffers=True)
    kind = torch.float16 if device == "cuda" else torch.bfloat16
    scaler, t0, order = torch.amp.GradScaler(enabled=device == "cuda"), time.time(), []
    for step in range(1, steps + 1):
        if len(order) < batch:
            order = torch.randperm(len(xs)).tolist()
        pick = [order.pop() for _ in range(min(batch, len(order)))]
        x, y = vary(xs[pick], labs[pick], device)
        with torch.autocast(device, kind):
            out = net(x.to(memory_format=torch.channels_last))
        loss = loss_fn(out.float(), y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        plan.step()
        mean.update_parameters(net)
        if step % 60 == 0 or step == steps:
            print(f"step {step} of {steps}: loss {loss.item():.3f}, {time.time() - t0:.0f} s", flush=True)
    return mean.module


@torch.no_grad()
def overlap(net, data, device):
    """Mean Dice per tooth."""
    from .data import normalise

    net.eval()
    got = []
    for x, lab in data:
        p = chances(net, torch.from_numpy(normalise(x)).float()[None, None].to(device)).cpu().numpy() > 0.5
        for i in np.unique(lab[lab > 0]) - 1:
            t = (lab == i + 1).any(0)
            got.append(2 * (p[i] & t).sum() / max(p[i].sum() + t.sum(), 1))
    return float(np.mean(got))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--many", type=Path)
    ap.add_argument("--start", type=Path, help="outline weights to start from, instead of --many")
    ap.add_argument("--careful", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, nargs=2, default=(4600, 420))
    a = ap.parse_args(argv)
    if (a.many is None) == (a.start is None):
        ap.error("give either --many or --start")
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = Outliner(pretrained=a.start is None)
    if a.start:
        net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(a.start, map_location="cpu", weights_only=True).items()})
    else:
        net = train(net, list(many(a.many)), a.steps[0], 8, 6e-4, 0.998, device)
    net = train(net, list(careful(a.careful)), a.steps[1], 4, 2.5e-4, 0.99, device)
    print("Dice per tooth on the held-back test X-rays: %.3f" % overlap(net, list(careful(a.careful, "test")), device))
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, a.out)


if __name__ == "__main__":
    main()
