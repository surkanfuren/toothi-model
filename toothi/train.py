"""Train ToothNet. Stops before Kaggle's session limit and carries on from the last save.

    python -m toothi.train --data prepared --out runs/first --hours 11
"""
import argparse
import json
import time
from pathlib import Path

import torch

from .data import Views
from .model import ToothNet, loss_fn


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@torch.no_grad()
def validate(net, loader, device):
    """Overlap (Dice) of outlines and of depth-resolved shape on scans kept out of training."""
    net.eval()
    s = torch.zeros(4)
    right = seen = 0
    for y in loader:
        y = {k: v.to(device) for k, v in y.items()}
        out = net(y["image"])
        ok = y["tooth_ok"][:, :, None, None] > 0
        for i, (p, t, w) in enumerate(((out["masks"] > 0, y["masks"] > 0, ok),
                                       (out["occ"] > 0, y["curved"] > 0,
                                        (y["voxel_ok"] * y["has3d"][:, None, None, None]) > 0))):
            s[2 * i] += 2 * (p & t & w).sum().cpu()
            s[2 * i + 1] += ((p & w).sum() + (t & w).sum()).cpu()
        small = y["curved"][:, 3::7, ::2, ::2]
        keep = (small > 0) & (y["voxel_ok"][:, :, ::2, ::2] > 0)
        right += ((out["cls"].argmax(1) + 1 == small) & keep).sum().item()
        seen += keep.sum().item()
    return dict(outline_dice=float(s[0] / s[1].clamp(min=1)), shape_dice=float(s[2] / s[3].clamp(min=1)),
                number_right=right / max(seen, 1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--hours", type=float, default=11)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--backbone", default="resnet34")
    ap.add_argument("--small", action="store_true", help="half size, for a computer without a strong GPU")
    ap.add_argument("--start", type=Path, help="begin from this model instead of from scratch")
    ap.add_argument("--no-pretrained", action="store_true")
    a = ap.parse_args(argv)
    device, began = pick_device(), time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    train = Views(a.data / "train", True, a.small)
    # drop_last: batch norm cannot train on a single leftover image
    load = torch.utils.data.DataLoader(train, a.batch, shuffle=True, num_workers=a.workers, drop_last=len(train) > a.batch)
    val = torch.utils.data.DataLoader(Views(a.data / "val", False, a.small), a.batch, num_workers=a.workers)
    last = a.out / "last.pt"
    net = ToothNet(a.backbone, pretrained=not a.no_pretrained and not last.exists()).to(device)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(load), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    epoch, best, log = 0, -1.0, []
    if last.exists():
        s = torch.load(last, map_location=device, weights_only=True)
        if (s["epochs"], s["batch"], s["steps"]) != (a.epochs, a.batch, len(load)):
            raise SystemExit("epochs, batch or data changed since the last save. Use a new --out folder.")
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        scaler.load_state_dict(s["scaler"])
        epoch, best, log = s["epoch"], s["best"], s["log"]
        print(f"continuing after epoch {epoch}")
    elif a.start:
        net.load_state_dict(torch.load(a.start, map_location=device, weights_only=True)["net"])
    run = torch.nn.DataParallel(net) if device == "cuda" and torch.cuda.device_count() > 1 else net
    slowest = 0.0
    while epoch < a.epochs:
        t0 = time.time()
        if t0 - began + 1.3 * slowest > a.hours * 3600:
            print("stopping before the time limit; run the same command again to continue")
            break
        run.train()
        total, n = {}, 0
        for y in load:
            y = {k: v.to(device, non_blocking=True) for k, v in y.items()}
            with torch.autocast(device, enabled=device == "cuda"):
                out = run(y["image"])
            loss, parts = loss_fn({k: v.float() for k, v in out.items()}, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is {loss.item()} in epoch {epoch + 1}: {parts}")
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            n += 1
            for k, v in parts.items():
                total[k] = total.get(k, 0) + v
        epoch += 1
        row = dict(epoch=epoch, **{k: round(v / n, 4) for k, v in total.items()},
                   **{k: round(v, 4) for k, v in validate(net, val, device).items()})
        log.append(row)
        print(json.dumps(row), flush=True)
        score = row["shape_dice"] + row["number_right"] + row["outline_dice"]
        if score > best:
            best = score
            torch.save(dict(net=net.state_dict(), backbone=a.backbone, epoch=epoch, small=a.small), a.out / "best.pt")
        state = dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                     scaler=scaler.state_dict(), epoch=epoch, best=best, log=log,
                     epochs=a.epochs, batch=a.batch, steps=len(load))
        torch.save(state, a.out / "last.tmp")
        (a.out / "last.tmp").replace(last)  # never leave a half-written save
        (a.out / "log.json").write_text(json.dumps(log, indent=1))
        slowest = max(slowest, time.time() - t0)


if __name__ == "__main__":
    main()
