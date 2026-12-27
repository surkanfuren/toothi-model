"""From one tooth's outline in the X-ray to its solid shape.

An X-ray that was simulated from a scan never looks quite like a real one, and depth read from its greys does not carry
over: on real X-rays every root came out upright. An outline looks the same in both. So the depth is worked out here
from the outline, the tooth's number, its place in the mouth and its neighbours, learned from real scans only.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .labels import FDI

H, W, D = 96, 64, 56  # a window of 38 x 26 mm around one tooth, and 28 mm of depth


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class ToothShape(nn.Module):
    """Input: outline and neighbours [B, H, W], place x, y (pixels from the middle; x is negative), kind 0-7,
    upper 0/1, zoom. Output: solid logits [B, D, H, W]. Teeth of the patient's left side go in mirrored."""

    def __init__(self, c=16):
        super().__init__()
        self.e = nn.Embedding(16, 8)
        self.a = nn.Sequential(block(13, c), block(c, c))
        self.b = nn.Sequential(block(c, 2 * c), block(2 * c, 2 * c))
        self.c = nn.Sequential(block(2 * c, 4 * c), block(4 * c, 4 * c))
        self.d = nn.Sequential(block(4 * c, 6 * c), block(6 * c, 6 * c))
        self.g = nn.Sequential(block(6 * c, 6 * c), block(6 * c, 6 * c))
        self.u3 = nn.Sequential(block(12 * c, 4 * c))
        self.u2 = block(8 * c, 3 * c)
        self.u1 = block(5 * c, 3 * c)
        self.u0 = nn.Sequential(block(4 * c, 3 * c), nn.Conv2d(3 * c, D, 1))

    def forward(self, own, others, x, y, kind, upper, zoom):
        n = own.shape[0]
        r = (torch.arange(H, device=own.device) - (H - 1) / 2)[None, :, None]
        c = (torch.arange(W, device=own.device) - (W - 1) / 2)[None, None]
        z = zoom[:, None, None]
        rows = ((r + y[:, None, None]) / z / 60).expand(n, H, W)
        cols = ((c + x[:, None, None]) / z / 120).expand(n, H, W)
        e = self.e(kind + 8 * upper.long())[:, :, None, None].expand(-1, -1, H, W)
        f = torch.cat([torch.stack([own, others, rows, cols, z.expand(n, H, W) - 1], 1), e], 1)
        down = lambda v: F.max_pool2d(v, 2)
        up = lambda v: F.interpolate(v, scale_factor=2, mode="bilinear", align_corners=False)
        a = self.a(f)
        b = self.b(down(a))
        d = self.c(down(b))
        e = self.d(down(d))
        h = self.u3(torch.cat([up(self.g(down(e))), e], 1))
        h = self.u2(torch.cat([up(h), d], 1))
        h = self.u1(torch.cat([up(h), b], 1))
        return self.u0(torch.cat([up(h), a], 1))


def window(outlines, i, midline):
    """What the network needs to know about tooth i. outlines: [32, H, W] bool, midline: its column, counted from the centre."""
    m = outlines[i]
    r, c = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    r0, c0 = (r[0] + r[-1] + 1) // 2 - H // 2, (c[0] + c[-1] + 1) // 2 - W // 2
    pad = lambda v: np.pad(v, ((H, H), (W, W)))[r0 + H:r0 + 2 * H, c0 + W:c0 + 2 * W]
    own, others = pad(m), pad(outlines.any(0))
    others = others & ~own
    x, y = (c[0] + c[-1] - m.shape[1] + 1) / 2 - midline, (r[0] + r[-1]) / 2 - (m.shape[0] - 1) / 2
    if FDI[i] // 10 in (2, 3):
        own, others, x = own[:, ::-1], others[:, ::-1], -x
    return own, others, x, y, r0, c0


@torch.no_grad()
def solids(net, outlines, midline, zoom, device="cpu"):
    """[32, H, W] bool outlines to labels [D, H, W]. Where two teeth claim a spot, the surer one gets it."""
    h, w = outlines.shape[1:]
    lab, best = np.zeros((D, h + 2 * H, w + 2 * W), np.uint8), np.full((D, h + 2 * H, w + 2 * W), 0.5, np.float32)
    for i in np.flatnonzero(outlines.any((1, 2))):
        own, others, x, y, r0, c0 = window(outlines, i, midline)
        t = lambda v, k=torch.float32: torch.as_tensor(np.array(v)[None], dtype=k, device=device)
        p = net(t(own), t(others), t(x), t(y), t(FDI[i] % 10 - 1, torch.long), t(float(FDI[i] < 30)), t(zoom))
        p = p[0].sigmoid().cpu().numpy() * own
        top = p.max(0)  # near the outline's edge a tooth is thin, so no single depth is likely, yet the outline is there
        p = p * np.where((top > 0.2) & (top < 0.6), 0.6 / np.maximum(top, 1e-6), 1)
        if FDI[i] // 10 in (2, 3):
            p = p[..., ::-1]
        at = np.s_[:, r0 + H:r0 + 2 * H, c0 + W:c0 + 2 * W]
        win = p > best[at]
        lab[at][win] = FDI[i]
        best[at][win] = p[win]
    return lab[:, H:-H, W:-W]
