"""Sharp tooth outlines, read from the X-ray at twice the size the 3D network uses.

The 3D network learned its outlines from only 34 real X-rays, so on new ones its edges wander. This one first learned
from 598 outlined X-rays (Humans in the Loop, CC0), then from the 34 carefully outlined ones. See train_outline.py.
"""
import numpy as np
import torch
import torch.nn.functional as F
from skimage.measure import approximate_polygon, find_contours
from torch import nn

from .data import MIRROR

SCALE = 2


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class Outliner(nn.Module):
    """[B, 1, 512, 960] normalised X-ray to 32 outline logits of the same size."""

    def __init__(self, pretrained=False, c=(256, 160, 96, 64, 32)):
        super().__init__()
        import torchvision

        e = torchvision.models.resnet34(weights="DEFAULT" if pretrained else None)
        grey = e.conv1.weight.data.sum(1, keepdim=True)
        e.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        e.conv1.weight.data = grey
        self.stem = nn.Sequential(e.conv1, e.bn1, e.relu)
        self.pool, self.l1, self.l2, self.l3, self.l4 = e.maxpool, e.layer1, e.layer2, e.layer3, e.layer4
        sizes = (512, 256, c[0]), (c[0], 128, c[1]), (c[1], 64, c[2]), (c[2], 64, c[3]), (c[3], 1, c[4])
        self.u = nn.ModuleList([nn.Sequential(block(a + b, d), block(d, d)) for a, b, d in sizes])
        self.out = nn.Conv2d(c[4], 32, 1)
        nn.init.constant_(self.out.bias, -4.0)

    def forward(self, x):
        a = self.stem(x)
        b = self.l1(self.pool(a))
        c = self.l2(b)
        d = self.l3(c)
        y = self.l4(d)
        for u, skip in zip(self.u, (d, c, b, a, x)):
            y = u(torch.cat([F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False), skip], 1))
        return self.out(y)


def chances(net, x):
    """[32, H, W] chance per spot, averaged over the X-ray and its mirror image. x: [1, 1, H, W]."""
    return ((net(x) + net(x.flip(-1)).flip(-1)[:, MIRROR]) / 2)[0].sigmoid()


def polygon(chance):
    """The smooth edge of one tooth, as points in the 480 x 256 frame."""
    scale = len(chance) / 256
    c = max(find_contours(np.pad(chance, 1), 0.5), key=len, default=None)
    if c is None:
        return []
    c = c - 1
    return [[round(float(x + 0.5) / scale, 2), round(float(y + 0.5) / scale, 2)] for y, x in approximate_polygon(c, 0.3)]
