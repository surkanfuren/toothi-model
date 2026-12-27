"""One network, four answers from a panoramic X-ray.

masks: outline of each of the 32 teeth in the image. occ: is there tooth at each depth
behind each pixel. cls: which tooth, at each depth. view: how strongly the arch bends, how
much the image is enlarged, and how far the middle of the mouth is off centre.
The outline part can also learn from real X-rays that have no matching 3D scan.
"""
import torch
import torch.nn.functional as F
import torchvision
from torch import nn

DEPTH = 56        # must match curved.DEPTHS
CLS_BINS = 8      # tooth number is predicted at 8 depths, 3.5 mm each
MEAN_CURVE = 0.055  # of the dental arch in real scans, where it runs from about 0.045 to 0.075


def conv(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class Up(nn.Module):
    def __init__(self, i, skip, o):
        super().__init__()
        self.body = nn.Sequential(conv(i + skip, o), conv(o, o))

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.body(x if skip is None else torch.cat([x, skip], 1))


class Refine3D(nn.Module):
    """Lets neighbouring depths agree, at half resolution."""

    def __init__(self, i, c=12):
        super().__init__()
        self.c = c
        self.lift = nn.Conv2d(i, c * DEPTH // 2, 1)
        self.a = nn.Sequential(nn.Conv3d(c, c, 3, padding=1), nn.GroupNorm(4, c), nn.ReLU(True),
                               nn.Conv3d(c, c, 3, padding=1), nn.GroupNorm(4, c))
        self.out = nn.Conv3d(c, 1, 3, padding=1)

    def forward(self, x):
        b, _, h, w = x.shape
        v = self.lift(x).view(b, self.c, DEPTH // 2, h, w)
        v = self.out(F.relu(v + self.a(v)))
        return F.interpolate(v, scale_factor=2, mode="trilinear", align_corners=False)[:, 0]


class ToothNet(nn.Module):
    def __init__(self, backbone="resnet34", pretrained=False):
        super().__init__()
        e = getattr(torchvision.models, backbone)(weights="DEFAULT" if pretrained else None)
        self.stem = nn.Sequential(e.conv1, e.bn1, e.relu)
        self.pool, self.l1, self.l2, self.l3, self.l4 = e.maxpool, e.layer1, e.layer2, e.layer3, e.layer4
        self.u4, self.u3 = Up(512, 256, 256), Up(256, 128, 160)
        self.u2, self.u1, self.u0 = Up(160, 64, 128), Up(128, 64, 96), Up(96, 1, 64)
        self.masks = nn.Conv2d(64, 32, 1)
        nn.init.constant_(self.masks.bias, -4.0)  # each tooth covers about 2% of the image
        self.occ = nn.Conv2d(64, DEPTH, 1)
        self.refine = Refine3D(96)
        self.cls = nn.Conv2d(96, 32 * CLS_BINS, 1)
        self.view = nn.Sequential(nn.Linear(512, 64), nn.ReLU(True), nn.Linear(64, 3))

    def forward(self, x):
        s = self.stem(x.expand(-1, 3, -1, -1))
        a = self.l1(self.pool(s))
        b = self.l2(a)
        c = self.l3(b)
        d = self.l4(c)
        half = self.u1(self.u2(self.u3(self.u4(d, c), b), a), s)
        full = self.u0(half, x)
        n, _, h, w = half.shape
        view = self.view(d.mean((2, 3)))
        return dict(masks=self.masks(full), occ=self.occ(full) + self.refine(half),
                    cls=self.cls(half).view(n, 32, CLS_BINS, h, w),
                    curve=-MEAN_CURVE * torch.exp(view[:, 0].clamp(-1, 1)),
                    zoom=torch.exp(view[:, 1].clamp(-1, 1)),
                    midline=view[:, 2] * 0.1)  # as a share of the image width


def soft_dice(p, t, w, dims):
    inter = (p * t * w).sum(dims)
    return 1 - (2 * inter + 1) / ((p * w).sum(dims) + (t * w).sum(dims) + 1)


def loss_fn(out, y):
    """y: masks [B,32,H,W], tooth_ok [B,32], curved [B,D,H,W] (0 = none, else 1..32),
    voxel_ok [B,1,H,W], curve, zoom, midline, has3d [B]."""
    ok = y["tooth_ok"][:, :, None, None]
    bce = F.binary_cross_entropy_with_logits(out["masks"], y["masks"], reduction="none")
    here = (y["masks"].flatten(2).any(-1) & (y["tooth_ok"] > 0)).float()
    d2 = soft_dice(out["masks"].sigmoid(), y["masks"], ok, (2, 3))
    # A tooth fills about 2% of the image, so tooth pixels also get a term of their own.
    # Without it the outlines hardly learn.
    on_tooth = (bce * y["masks"] * ok).sum() / (y["masks"] * ok).sum().clamp(min=1)
    parts = dict(outline=(bce * ok).mean() * 10 + on_tooth + (d2 * here).sum() / here.sum().clamp(min=1))

    h3 = y["has3d"]
    if h3.any():
        t = (y["curved"] > 0).float()
        w = y["voxel_ok"] * h3[:, None, None, None]
        o = out["occ"]
        bce = F.binary_cross_entropy_with_logits(o, t, reduction="none")
        dice = soft_dice(o.sigmoid(), t, w, (1, 2, 3))
        parts["shape"] = (bce * w).sum() / (w.sum() * DEPTH).clamp(min=1) * 5 + (dice * h3).sum() / h3.sum()
        # Middle depth of each bin, every second pixel, only where there is tooth.
        k = DEPTH // CLS_BINS
        small = y["curved"][:, k // 2::k, ::2, ::2]
        keep = (w[:, :, ::2, ::2] > 0) & (small > 0)
        target = torch.where(keep, small - 1, torch.full_like(small, -100))
        # sum / count, so a batch without any labelled tooth gives 0 and not NaN
        ce = F.cross_entropy(out["cls"].float(), target, ignore_index=-100, reduction="sum")
        parts["number"] = ce / keep.sum().clamp(min=1)
        off = ((out["curve"] - y["curve"]).abs() / MEAN_CURVE + 3 * (out["zoom"] / y["zoom"]).log().abs()
               + 10 * (out["midline"] - y["midline"]).abs())
        parts["view"] = (off * h3).sum() / h3.sum()

    flat = 1 - h3  # real X-rays: no depth truth, but it is known which tooth, if any, each pixel shows
    if flat.any():
        n = y["masks"].sum(1)                                        # teeth on each pixel
        seen = (n > 0).float()
        w = flat[:, None, None] * (y["tooth_ok"].amin(1) > 0)[:, None, None]
        o = out["occ"].amax(1)                                       # tooth at any depth
        bce = F.binary_cross_entropy_with_logits(o, seen, reduction="none")
        dice = soft_dice(o.sigmoid(), seen, w, (1, 2))
        parts["real_shape"] = ((bce * w).sum() / (w.sum() * o[0].numel()).clamp(min=1)
                               + (dice * w[:, 0, 0]).sum() / w.sum().clamp(min=1))
        # Every depth where the model puts tooth must carry the number of the one tooth seen there.
        half = out["occ"].detach().sigmoid()[:, :, ::2, ::2]
        put = half.unflatten(1, (CLS_BINS, -1)).mean(2) + 1e-3
        put = put * ((n == 1) * w)[:, None, ::2, ::2]
        who = y["masks"].argmax(1)[:, None, None, ::2, ::2].expand(-1, 1, CLS_BINS, -1, -1)
        nll = -out["cls"].float().log_softmax(1).gather(1, who)[:, 0]
        parts["real_number"] = (nll * put).sum() / put.sum().clamp(min=1e-3)
    return sum(parts.values()), {k: float(v.detach()) for k, v in parts.items()}
