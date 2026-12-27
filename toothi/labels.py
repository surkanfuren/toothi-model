"""Tooth labels. ToothFairy numbers teeth with FDI codes (11-18, 21-28, 31-38, 41-48)."""

FDI = [q * 10 + n for q in (1, 2, 3, 4) for n in range(1, 9)]
UPPER = [t for t in FDI if t < 30]
LOWER = [t for t in FDI if t > 30]
BRIDGE, CROWN = 8, 9
PULP_OFFSET = 100  # the pulp of tooth 11 is 111, and so on


def read_names(info):
    """The labels in an nnU-Net dataset.json, already loaded, as {id: name}."""
    return {int(v): k for k, v in info["labels"].items() if isinstance(v, int)}


def whole_teeth(label):
    """Keep FDI ids only, with each pulp merged into its tooth. Everything else is 0."""
    import numpy as np

    lut = np.zeros(int(max(label.max(), 200)) + 1, np.uint8)
    for t in FDI:
        lut[t] = t
        lut[t + PULP_OFFSET] = t
    return lut[label]


def add_crowns(teeth, label, spacing):
    """Give each artificial crown to the tooth that carries it, in place.

    The scans label crowns and bridges apart from the teeth. Without this, a crowned tooth
    looks broken off. The part of a bridge that hangs over a gap belongs to no tooth and is left out.
    """
    import numpy as np
    from scipy import ndimage

    made = (label == BRIDGE) | (label == CROWN)
    if not made.any() or not teeth.any():
        return teeth
    idx = np.argwhere(made)
    pad = np.ceil(8 / np.asarray(spacing)).astype(int)
    box = tuple(slice(max(a - p, 0), b + p + 1) for a, b, p in zip(idx.min(0), idx.max(0), pad))
    part, made = teeth[box], made[box]
    if not part.any():
        return teeth
    far, near = ndimage.distance_transform_edt(part == 0, sampling=spacing, return_indices=True)
    owner = np.where(made & (far < 7) & (part == 0), part[tuple(near)], 0)
    disc = 2.0 / float(spacing[0])
    for t in np.unique(owner[owner > 0]):  # it must sit over the tooth, not beside it
        over = ndimage.distance_transform_edt(~(part == t).any(2)) <= disc
        part[(owner == t) & over[:, :, None]] = t
    return teeth
