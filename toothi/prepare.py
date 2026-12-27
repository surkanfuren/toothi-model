"""Turn a ToothFairy3 folder into training pairs, with test scans held back.

    python -m toothi.prepare --data /path/to/ToothFairy3 --out prepared --views 4

--data can also be the downloaded .zip. Each worker then takes one scan out at a time into a
temporary folder, so the whole archive is never unpacked.

Expects nnU-Net naming: imagesTr/<case>_0000.nii.gz, labelsTr/<case>.nii.gz, dataset.json.
A scan is dropped, with the reason in report.json, if too few teeth are whole.
"""
import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .curved import encode
from .labels import FDI, LOWER, UPPER, add_crowns, read_names, whole_teeth
from .panoramic import Geometry, fit_arch, simulate, to_uint8
from .volume import Volume, centroids, left_right_ok, load_nifti

# Mouths with several truly broken teeth. Always kept for the test, to see that breaks stay broken.
BROKEN = {"ToothFairy3F_058", "ToothFairy3F_066"}
MIN_TEETH = 8  # whole teeth needed for a jaw to count


def split_of(case):
    """Fixed by the case name, so a test scan can never drift into training."""
    if case in BROKEN:
        return "test"
    h = int(hashlib.sha256(case.encode()).hexdigest(), 16) % 100
    return "test" if h < 15 else "val" if h < 25 else "train"


def whole_ids(teeth):
    """Teeth that are complete, or that lose only a root tip at the edge of the scan.

    Set F ends just below the tips of the upper roots, so most of its upper teeth miss a
    millimetre or two. The cut is small when its area is under 30% of the tooth's widest slice.
    """
    from scipy.ndimage import find_objects

    out = []
    for t, box in enumerate(find_objects(teeth.data), 1):
        if box is None:
            continue
        m = teeth.data[box] == t
        whole = True
        for ax in range(3):
            area = m.sum(tuple(i for i in range(3) if i != ax))
            for at_edge, end in ((box[ax].start == 0, 0), (box[ax].stop == teeth.data.shape[ax], -1)):
                whole &= not at_edge or (ax == 2 and area[end] < 0.3 * area.max())
        if whole:
            out.append(t)
    return out


def shrink(teeth, mm=0.4, pad=4.0):
    """Crop to the teeth and resample to one voxel size."""
    from scipy.ndimage import affine_transform

    idx = np.argwhere(teeth.data)
    lo = teeth.to_mm(idx.min(0)) - pad
    hi = teeth.to_mm(idx.max(0)) + pad
    shape = tuple(np.ceil((hi - lo) / mm).astype(int))
    data = affine_transform(teeth.data, mm / teeth.spacing, teeth.to_voxel(lo), shape, order=0)
    return Volume(data, np.full(3, mm), lo)


def find_cases(data):
    """(dataset.json as a dict, [(case, image, label)]). In a .zip, image and label are names inside it."""
    if zipfile.is_zipfile(data):
        with zipfile.ZipFile(data) as z:
            names = [n for n in z.namelist() if not n.startswith("__MACOSX")]
            root = min((n for n in names if n.endswith("dataset.json")), key=len)[: -len("dataset.json")]
            info = json.loads(z.read(root + "dataset.json"))
        labels = sorted(n for n in names if n.startswith(root + "labelsTr/") and n.endswith(".nii.gz"))
        cases = [n.rsplit("/", 1)[1][: -len(".nii.gz")] for n in labels]
        return info, [(c, f"{root}imagesTr/{c}_0000.nii.gz", n) for c, n in zip(cases, labels)]
    labels = sorted((data / "labelsTr").glob("*.nii.gz"))
    cases = [n.name[: -len(".nii.gz")] for n in labels]
    return (json.loads((data / "dataset.json").read_text()),
            [(c, data / "imagesTr" / f"{c}_0000.nii.gz", n) for c, n in zip(cases, labels)])


def unzip_case(archive, img, lab, folder):
    """Take one scan and its labels out of the .zip."""
    paths = []
    with zipfile.ZipFile(archive) as z:
        for name, short in ((img, "image.nii.gz"), (lab, "label.nii.gz")):
            paths.append(Path(folder) / short)
            with z.open(name) as src, open(paths[-1], "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
    return paths


def run_job(job):
    case, img, lab, out, views, archive = job
    if archive is None:
        return run_case((case, img, lab, out, views))
    try:
        with tempfile.TemporaryDirectory() as tmp:
            paths = unzip_case(archive, img, lab, tmp)
            return run_case((case, *paths, out, views))
    except Exception as e:  # for example a damaged entry
        return dict(case=case, split=split_of(case), dropped=f"{type(e).__name__}: {e}")


def run_case(job):
    case, img, lab, out, views = job
    try:
        label = load_nifti(lab, is_label=True)
        teeth = Volume(add_crowns(whole_teeth(label.data), label.data, label.spacing), label.spacing, label.origin)
        cents = centroids(teeth)
        whole = whole_ids(teeth)
        jaws = [n for n, ids in (("upper", UPPER), ("lower", LOWER))
                if sum(t in whole for t in ids) >= MIN_TEETH]
        row = dict(case=case, set=next((c for c in case.removeprefix("ToothFairy3") if c.isalpha()), ""), split=split_of(case), jaws=jaws,
                   teeth=sorted(cents), whole=whole)
        if not jaws:
            return dict(row, dropped="too few whole teeth")
        if left_right_ok(cents) is False:
            return dict(row, dropped="left and right look swapped")
        arch = fit_arch(cents)
        scan = load_nifti(img)
        if scan.data.shape != label.data.shape:
            return dict(row, dropped="scan and labels differ in size")
        d = Path(out) / row["split"] / case
        d.mkdir(parents=True, exist_ok=True)
        small = shrink(teeth)
        np.savez_compressed(d / "teeth.npz", data=small.data, spacing=small.spacing, origin=small.origin)
        rng = np.random.default_rng(int(hashlib.sha256(case.encode()).hexdigest()[:8], 16))
        for v in range(views):  # view 0 is perfectly positioned, the rest are not
            geo = Geometry() if v == 0 else Geometry.jittered(rng)
            image, masks, info = simulate(scan, teeth, geo, arch)
            Image.fromarray(to_uint8(image)).save(d / f"view{v}.png")
            stack = np.stack([masks.get(f, np.zeros(image.shape, bool)) for f in FDI])
            np.savez_compressed(d / f"view{v}_masks.npz", masks=np.packbits(stack, axis=-1), fdi=FDI)
            np.savez_compressed(d / f"view{v}_curved.npz", labels=encode(teeth, arch, geo))
            (d / f"view{v}.json").write_text(json.dumps(dict(info, jaws=jaws, cut=sorted(set(cents) - set(whole)))))
        return row
    except Exception as e:  # one bad scan must not stop the rest; it is listed in the report
        return dict(case=case, split=split_of(case), dropped=f"{type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--views", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, help="only the first N scans, for a trial run")
    a = ap.parse_args()
    info, cases = find_cases(a.data)
    names = read_names(info)
    lacking = [t for t in FDI if t not in names]
    if lacking:
        raise SystemExit(f"dataset.json has no label for teeth {lacking}. Labels found: {names}")
    archive = a.data if a.data.is_file() else None
    jobs = [(*c, a.out, a.views, archive) for c in cases]
    jobs = jobs[: a.limit]
    if not jobs:
        raise SystemExit(f"no label files in {a.data}")
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for i, r in enumerate(pool.map(run_job, jobs), 1):
            rows.append(r)
            print(f"{i}/{len(jobs)} {r['case']} {r['split']} {r.get('dropped', 'ok')}", flush=True)
    (a.out / "report.json").write_text(json.dumps(rows, indent=1))
    kept = [r for r in rows if "dropped" not in r]
    for s in ("train", "val", "test"):
        k = [r for r in kept if r["split"] == s]
        print(f"{s}: {len(k)} scans, {sum(len(r['jaws']) == 2 for r in k)} with both jaws")
    print(f"dropped: {len(rows) - len(kept)}, see report.json")


if __name__ == "__main__":
    main()
