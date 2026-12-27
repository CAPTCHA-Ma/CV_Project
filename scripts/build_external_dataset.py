"""Hold out whole validation sequences and pick paired-bump and wide-FOV crops from training frames."""

import argparse
from pathlib import Path
import csv
import hashlib
import random
import re
import shutil
from collections import defaultdict
from PIL import Image
from tempfile import TemporaryDirectory


def build(source, crops, output, holdout, seed=42, pair=1200, fov=800):
    if output.exists():
        raise FileExistsError(output)
    if not source.is_dir() or not crops.is_dir() or not holdout or min(pair, fov) < 0:
        raise ValueError("Check input directories, holdout sequence, and crop quotas")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "dataset"
        populate(source, crops, root, holdout, seed, pair, fov)
        root.rename(output)


def populate(source, crops, root, holdout, seed, pair, fov):
    rng = random.Random(seed)
    originals = {p.stem.removesuffix("_flip"): p for p in source.glob("*.jpg")}
    if not originals or len(originals) != len(list(source.glob("*.jpg"))):
        raise ValueError("Clean the original images and flipped copies first")
    rows = []
    pixels = set()
    pools = defaultdict(dict)
    for p in sorted(crops.glob("*.jpg")):
        base = re.sub(r"(_flip)?_(fov169|pair[01])$", "", p.stem)
        if base not in originals or base.startswith(holdout + "_") or "_flip" in p.stem:
            continue
        kind = "pair" if "_pair" in p.stem else "fov"
        boxes = read(p, 1)
        if kind == "pair":
            if len(boxes) != 2:
                continue
            (x, y, w, h), (u, v, a, b) = sorted(boxes)
            if u - x - (a + w) / 2 < 0.01:
                continue
        elif not boxes:
            continue
        pools[kind].setdefault(base, []).append(p)

    def add(p, base, kind):
        split = "val" if base.startswith(holdout + "_") else "train"
        if split == "val" and kind != "original":
            raise ValueError(base)
        boxes = read(p, int(kind != "original"))
        with Image.open(p) as im:
            im.verify()
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if digest in pixels:
            if kind == "original":
                raise ValueError(f"Duplicate original image: {p}")
            return False
        pixels.add(digest)
        shutil.copyfile(p, root / "images" / split / p.name)
        label = root / "labels" / split / (p.stem + ".txt")
        label.write_text("".join("0 " + " ".join(map(str, b)) + "\n" for b in boxes))
        rows.append([split, kind, base, p.name, len(boxes), digest])
        return True

    for split in ("train", "val"):
        for folder in ("images", "labels"):
            (root / folder / split).mkdir(parents=True)
    for base, p in sorted(originals.items()):
        add(p, base, "original")
    used = set()
    for kind, limit in [("pair", pair), ("fov", fov)]:
        if limit == 0:
            continue
        keys = sorted(set(pools[kind]) - used)
        rng.shuffle(keys)
        count = 0
        for base in keys:
            if add(rng.choice(pools[kind][base]), base, kind):
                used.add(base)
                count += 1
            if count >= limit:
                break
        print(kind, count)
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "kind", "source_frame", "image", "boxes", "sha256"])
        writer.writerows(rows)
    for split in ("train", "val"):
        group = [r for r in rows if r[0] == split]
        print(
            split,
            len(group),
            sum(r[4] for r in group),
            "negative",
            sum(r[4] == 0 for r in group),
        )
        if not any(r[4] for r in group):
            raise ValueError(f"{split} has no positive samples")
    (root / "dataset.yaml").write_text(
        "train: images/train\nval: images/val\nnames: [speed_bump]\n"
    )


def read(p, target):
    boxes = []
    for line in p.with_suffix(".txt").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        c, x, y, w, h = map(float, line.split())
        if c not in range(target + 1) or not (w > 0 and h > 0):
            raise ValueError(f"{p}: {line}")
        if c == target:
            if not all(
                -1e-5 <= v <= 1.00001
                for v in (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
            ):
                raise ValueError(f"{p}: {line}")
            boxes.append((x, y, w, h))
    return boxes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "crops", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--holdout", required=True, help="File name prefix of the holdout validation sequence, without trailing underscore")
    for key, n in (("seed", 42), ("pair", 1200), ("fov", 800)):
        parser.add_argument("--" + key, type=int, default=n)
    build(**vars(parser.parse_args()))
