"""Copy images and YOLO labels by source video, keeping empty labels and leaving the manual annotation directory untouched."""

import argparse
import csv
import hashlib
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from PIL import Image

if __package__:
    from .check_labels import check_label, pairs
else:
    from check_labels import check_label, pairs

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")


def collect(source, val, test):
    if val & test:
        raise ValueError(f"Validation and test videos overlap: {val & test}")
    rows, seen, videos = [], {}, set()
    for image, label in pairs(source):
        vid = image.stem.split("_", 1)[0]
        if not re.fullmatch(r"v\d+", vid):
            raise ValueError(f"Cannot read video id: {image.name}")
        videos.add(vid)
        split = "val" if vid in val else "test" if vid in test else "train"
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        if digest in seen and seen[digest] != split:
            raise ValueError(f"Identical image found in different splits: {image.name}")
        seen[digest] = split
        with Image.open(image) as im:
            im.verify()
        rows.append((image, label, split, vid, check_label(label), digest))
    missing = (val | test) - videos
    if missing:
        raise ValueError(f"Specified videos not found: {missing}")
    for split in SPLITS:
        group = [r for r in rows if r[2] == split]
        positive = sum(r[4] > 0 for r in group)
        if not positive:
            raise ValueError(f"{split} has no positive samples")
        print(
            f"{split}: {len(group)} images, positive {positive}, negative {len(group) - positive}, "
            f"{sum(r[4] for r in group)} boxes, videos {sorted({r[3] for r in group})}"
        )
    return rows


def build(source, dest, val, test):
    if dest.exists():
        raise FileExistsError(f"To protect existing data, specify a new output directory: {dest}")
    rows = collect(source, val, test)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "dataset"
        for split in SPLITS:
            for kind in ("images", "labels"):
                (stage / kind / split).mkdir(parents=True)
        with (stage / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "video", "split", "boxes", "image_sha256"])
            for image, label, split, vid, count, digest in rows:
                shutil.copyfile(image, stage / "images" / split / image.name)
                shutil.copyfile(label, stage / "labels" / split / label.name)
                writer.writerow([image.name, vid, split, count, digest])
        # Do not write an absolute path; Ultralytics resolves paths relative to the YAML file.
        (stage / "dataset.yaml").write_text(
            "train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: speed_bump\n",
            encoding="utf-8",
        )
        stage.rename(dest)
    print(f"{len(rows)} images in total; dataset config: {dest / 'dataset.yaml'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/relabel")
    parser.add_argument(
        "-o", "--output", type=Path, default=ROOT / "datasets/speed_bump"
    )
    # Consecutive videos from the same location should go into the same split; the rest go to train.
    parser.add_argument("--val", nargs="+", required=True, help="Validation video prefixes; multiple allowed")
    parser.add_argument("--test", nargs="+", required=True, help="Test video prefixes; multiple allowed")
    args = parser.parse_args()
    build(args.source.resolve(), args.output.resolve(), set(args.val), set(args.test))
