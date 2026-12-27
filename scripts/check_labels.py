"""Validate single-class YOLO images, label pairing, and normalized coordinates; an empty TXT is a negative sample."""

import argparse
import math
import hashlib
import yaml
from pathlib import Path
from PIL import Image


def check_label(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    boxes = set()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5 or fields[0] != "0":
            raise ValueError(f"{path}:{number} requires class 0 and four coordinates")
        x, y, w, h = map(float, fields[1:])
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y, w, h)) or (
            min(w, h) <= 0
            or min(x - w / 2, y - h / 2, 1 - x - w / 2, 1 - y - h / 2) < -1e-5
        ):
            raise ValueError(f"{path}:{number} box is invalid or out of bounds")
        if (x, y, w, h) in boxes:
            raise ValueError(f"{path}:{number} duplicate box")
        boxes.add((x, y, w, h))
    return len(boxes)


def pairs(source, labels_dir=None):
    images = sorted(
        p
        for p in source.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    labels = {p.stem: p for p in (labels_dir or source).glob("*.txt")}
    stems = {p.stem for p in images}
    if not images or len(stems) != len(images) or stems != labels.keys():
        raise ValueError(
            f"Check that images and same-named TXT files match one-to-one: {sorted(stems ^ labels.keys())[:5]}"
        )
    for image in images:
        yield image, labels[image.stem]


def audit(source):
    counts = []
    for image, label in pairs(source):
        with Image.open(image) as im:
            im.load()
        counts.append(check_label(label))
    return len(counts), counts.count(0), sum(counts)


def audit_dataset(root):
    """Build a portable dataset version fingerprint from splits, file names, image bytes, and label content."""
    config = yaml.safe_load((root / "dataset.yaml").read_text(encoding="utf-8"))
    splits = ["train", "val"] + (["test"] if config.get("test") else [])
    version = hashlib.sha256()
    summary = {}
    for split in splits:
        counts = []
        for image, label in pairs(root / "images" / split, root / "labels" / split):
            counts.append(check_label(label))
            version.update(f"{split}/{image.name}\n".encode())
            version.update(hashlib.sha256(image.read_bytes()).digest())
            text = label.read_text(encoding="utf-8-sig").strip()
            version.update(hashlib.sha256(text.encode()).digest())
        summary[split] = (len(counts), counts.count(0), sum(counts))
    return summary, version.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--dataset", action="store_true", help="Verify a built standard images/labels directory"
    )
    args = parser.parse_args()
    if args.dataset:
        summary, version = audit_dataset(args.source)
        for split, values in summary.items():
            print(split, "images %d, empty labels %d, boxes %d" % values)
        print("SHA256", version)
    else:
        print("images %d, empty labels %d, boxes %d" % audit(args.source))
