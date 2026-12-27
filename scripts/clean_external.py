"""Clean external road images, remove flipped copies, and map speed bumps from class 1 to 0."""

from pathlib import Path
from collections import Counter
import csv
import argparse
import shutil
import sys
import hashlib
import numpy as np
import cv2 as cv
from concurrent.futures import ThreadPoolExecutor


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration.undistortion import read_image  # noqa: E402


def inspect(p):
    try:
        im = read_image(p)
    except (ValueError, cv.error):
        im = None
    labels = []
    counts = Counter()
    flags = set()
    for line in p.with_suffix(".txt").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        c, x, y, w, h = map(float, line.split())
        if c not in (0, 1) or not np.isfinite([x, y, w, h]).all():
            raise ValueError(f"{p}: {line}")
        counts[c] += 1
        box = np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
        clipped = box.clip(0, 1)
        if np.max(abs(box - clipped)) > 1e-5:
            flags.add("clipped")
        x1, y1, x2, y2 = clipped
        if x2 <= x1 or y2 <= y1:
            flags.add("invalid")
            continue
        if c == 0:
            continue
        label = "0 " + " ".join(
            f"{v:.8f}" for v in [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
        )
        if label in labels:
            flags.add("duplicate_box")
        else:
            labels.append(label)
    row = dict(image=p.name, person=counts[0], bump=counts[1], kept_boxes=0)
    if im is None:
        return row, None, labels, {"decode_error"}
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    small = cv.resize(gray, (320, 180), interpolation=cv.INTER_AREA)
    sharp = round(cv.Laplacian(small, cv.CV_32F).var().item(), 2)
    mean = round(float(small.mean()), 2)
    if sharp < 40:
        flags.add("low_detail")
    if mean < 28:
        flags.add("dark")
    if mean > 210:
        flags.add("bright")
    row.update(
        width=im.shape[1],
        height=im.shape[0],
        mean=mean,
        sharpness=sharp,
        pixels=hashlib.sha256(im).hexdigest(),
    )
    return row, cv.resize(small, (80, 45), interpolation=cv.INTER_AREA), labels, flags


def clean(source, output):
    paths = sorted(source.glob("*.jpg"), key=lambda p: ("_flip" in p.stem, p.name))
    if not paths or {p.stem for p in paths} != {p.stem for p in source.glob("*.txt")}:
        raise ValueError("One-to-one JPG/TXT files are required")
    output.mkdir(parents=True, exist_ok=False)
    dst = output / "external"
    dst.mkdir()
    cv.setNumThreads(1)
    seen = {}
    thumbs = {}
    stats = Counter()
    rows = []
    with ThreadPoolExecutor(3) as pool:
        for p, (row, thumb, labels, flags) in zip(paths, pool.map(inspect, paths)):
            family = p.stem.removesuffix("_flip")
            reason = "keep"
            ref = ""
            if thumb is None or "invalid" in flags:
                reason = "invalid"
            elif row["pixels"] in seen:
                reason = "exact"
                ref = seen[row["pixels"]]
            elif family in thumbs:
                ref = family + ".jpg"
                mae = cv.absdiff(thumb[:, ::-1], thumbs[family]).mean()
                row["flip_mae"] = round(float(mae), 3)
                reason = "flip" if mae < 5 else "check_flip"
            elif "_" not in family and not labels:
                reason = "unrelated_person_only"
            elif "_flip" in p.stem:
                flags.add("unpaired_flip")
            if thumb is not None:
                seen.setdefault(row["pixels"], p.name)
                thumbs.setdefault(family, thumb)
            if reason == "keep":
                shutil.copyfile(p, dst / p.name)
                (dst / p.with_suffix(".txt").name).write_text(
                    "".join(line + "\n" for line in labels)
                )
                row["kept_boxes"] = len(labels)
            row.update(action=reason, reference=ref, flags="|".join(sorted(flags)))
            rows.append(row)
            stats.update([reason, *flags])
    with (output / "external.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        w.writeheader()
        w.writerows(rows)
    print(
        stats, Counter((r.get("width"), r.get("height")) for r in rows).most_common(10)
    )
    print(
        sum(r["kept_boxes"] for r in rows),
        sum(r["action"] == "keep" and not r["kept_boxes"] for r in rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    clean(args.source, args.output)
