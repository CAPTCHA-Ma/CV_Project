"""Fixed-threshold evaluation on single-class YOLO images or consecutive videos from the same source; scored only on frames with human labels."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from detection.detector import DEFAULT_WEIGHTS, Detector
from measurement.homography import pixel_to_ground


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return (
        w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)
    )


def match(truth, predictions):
    """One-to-one IoU matching in descending confidence order."""
    hits = {}
    for index in sorted(
        range(len(predictions)), key=lambda i: -predictions[i]["confidence"]
    ):
        overlap, j = max(
            (
                (iou(predictions[index]["bbox"], b), k)
                for k, b in enumerate(truth)
                if k not in hits
            ),
            default=(0, None),
        )
        if overlap >= 0.5:
            hits[j] = index
    return hits


def targets(label, width, height):
    out = []
    for line in label.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        c, x, y, w, h = map(float, line.split())
        box = (
            (x - w / 2) * width,
            (y - h / 2) * height,
            (x + w / 2) * width,
            (y + h / 2) * height,
        )
        if c != 0 or not (
            w > 0
            and h > 0
            and min(box) >= -0.05
            and box[2] <= width + 0.05
            and box[3] <= height + 0.05
        ):
            raise ValueError(f"Invalid label {label}: {line}")
        out.append(box)
    return out


def distance_bin(value):
    if value is None:
        return "unknown"
    if not math.isfinite(value) or value < 0:
        raise ValueError("Distance must be a non-negative finite number")
    return "<3m" if value < 3 else "3-6m" if value < 6 else ">=6m"


def read_video(path, selected):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(path)
    try:
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index in selected:
                ref = cv2.imread(str(selected[index]))
                if (
                    ref is None
                    or ref.shape != frame.shape
                    or cv2.absdiff(ref, frame).mean() > 10
                ):
                    raise ValueError(f"Label frame does not match video {selected[index]} @ {index}")
            yield frame
            index += 1
        if index <= max(selected):
            raise ValueError(f"{path} is missing frame {max(selected)}")
    finally:
        cap.release()


def samples(images, videos, detector, ahead, gain):
    if not videos:
        if detector.temporal:
            raise ValueError("Multi-frame evaluation needs original frame indices and the matching consecutive rectified video")

        def stills():
            for p in images:
                im = cv2.imread(str(p))
                if im is None:
                    raise OSError(p)
                yield im if gain == 1 else cv2.convertScaleAbs(im, alpha=gain)

        for i, im, dets, ms in detector.stream(stills()):
            yield images[i], im, dets, ms
        return
    selected = defaultdict(dict)
    sources = {}
    for entry in videos:
        group, sep, path = entry.partition("=")
        if not sep or group in sources:
            raise ValueError("Specify each video only once as prefix=video_path")
        sources[group] = Path(path)
    for p in images:
        key = re.fullmatch(r"([^_]+)_.+_f(\d+)", p.stem)
        if not key:
            raise ValueError(f"Source frame index not found: {p}")
        group, index = key[1], int(key[2])
        if index in selected[group]:
            raise ValueError(f"Duplicate source frame: {p}")
        selected[group][index] = p
    if sources.keys() != selected.keys():
        raise ValueError(f"Video prefixes do not match: {sources.keys() ^ selected.keys()}")
    for group, path in sources.items():
        lookup = selected[group]
        for i, im, dets, ms in detector.stream(
            read_video(path, lookup), lookahead=ahead
        ):
            if i in lookup:
                yield lookup[i], im, dets, ms


def evaluate(a):
    images = sorted(
        p
        for p in a.images.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    if not images or len({p.stem for p in images}) != len(images):
        raise ValueError("Test images missing or duplicate file stems")
    metadata = {}
    if a.metadata:
        with a.metadata.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                key = (r["image"], int(r["box_index"]))
                if key in metadata:
                    raise ValueError(key)
                metadata[key] = r
    detector = Detector(
        a.weights,
        device=a.device,
        imgsz=a.imgsz,
        conf=a.conf,
        temporal=a.temporal,
        low=a.low,
        max_gap=a.max_gap,
    )
    detector.candidates(cv2.imread(str(images[0])))  # warm-up
    counts = Counter()
    groups = defaultdict(list)
    times = []
    records = []
    for p, im, dets, ms in samples(images, a.video, detector, a.lookahead, a.gain):
        h, w = im.shape[:2]
        gt = targets(a.labels / (p.stem + ".txt"), w, h)
        hits = match(gt, dets)
        times.append(ms)
        counts.update(
            tp=len(hits),
            fp=len(dets) - len(hits),
            fn=len(gt) - len(hits),
            negatives=int(not gt),
            false_alarm_frames=int(not gt and bool(dets)),
            multi=int(len(gt) > 1),
            multi_all_found=int(len(gt) > 1 and len(hits) == len(gt)),
        )
        gray = float(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).mean())
        for j, (x, y, r, b) in enumerate(gt):
            meta = metadata.pop((p.name, j), {})
            if meta.get("forward_m"):
                key = "measured/" + distance_bin(float(meta["forward_m"]))
            else:
                xy = (
                    pixel_to_ground((x + r) / 2, b)
                    if (w, h) == (1920, 1080) and a.estimate_range
                    else None
                )
                key = "estimated/" + distance_bin(xy[1] if xy else None)
            light = (
                "light/" + meta["lighting"]
                if meta.get("lighting")
                else "gray/" + ("low" if gray < 85 else "mid" if gray < 170 else "high")
            )
            for group in (key, light):
                groups[group].append(j in hits)
        records.append(
            dict(
                image=p.name,
                truth=gt,
                detections=dets,
                matches=hits,
                ms=ms,
                fp=len(dets) - len(hits),
                fn=len(gt) - len(hits),
            )
        )
    if metadata or len(records) != len(images):
        raise ValueError("Labels, images, or metadata do not fully match")
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    report = dict(
        images=len(records),
        **counts,
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
        mean_ms=float(np.mean(times)),
        median_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        recall_by_group={
            key: dict(hits=sum(v), total=len(v), recall=sum(v) / len(v))
            for key, v in groups.items()
        },
        sha256=hashlib.sha256(a.weights.read_bytes()).hexdigest(),
        config=vars(a),
    )
    a.output.parent.mkdir(exist_ok=True, parents=True)
    with a.output.open("x", encoding="utf8") as f:
        json.dump(
            dict(summary=report, frames=records),
            f,
            default=str,
            ensure_ascii=False,
            indent=2,
        )
    print(json.dumps(report, default=str, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--metadata", type=Path, help="image,box_index,forward_m,lighting"
    )
    parser.add_argument(
        "--estimate-range",
        action="store_true",
        help="Use self-collected calibration to group manual box bottoms by reference distance",
    )
    parser.add_argument(
        "--video", action="append", help="prefix=rectified_video; may be repeated"
    )
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--low", type=float, default=0.10)
    parser.add_argument("--max-gap", type=int, default=3)
    parser.add_argument("--temporal", action="store_true")
    parser.add_argument("--lookahead", type=int, default=0)
    parser.add_argument(
        "--gain",
        type=float,
        default=1.0,
        help="Brightness sensitivity test on static images: multiply all channels by this factor and clip to 255",
    )
    args = parser.parse_args()
    if (
        not math.isfinite(args.gain)
        or args.gain <= 0
        or (args.gain != 1 and args.video)
    ):
        parser.error("--gain must be positive and only applies to static images")
    if args.lookahead and not args.temporal:
        parser.error("--lookahead requires --temporal")
    if args.output.exists():
        parser.error("Specify a new output file")
    evaluate(args)
