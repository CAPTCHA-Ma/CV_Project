"""Batch pre-label speed bumps with YOLOv4, outputting images and same-named TXT files for review in YOLO Label."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "weights" / "yolov4"
FORMATS = {".jpg", ".jpeg", ".png", ".bmp"}


def collect(source, output):
    if not source.is_dir():
        raise ValueError(f"Input directory not found: {source}")
    if output == source or source.is_relative_to(output):
        raise ValueError("Output directory cannot be the input directory or its parent")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Output directory is not empty; pass a new directory to avoid overwriting reviewed labels: {output}")

    images = []
    stems = {}
    for path in sorted(source.rglob("*")):
        if path.is_relative_to(output) or path.suffix.lower() not in FORMATS or not path.is_file():
            continue
        # Some labeling tools truncate file names at the first dot. Flatten into one directory and record the original path.
        stem = path.stem.replace(".", "_")
        key = stem.casefold()
        if key in stems:
            raise ValueError(f"Output label names collide; process separately or rename: {stems[key]} and {path}")
        stems[key] = path
        images.append((path, stem + path.suffix.lower()))
    if not images:
        raise ValueError("No JPG, JPEG, PNG, or BMP images under the input directory")
    return images


def predict(images, model, threshold, tmp, *, cfg=None, weights=None, names=None):
    exe = model / "darknet.exe"
    cfg = cfg.resolve() if cfg else model / "detector.cfg"
    weights = weights.resolve() if weights else model / "detector.weights"
    names = names.resolve() if names else model / "obj.names"
    for path in (exe, cfg, weights, names):
        if not path.is_file():
            raise FileNotFoundError(f"Missing model file: {path}")
    if names.read_text(encoding="utf-8-sig").splitlines() != ["person", "speedbump"]:
        raise ValueError("Pre-label model classes must be person, speedbump in order; check obj.names")

    # Darknet writes predictions.jpg. Isolate the working directory and use short file names to support non-ASCII paths.
    shutil.copytree(model / "data/labels", tmp / "data/labels")
    shutil.copyfile(names, tmp / "obj.names")
    (tmp / "obj.data").write_text("classes = 2\nnames = obj.names\n", encoding="ascii")
    aliases = []
    for i, (path, _) in enumerate(images):
        alias = f"{i:07d}{path.suffix.lower()}"
        try:
            os.link(path, tmp / alias)
        except OSError:  # hard links do not work across drives
            shutil.copyfile(path, tmp / alias)
        aliases.append(alias)

    cmd = [exe, "detector", "test", "obj.data", cfg, weights,
           "-dont_show", "-thresh", str(threshold), "-out", "boxes.json"]
    print(f"Running YOLOv4 on {len(images)} images...", flush=True)
    result = subprocess.run(cmd, cwd=tmp, input=("\n".join(aliases) + "\n").encode("ascii"),
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    errors = result.stderr.decode(errors="replace")
    if result.returncode or "Cannot load image" in errors or not (tmp / "boxes.json").is_file():
        raise RuntimeError(f"Darknet inference failed (exit code {result.returncode}): {errors[-1200:]}")
    records = json.loads((tmp / "boxes.json").read_text(encoding="utf-8"))
    if len(records) != len(images):
        raise ValueError(f"Model returned {len(records)} records, expected {len(images)}")
    for record, alias in zip(records, aliases):
        if record["filename"] != alias:
            raise ValueError(f"Image and inference result order mismatch: {alias}")
    return records


def annotation(obj, threshold):
    # Pre-label model class 0 is person, 1 is speed bump. Single-class output maps speed bumps to 0.
    if obj["class_id"] != 1 or obj["confidence"] < threshold:
        return None
    box = obj["relative_coordinates"]
    x, y, w, h = (float(box[k]) for k in ("center_x", "center_y", "width", "height"))
    if not all(math.isfinite(v) for v in (x, y, w, h, obj["confidence"])):
        raise ValueError("Detection result contains non-finite values")
    left, right = max(0, x - w / 2), min(1, x + w / 2)
    top, bottom = max(0, y - h / 2), min(1, y + h / 2)
    if right <= left or bottom <= top:
        return None
    values = ((left + right) / 2, (top + bottom) / 2, right - left, bottom - top)
    return "0 " + " ".join(f"{v:.8f}" for v in values)


def export(images, records, output, threshold):
    folder = output / "images"
    folder.mkdir(parents=True)
    (output / "classes.txt").write_text("speed_bump\n", encoding="ascii")
    total = empty = 0
    with (output / "review.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "source", "boxes", "min_confidence"])
        for (source, name), record in zip(images, records, strict=True):
            boxes = {}
            for obj in record["objects"]:
                line = annotation(obj, threshold)
                if line:
                    boxes[line] = max(boxes.get(line, 0), obj["confidence"])
            target = folder / name
            shutil.copyfile(source, target)
            target.with_suffix(".txt").write_text("".join(line + "\n" for line in boxes),
                                                  encoding="ascii")
            writer.writerow([name, source, len(boxes), min(boxes.values(), default="")])
            total += len(boxes)
            empty += not boxes
    print(f"{len(images)} images, {total} speed-bump boxes, {empty} empty labels. Output directory: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input image directory (recursive)")
    parser.add_argument("-o", "--output", required=True, type=Path, help="New or empty output directory")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold; default 0.25")
    parser.add_argument("--model-dir", type=Path, default=MODEL, help="YOLOv4 model directory; default weights/yolov4")
    parser.add_argument("--cfg", type=Path, help="Model config; defaults to detector.cfg in the model directory")
    parser.add_argument("--weights", type=Path, help="Pre-label weights; defaults to detector.weights in the model directory")
    parser.add_argument("--names", type=Path, help="Class names file; defaults to obj.names in the model directory")
    args = parser.parse_args()
    if not 0 < args.conf <= 1:
        parser.error("--conf must be in (0, 1]")
    output = args.output.resolve()
    try:
        images = collect(args.input.resolve(), output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as work:
            records = predict(images, args.model_dir.resolve(), args.conf, Path(work),
                              cfg=args.cfg, weights=args.weights, names=args.names)
        export(images, records, output, args.conf)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(1, f"Pre-label failed: {exc}\n")


if __name__ == "__main__":
    main()
