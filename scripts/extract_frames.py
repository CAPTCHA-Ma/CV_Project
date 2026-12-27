"""Select speed-bump frames to label from stabilized videos. Run scan first, then extract."""

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
YOLO = ROOT / "weights" / "yolov4"
DEFAULT_INPUT = ROOT / "data" / "stabilized"
DEFAULT_OUTPUT = ROOT / "data" / "candidates"
VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


def videos(source):
    if source.is_dir():
        files = sorted(p for p in source.rglob("*")
                       if p.is_file() and p.suffix.lower() in VIDEO_TYPES)
    else:
        files = [source] if source.is_file() and source.suffix.lower() in VIDEO_TYPES else []
    if not files:
        raise ValueError(f"No videos found: {source}")
    return files


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError(f"Cannot open video or invalid frame rate: {path}")
    return cap, fps


def scan(args):
    paths = videos(args.input)
    if args.scan.exists():
        raise FileExistsError(f"Scan record already exists; pass a new --scan path: {args.scan}")
    # OpenCV's Darknet Region layer already folds objectness into each class score.
    net = cv2.dnn.readNetFromDarknet(str(args.cfg), str(args.weights))
    layers = net.getUnconnectedOutLayersNames()
    args.scan.parent.mkdir(parents=True, exist_ok=True)
    partial = args.scan.with_name(args.scan.name + ".partial")
    with partial.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["video", "frame", "fps", "score"])
        for i, path in enumerate(paths, 1):
            cap, fps = open_video(path)
            step = max(1, round(fps / args.scan_fps))
            count = hits = 0
            try:
                while cap.grab():
                    idx = count
                    count += 1
                    if idx % step:
                        continue
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise OSError(f"Decode failed: {path} frame {idx}")
                    blob = cv2.dnn.blobFromImage(frame, 1 / 255, (512, 288), swapRB=True)
                    net.setInput(blob)
                    heads = net.forward(layers)
                    if args.class_id >= heads[0].shape[-1] - 5:
                        raise ValueError("Class id is out of range for the model")
                    score = max(float(h[:, 5 + args.class_id].max()) for h in heads)
                    writer.writerow([path.resolve(), idx, fps, f"{score:.6f}"])
                    hits += score >= 0.5
                if not count or count < cap.get(cv2.CAP_PROP_FRAME_COUNT) - 1:
                    raise OSError(f"Video was not fully decoded: {path}, read {count} frames")
                file.flush()
                print(f"[{i}/{len(paths)}] {path.name}  frames {count}  samples with score >= 0.5: {hits}", flush=True)
            finally:
                cap.release()
    partial.rename(args.scan)


def road_patch(frame):
    # Evaluate sharpness and similarity on the road area only; save the full frame.
    road = frame[frame.shape[0] * 2 // 5:]
    small = cv2.resize(road, (480, 162), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def ssim(a, b):
    """Grayscale local SSIM with a 7x7 mean window, pixel range 0..255."""
    x, y = a.astype(np.float32), b.astype(np.float32)

    def mean(z):
        return cv2.blur(z, (7, 7))

    mx, my = mean(x), mean(y)
    cov = mean(x * y) - mx * my
    var_sum = mean(x * x + y * y) - mx * mx - my * my
    luminance = (2 * mx * my + 6.5025) / (mx * mx + my * my + 6.5025)
    return float((luminance * (2 * cov + 58.5225) / (var_sum + 58.5225)).mean())


def best_frames(cap, fps, hits, args):
    """Pick the sharpest frame per time window. Overlapping hit ranges are decoded and emitted only once."""
    before, after = round(args.before * fps), round(args.after * fps)
    rate = min(fps, args.fps)
    pos = idx = 0
    best = None
    while pos < len(hits) and cap.grab():
        while pos < len(hits) and hits[pos][0] + after < idx:
            pos += 1
        if pos == len(hits):
            break
        if idx >= hits[pos][0] - before:
            ok, frame = cap.retrieve()
            if not ok:
                raise OSError(f"Failed to decode frame {idx}")
            patch = road_patch(frame)
            sharp = cv2.Laplacian(patch, cv2.CV_32F).var()
            window = int(idx * rate / fps)
            if best is not None and best[0] != window:
                yield best[1:]
                best = None
            if best is None or sharp > best[1]:
                best = (window, sharp, idx, frame, patch)
        idx += 1
    if hits and idx <= hits[-1][0]:
        raise OSError("Video is shorter than the scan record; check whether the input changed")
    if best is not None:
        yield best[1:]


def extract(args):
    groups = {}
    with args.scan.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            path = Path(row["video"])
            fps, hits = groups.setdefault(path, (float(row["fps"]), []))
            score = float(row["score"])
            if score >= args.conf:
                hits.append((int(row["frame"]), score))
    if not groups:
        raise ValueError("Scan record is empty")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(f"Output directory is not empty; pass a new -o directory: {args.output}")
    images = args.output / "images"
    images.mkdir(parents=True)
    total = 0
    with (args.output / "frames.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "video", "frame", "seconds", "sharpness",
                         "ssim_previous", "nearby_hit_frame", "nearby_hit_score"])
        for i, (path, (source_fps, hits)) in enumerate(groups.items(), 1):
            cap, fps = open_video(path)
            saved = 0
            previous = None
            try:
                if not math.isclose(fps, source_fps):
                    raise ValueError(f"Video frame rate changed; rescan: {path}")
                for sharp, idx, frame, patch in best_frames(cap, fps, hits, args):
                    similarity = ssim(previous, patch) if previous is not None else None
                    if similarity is not None and similarity >= args.ssim:
                        continue
                    name = f"v{i:03d}_{path.stem.replace(' ', '_')}_f{idx:07d}.jpg"
                    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 96])
                    if not ok:
                        raise OSError(f"Image encoding failed: {name}")
                    data.tofile(images / name)
                    hit, score = min(hits, key=lambda h: abs(h[0] - idx))
                    writer.writerow([name, path, idx, round(idx / fps, 4), round(float(sharp), 3),
                                     "" if similarity is None else round(similarity, 5), hit, score])
                    saved += 1
                    previous = patch
            finally:
                cap.release()
            file.flush()
            total += saved
            print(f"[{i}/{len(groups)}] {path.name}  {saved} images", flush=True)
    print(f"Exported {total} candidate frames: {images}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    locate = sub.add_parser("scan", help="Run YOLOv4 sparsely and cache the speed-bump score at each sample")
    locate.add_argument("input", type=Path, nargs="?", default=DEFAULT_INPUT,
                        help="Single video or directory; default data/stabilized")
    locate.add_argument("--cfg", type=Path, default=YOLO / "detector.cfg")
    locate.add_argument("--weights", type=Path,
                        default=YOLO / "detector.weights")
    locate.add_argument("--class-id", type=int, default=1, help="Speed-bump class id in the scan model; default 1")
    locate.add_argument("--scan-fps", type=float, default=2, help="Detections per second; default 2")
    export = sub.add_parser("extract", help="Read the scan record and export candidate images for labelling")
    for command in (locate, export):
        command.add_argument("--scan", type=Path, default=DEFAULT_OUTPUT / "scan.csv",
                             help="Scan record path; default data/candidates/scan.csv")
    export.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT / "selected")
    export.add_argument("--fps", type=float, default=6, help="Selection windows per second; default 6")
    export.add_argument("--conf", type=float, default=0.5, help="Detection score that triggers extraction; default 0.5")
    export.add_argument("--before", type=float, default=0.5, help="Seconds to extend before the hit; default 0.5")
    export.add_argument("--after", type=float, default=0.25, help="Seconds to extend after the hit; default 0.25")
    export.add_argument("--ssim", type=float, default=0.96, help="Similarity threshold for deduplication; default 0.96")
    args = parser.parse_args()
    try:
        if args.action == "scan":
            if args.class_id < 0 or not 0 < args.scan_fps < math.inf:
                parser.error("Class id must be non-negative and scan rate must be positive")
            scan(args)
        else:
            if not 0 < args.fps < math.inf or not all(
                    0 <= v < math.inf for v in (args.before, args.after)):
                parser.error("Extraction rate must be positive and extension seconds non-negative")
            if not (0 < args.conf <= 1 and 0 < args.ssim <= 1):
                parser.error("conf and ssim must be in (0, 1]")
            extract(args)
    except (OSError, ValueError, KeyError, cv2.error) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
