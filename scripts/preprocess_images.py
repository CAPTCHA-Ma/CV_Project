"""Offline processing of raw MP4. Optionally migrate annotations from the cropped canvas to full-frame using a source frame manifest."""

import argparse
import csv
import sys
import json
import math
import time
import tempfile
import yaml
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))
from calibration.undistortion import load_camera, write_image  # noqa: E402
from scripts.sensor_mesh import MAP_STEP as S, SensorMeshWarp  # noqa: E402
from scripts.check_labels import check_label  # noqa: E402


def legacy_projection(camera):
    """Reconstruct the source annotation projection matrix. Both canvases share K, D; the source canvas is alpha=0 rectified then centre-cropped to 80%."""
    size = camera.image_size_wh
    p = cv.getOptimalNewCameraMatrix(camera.K, camera.D, size, 0.0, size)[0]
    center = (np.array(size) - 1) / 2
    p[:2, :2] /= 0.8
    p[:2, 2] = center + (p[:2, 2] - center) / 0.8
    return p


def grid(camera, projection=None):
    p = (camera.P if projection is None else projection).copy()
    p[:2, :2] /= S
    p[:2, 2] = (p[:2, 2] + 0.5) / S + 0.5
    size = tuple(math.ceil(n / S) + 2 for n in camera.image_size_wh)
    return cv.initUndistortRectifyMap(camera.K, camera.D, None, p, size, cv.CV_32FC2)[0]


def sample(g, xy):
    uv = (xy + 0.5) / S + 0.5
    i, j = np.floor(uv).astype(int).T
    x, y = (uv - np.floor(uv)).T[:, :, None]
    return (1 - y) * ((1 - x) * g[j, i] + x * g[j, i + 1]) + y * (
        (1 - x) * g[j + 1, i] + x * g[j + 1, i + 1]
    )


def warped(mesh, base, field, legacy=False):
    src = base
    for _ in range(4):
        d = -cv.remap(
            field,
            src / mesh.map_spacing,
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        src = base + d
    if legacy:
        high = (mesh.size - 1).astype("f")
        outside = (src < 0) | (src > high)
        if outside.any():
            room = np.where(d < 0, base, high - base)
            gain = np.min(room[outside] / np.maximum(abs(d[outside]), 1e-6))
            src = base + np.clip(gain, 0, 1) * d
    return src


def migrate(labels, old, new, initial, size):
    check_label(labels)
    boxes = []
    err = 0
    for line in labels.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        c, x, y, w, h = map(float, line.split())

        t = np.linspace(-0.5, 0.5, 33)
        pts = np.array(
            [(a, b) for u in t for a, b in [(u, 0.5), (u, -0.5), (0.5, u), (-0.5, u)]]
        )
        pts = np.clip((pts * [w, h] + [x, y]) * size - 0.5, 0, size - 1)
        target = sample(old, pts)
        q = cv.transform(pts[None], initial)[0]
        for _ in range(6):
            val = sample(new, q)
            jac = np.stack([(sample(new, q + v) - val) for v in np.eye(2)], axis=-1)
            q = np.clip(
                q + np.linalg.solve(jac, (target - val)[..., None])[..., 0], 0, size - 1
            )
        err = max(err, float(np.linalg.norm(sample(new, q) - target, axis=1).max()))
        lo, hi = (q.min(0) + 0.5) / size, (q.max(0) + 0.5) / size
        if not (hi > lo).all():
            raise ValueError(labels)
        boxes.append("0 " + " ".join(f"{v:.8f}" for v in np.r_[(lo + hi) / 2, hi - lo]))
    return "".join(b + "\n" for b in boxes), err


def process(job):
    a, path, todo = job
    cv.setNumThreads(2)
    start = time.time()
    out = a.out
    name = path.stem
    report = out / "logs" / (name + ".json")
    video = out / "videos" / (name + ".mp4")
    cam = load_camera(a.camera)
    size = cam.image_size_wh
    cap = cv.VideoCapture(str(path))
    fps = cap.get(5)
    count = int(cap.get(7))
    if (cap.get(3), cap.get(4)) != size or not fps > 0:
        raise ValueError(f"Video spec does not match calibration: {path}")
    # Demux Annex B so MP4 edit lists cannot discard a delayed final picture.
    scratch = tempfile.TemporaryDirectory(dir=out)
    if int(cap.get(6)).to_bytes(4, "little") == b"h264":
        cap.release()
        stream = Path(scratch.name) / "raw.h264"
        packets = cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_FORMAT, -1])
        with stream.open("wb") as f:
            while packets.grab():
                f.write(packets.retrieve()[1])
        packets.release()
        cap = cv.VideoCapture(str(stream))
        if not cap.isOpened():
            raise OSError(stream)
    base = grid(cam)
    if todo:
        p = legacy_projection(cam)
        old = grid(cam, p)
        init = (cam.P @ np.linalg.inv(p))[:2]
    meta = {}
    writer = cv.VideoWriter(str(video), cv.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise OSError(video)
    n = 0

    def render(frame, field):
        new = warped(mesh, base, field)
        if n in todo:
            fn = todo[n]
            txt, err = migrate(
                (a.labels / fn).with_suffix(".txt"),
                warped(mesh, old, field, True),
                new,
                init,
                np.array(size),
            )
            (out / "local" / Path(fn).with_suffix(".txt")).write_text(txt)
            meta[n] = [fn, err]
        dense = cv.resize(new, None, fx=S, fy=S)[S : S + size[1], S : S + size[0]]
        return cv.remap(
            frame, dense, None, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT
        )

    mesh = SensorMeshWarp(size, fps, render)
    while True:
        ok, im = cap.read()
        if not ok:
            break
        result = mesh.apply(im)
        if result is not None:
            writer.write(result)
            n += 1
    for result in mesh.flush():
        writer.write(result)
        n += 1
    writer.release()
    cap.release()
    scratch.cleanup()
    check = cv.VideoCapture(str(video))
    if not (
        n == count == check.get(7)
        and abs(fps - check.get(5)) < 0.0001
        and size == (check.get(3), check.get(4))
    ):
        raise OSError(f"Output spec or frame count mismatch: {video}")
    for i in range(n):
        if not check.grab():
            raise OSError(video)
        if i in todo or i == n // 2:
            ok, im = check.retrieve()
            if not ok:
                raise OSError(video)
            if i in todo:
                write_image(out / "local" / todo[i], im)
            if i == n // 2:
                write_image(out / "logs" / (name + ".jpg"), cv.resize(im, (640, 360)))
    check.release()
    if len(meta) != len(todo):
        raise ValueError(f"Frame index out of range: {path}")
    report.write_text(
        json.dumps(
            dict(frames=n, fps=fps, size=size, untracked=mesh.untracked, selected=meta)
        )
    )
    print(
        name,
        n,
        len(meta),
        round(time.time() - start, 1),
        video.stat().st_size,
        flush=True,
    )


def jobs_for(paths, labels, manifest):
    jobs = {p.stem: {} for p in paths}
    if not jobs or len(jobs) != len(paths):
        raise ValueError("Raw MP4 list is empty or has duplicate file names")
    if labels is None:
        return jobs
    expected = {p.name for p in labels.glob("*.jpg")}
    if not expected:
        raise ValueError("Manual review directory is empty")
    used = set()
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = Path(row["image"]).stem.replace(".", "_") + ".jpg"
            if name not in expected:
                continue
            key = Path(row["video"].replace(chr(92), "/")).stem.removesuffix(
                ".sensor-mesh-offline"
            )
            i = int(row["frame"])
            if key not in jobs or i < 0 or i in jobs[key] or name in used:
                raise ValueError(f"Missing source, invalid frame index, or duplicate: {name}")
            check_label((labels / name).with_suffix(".txt"))
            jobs[key][i] = name
            used.add(name)
    if used != expected:
        raise ValueError(f"Manifest is missing {len(expected - used)} images")
    return jobs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--camera", type=Path, default=ROOT / "configs/camera.yaml")
    parser.add_argument("--labels", type=Path, help="Manual annotation directory on the source canvas, with same-named JPG and TXT")
    parser.add_argument("--csv", type=Path, help="Frame manifest frames.csv recording source video and zero-based frame index")
    parser.add_argument("--workers", type=int, default=1)
    a = parser.parse_args()
    if bool(a.labels) != bool(a.csv) or a.workers < 1:
        parser.error("--labels and --csv must be provided together, and --workers must be >= 1")
    settings = yaml.safe_load(a.camera.read_text(encoding="utf8"))["rectification"]
    if settings["alpha"] != 0.5 or settings["crop"]:
        parser.error("Full-frame alpha=0.5 calibration is required")
    paths = sorted(a.raw.rglob("*.mp4"))
    jobs = jobs_for(paths, a.labels, a.csv)
    a.out.mkdir(parents=True, exist_ok=False)
    for folder in ("logs", "videos", "local"):
        (a.out / folder).mkdir()
    (a.out / "classes.txt").write_text("speed_bump\n")
    with ProcessPoolExecutor(a.workers) as pool:
        list(pool.map(process, [(a, p, jobs[p.stem]) for p in paths]))
