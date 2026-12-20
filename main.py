"""Realtime entry point for the speed-bump measurement pipeline (issue #6).

Each frame runs through the documented chain ①read_frame ②undistort
④extract_contact_point ⑤pixel_to_ground ⑥calculate_distance.  Detection (③) and
rendering (⑧) belong to #8 and #9 and are not implemented yet, so both modes
replay the simulated detections from ``configs/system.yaml``.  Swapping in the
real modules later should only replace :func:`simulated_detections`.

``simulate`` builds synthetic frames, so the loop runs without hardware.
``camera`` also reads the real source through :class:`camera.capture.FrameSource`
and is the mode that exercises resolution configuration and clean shutdown.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from calibration.undistortion import undistort
from camera.capture import FrameSource
from detection.contact_point import extract_contact_point
from measurement.distance import calculate_distance
from measurement.homography import pixel_to_ground

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "system.yaml"
DEFAULT_IMAGE_SIZE_WH = (1920, 1080)
DEFAULT_MAX_RANGE_M = 10.0
DEFAULT_SIMULATION_DETECTIONS = ((700.0, 720.0, 1220.0, 790.0),)
SYNTHETIC_FRAME_VALUE = 96
WINDOW_NAME = "speed bump pipeline"
EXIT_KEYS = (27, ord("q"))


def load_system_config(path=DEFAULT_CONFIG):
    """Read ``configs/system.yaml`` into a flat dict with validated values."""
    with Path(path).open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}
    camera = raw.get("camera") or {}
    run = raw.get("run") or {}
    pipeline = raw.get("pipeline") or {}
    simulation = raw.get("simulation") or {}

    config = {
        "source": camera.get("source", 0),
        "image_size_wh": tuple(
            int(value) for value in camera.get("image_size_wh", DEFAULT_IMAGE_SIZE_WH)
        ),
        "mode": str(run.get("mode", "simulate")),
        "max_frames": int(run.get("max_frames", 0)),
        "display": bool(run.get("display", True)),
        "contact_method": str(pipeline.get("contact_method", "p0")),
        "max_range_m": float(pipeline.get("max_range_m", DEFAULT_MAX_RANGE_M)),
        "detections": tuple(
            tuple(float(value) for value in box)
            for box in simulation.get("detections", DEFAULT_SIMULATION_DETECTIONS)
        ),
    }
    if config["mode"] not in ("camera", "simulate"):
        raise ValueError("run.mode must be 'camera' or 'simulate'")
    if config["contact_method"] not in ("p0", "p1"):
        raise ValueError("pipeline.contact_method must be 'p0' or 'p1'")
    if config["max_frames"] < 0:
        raise ValueError("run.max_frames must be >= 0")
    if config["max_range_m"] <= 0:
        raise ValueError("pipeline.max_range_m must be positive")
    return config


def simulated_detections(bboxes):
    """Return a ``detect()``-compatible callable replaying fixed boxes (③)."""
    fixed = tuple(
        {
            "class_id": 0,
            "class_name": "speed_bump",
            "confidence": 0.99,
            "bbox": tuple(float(value) for value in box),
        }
        for box in bboxes
    )

    def detect(frame):
        return [dict(detection) for detection in fixed]

    return detect


def process_frame(frame, detect, max_range_m=DEFAULT_MAX_RANGE_M, contact_method="p0"):
    """Run ②–⑥ on one raw frame.

    Returns ``(rectified, results)``; ``results`` holds one entry per detection
    with ``contact`` and ``distance`` set to ``None`` when that stage is invalid.
    """
    rectified = undistort(frame)
    results = []
    for detection in detect(rectified):
        point = extract_contact_point(rectified, detection["bbox"], method=contact_method)
        ground = pixel_to_ground(*point, max_range_m=max_range_m) if point is not None else None
        distance = calculate_distance(ground, max_range_m=max_range_m) if ground is not None else None
        results.append({**detection, "contact": point, "distance": distance})
    return rectified, results


def format_result(detection):
    """One log line per result.  Invalid distances are printed, never skipped."""
    bbox = "({:.0f}, {:.0f}, {:.0f}, {:.0f})".format(*detection["bbox"])
    if detection["distance"] is None:
        return f"  bbox={bbox}  distance=invalid"
    distance = detection["distance"]
    u, v = detection["contact"]
    return (
        f"  bbox={bbox}  contact=({u:.0f}, {v:.0f})  "
        f"forward={distance['forward']:.3f}m  "
        f"ground={distance['ground']:.3f}m  "
        f"lateral={distance['lateral']:.3f}m"
    )


def synthetic_frame(image_size_wh):
    """Flat gray BGR frame at the configured size, used instead of ①."""
    width, height = image_size_wh
    return np.full((height, width, 3), SYNTHETIC_FRAME_VALUE, dtype=np.uint8)


def run_pipeline(config, display=None):
    """Drive the frame loop until the limit is reached or the source ends."""
    show = config["display"] if display is None else display
    limit = config["max_frames"] or None
    detect = simulated_detections(config["detections"])

    try:
        if config["mode"] == "camera":
            with FrameSource(config["source"], config["image_size_wh"]) as source:
                return _run_loop(source.read_frame, detect, config, limit, show)
        frame = synthetic_frame(config["image_size_wh"])
        return _run_loop(lambda: frame, detect, config, limit, show)
    finally:
        if show:
            cv2.destroyAllWindows()


def _run_loop(read_frame, detect, config, limit, show):
    """Process frames from ``read_frame`` and return how many were handled."""
    processed = 0
    while limit is None or processed < limit:
        frame = read_frame()
        if frame is None:
            break
        rectified, results = process_frame(
            frame, detect, config["max_range_m"], config["contact_method"]
        )
        processed += 1
        print(f"frame {processed}: {len(results)} detection(s)")
        for detection in results:
            print(format_result(detection))
        if show:
            cv2.imshow(WINDOW_NAME, rectified)
            if cv2.waitKey(1) & 0xFF in EXIT_KEYS:
                break
    print(f"{processed} frame(s) processed")
    return processed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mode", choices=("camera", "simulate"), help="override run.mode")
    parser.add_argument("--source", help="override camera.source (0 or a video path)")
    parser.add_argument("--max-frames", type=int, help="override run.max_frames, 0 = all")
    parser.add_argument("--no-display", action="store_true", help="do not open a window")
    args = parser.parse_args(argv)

    config = load_system_config(args.config)
    if args.mode is not None:
        config["mode"] = args.mode
    if args.source is not None:
        config["source"] = int(args.source) if args.source.isdigit() else args.source
    if args.max_frames is not None:
        config["max_frames"] = args.max_frames

    try:
        run_pipeline(config, display=False if args.no_display else None)
    except KeyboardInterrupt:
        print("interrupted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
