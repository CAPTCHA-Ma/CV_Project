"""Realtime entry point for the speed-bump measurement pipeline (#6, #9).

Each frame runs through the documented chain ①read_frame ②undistort → stabilize ③detect
④extract_contact_point ⑤pixel_to_ground ⑥calculate_distance ⑦associate +
filter_distance ⑧render.

``simulate`` builds synthetic frames and replays the detections from
``configs/system.yaml``, so the whole loop runs without hardware.  ``camera``
reads the real source through :class:`camera.capture.FrameSource`.  Setting
``pipeline.detection: model`` switches ③ to ``detection.detector`` with optional causal stabilization before inference.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from calibration.undistortion import undistort
from camera.capture import FrameSource
from detection.stabilization import PreparedFrame, prepare_frames
from experiments.pipeline_logger import PipelineLogger
from measurement.distance import calculate_distance
from measurement.homography import pixel_to_ground
from tracking.distance_filter import DistanceFilter
from tracking.tracker import Tracker
from visualization.renderer import render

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
    tracking = raw.get("tracking") or {}
    filtering = raw.get("filter") or {}
    simulation = raw.get("simulation") or {}

    config = {
        "source": camera.get("source", 0),
        "image_size_wh": tuple(
            int(value) for value in camera.get("image_size_wh", DEFAULT_IMAGE_SIZE_WH)
        ),
        "mode": str(run.get("mode", "simulate")),
        "max_frames": int(run.get("max_frames", 0)),
        "display": bool(run.get("display", True)),
        "log": bool(run.get("log", True)),
        "log_dir": str(run.get("log_dir", "outputs")),
        "detection": str(pipeline.get("detection", "simulated")),
        "stabilize": pipeline.get("stabilize", True),
        "contact_method": str(pipeline.get("contact_method", "p0")),
        "max_range_m": float(pipeline.get("max_range_m", DEFAULT_MAX_RANGE_M)),
        "iou_threshold": float(tracking.get("iou_threshold", 0.3)),
        "max_age": int(tracking.get("max_age", 5)),
        "filter_alpha": float(filtering.get("alpha", 0.5)),
        "detections": tuple(
            tuple(float(value) for value in box)
            for box in simulation.get("detections", DEFAULT_SIMULATION_DETECTIONS)
        ),
    }
    if not isinstance(config["stabilize"], bool):
        raise ValueError("pipeline.stabilize must be a boolean")
    if config["mode"] not in ("camera", "simulate"):
        raise ValueError("run.mode must be 'camera' or 'simulate'")
    if config["detection"] not in ("simulated", "model"):
        raise ValueError("pipeline.detection must be 'simulated' or 'model'")
    if config["contact_method"] not in ("p0", "p1", "center"):
        raise ValueError("pipeline.contact_method must be 'p0', 'p1', or 'center'")
    if config["max_frames"] < 0:
        raise ValueError("run.max_frames must be >= 0")
    if config["max_range_m"] <= 0:
        raise ValueError("pipeline.max_range_m must be positive")
    if config["max_age"] < 0:
        raise ValueError("tracking.max_age must be >= 0")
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


def build_detector(config):
    """Pick the ③ implementation: repository detections or model detections."""
    if config["detection"] == "simulated":
        return simulated_detections(config["detections"])
    from detection.detector import default_detector

    model = default_detector()
    model.reset()
    return model.detect


def process_frame(
    frame,
    detect,
    tracker=None,
    distance_filter=None,
    max_range_m=DEFAULT_MAX_RANGE_M,
    contact_method="p0",
    stabilizer=None,
    timings=None,
):
    """Run ②–⑦ on one raw or preprocessed frame.

    Returns ``(display_frame, results)``; every result carries ``track_id``,
    ``contact``, ``raw_distance`` and the filtered ``distance``.  A stage that
    cannot produce a value reports ``None`` instead of raising, so one bad
    target never hides the others.
    """
    tracker = Tracker() if tracker is None else tracker
    distance_filter = DistanceFilter() if distance_filter is None else distance_filter
    prepared = (
        frame if isinstance(frame, PreparedFrame)
        else PreparedFrame.prepare(frame, stabilizer, undistort)
    )
    rectified, image, mapping = prepared.rectified, prepared.image, prepared.mapping
    if timings is not None:
        timings["stabilize_ms"] = prepared.stabilize_ms
    results = []
    for detection in tracker.associate(detect(image)):
        display_point, point = mapping.contacts(rectified, detection["bbox"], contact_method)
        ground = pixel_to_ground(*point, max_range_m=max_range_m) if point is not None else None
        raw = calculate_distance(ground, max_range_m=max_range_m) if ground is not None else None
        results.append(
            {
                **detection,
                "contact": display_point,
                "calibrated_contact": point,
                "raw_distance": raw,
                "distance": distance_filter.filter_distance(detection["track_id"], raw),
            }
        )
    return image, results


def format_result(detection):
    """One log line per result.  Invalid distances are printed, never skipped."""
    bbox = "({:.0f}, {:.0f}, {:.0f}, {:.0f})".format(*detection["bbox"])
    head = f"  #{detection.get('track_id', '-')} bbox={bbox}"
    if detection["distance"] is None:
        return f"{head}  distance=invalid"
    distance = detection["distance"]
    u, v = detection["contact"]
    return (
        f"{head}  contact=({u:.0f}, {v:.0f})  "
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
    detect = build_detector(config)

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
    stabilize = config["detection"] == "model" and config.get("stabilize", True)

    def source_frames():
        count = 0
        while limit is None or count < limit:
            frame = read_frame()
            if frame is None:
                break
            yield frame
            count += 1

    stream = prepare_frames(source_frames(), stabilize, undistort)
    tracker = Tracker(config["iou_threshold"], config["max_age"])
    distance_filter = DistanceFilter(config["filter_alpha"], config["max_age"])
    logger = PipelineLogger(config["log_dir"]) if config["log"] else None
    processed = 0
    previous = None
    try:
        for frame in stream:
            started = frame.started
            timings = {}
            inference_started = time.perf_counter()
            distance_filter.begin_frame()
            image, results = process_frame(
                frame,
                _timed(detect, timings),
                tracker,
                distance_filter,
                config["max_range_m"],
                config["contact_method"],
                timings=timings,
            )
            distance_filter.end_frame()
            timings["measure_ms"] = max(
                0.0, (time.perf_counter() - inference_started) * 1000.0 - timings["detect_ms"]
            )
            processed += 1

            now = time.perf_counter()
            fps = None if previous is None else 1.0 / max(now - previous, 1e-9)
            previous = now
            for result in results:
                result["fps"] = fps

            render_started = time.perf_counter()
            rendered = render(image, results, fps)
            timings["render_ms"] = (time.perf_counter() - render_started) * 1000.0
            timings["total_ms"] = (time.perf_counter() - started) * 1000.0

            print(f"frame {processed}: {len(results)} detection(s)")
            for result in results:
                print(format_result(result))
            if logger is not None:
                logger.log(processed, results, timings)
            if show:
                cv2.imshow(WINDOW_NAME, rendered)
                if cv2.waitKey(1) & 0xFF in EXIT_KEYS:
                    break
    finally:
        stream.close()
        if logger is not None:
            logger.close()
    print(f"{processed} frame(s) processed")
    return processed


def _timed(detect, timings):
    """Wrap ``detect`` so its cost is recorded in ``timings['detect_ms']``."""

    def wrapper(frame):
        started = time.perf_counter()
        detections = detect(frame)
        timings["detect_ms"] = (time.perf_counter() - started) * 1000.0
        return detections

    return wrapper


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mode", choices=("camera", "simulate"), help="override run.mode")
    parser.add_argument("--source", help="override camera.source (0 or a video path)")
    parser.add_argument("--max-frames", type=int, help="override run.max_frames, 0 = all")
    parser.add_argument("--no-display", action="store_true", help="do not open a window")
    parser.add_argument("--no-log", action="store_true", help="do not write outputs/*.csv")
    parser.add_argument("--detection", choices=("simulated", "model"), help="override pipeline.detection")
    parser.add_argument("--stabilize", action=argparse.BooleanOptionalAction, default=None,
                        help="stabilize the stream before model inference")
    args = parser.parse_args(argv)

    config = load_system_config(args.config)
    if args.detection is not None:
        config["detection"] = args.detection
    if args.stabilize is not None:
        config["stabilize"] = args.stabilize
    if args.mode is not None:
        config["mode"] = args.mode
    if args.source is not None:
        config["source"] = int(args.source) if args.source.isdigit() else args.source
    if args.max_frames is not None:
        config["max_frames"] = args.max_frames
    if args.no_log:
        config["log"] = False

    try:
        run_pipeline(config, display=False if args.no_display else None)
    except KeyboardInterrupt:
        print("interrupted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
