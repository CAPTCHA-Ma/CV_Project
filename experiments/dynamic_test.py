"""Moving-approach test driver (issue #10).

The stand moves towards a bump while the camera records.  Ground truth changes
every frame, so it is entered by hand into ``frame,true_distance_m`` using the
road markings: a marker is painted at each measured distance, the frame where
the stand crosses a marker is read off the clip, and those pairs become the
truth table.  Everything between markers is left out of the table instead of
being interpolated, so the comparison never mixes measured and invented values.

The driver normalises and validates that table, reruns the pipeline through
:func:`main.run_pipeline`, and drops the log next to it for
:mod:`experiments.error_analysis`.
"""

import argparse
import csv
import math
from pathlib import Path

from main import DEFAULT_CONFIG, load_system_config, run_pipeline

TRUTH_FIELDS = ("frame", "true_distance_m")


def load_truth(path):
    """Read and validate a ``frame,true_distance_m`` table."""
    with Path(path).open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"truth table is empty: {path}")
    truth = []
    seen = set()
    for row in rows:
        frame_value = float(row["frame"])
        distance = float(row["true_distance_m"])
        if not math.isfinite(frame_value) or not math.isfinite(distance):
            raise ValueError(f"truth values must be finite: {row}")
        frame = int(frame_value)
        if frame != frame_value or frame <= 0:
            raise ValueError(f"frame must be a positive integer: {row}")
        if distance <= 0:
            raise ValueError(f"true_distance_m must be positive: {row}")
        if frame in seen:
            raise ValueError(f"duplicate truth frame: {frame}")
        seen.add(frame)
        truth.append((frame, distance))
    frames = [frame for frame, _ in truth]
    if frames != sorted(frames):
        raise ValueError("truth frames must be sorted ascending")
    return truth


def write_truth(path, truth):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(TRUTH_FIELDS)
        for frame, distance in truth:
            writer.writerow((frame, f"{distance:.3f}"))


def run_dynamic(source, truth_path, config_path=DEFAULT_CONFIG, frames=0, mode="camera",
                output_dir=None, detection=None, stabilize=None):
    """Run one approach clip against a truth table; returns the output directory."""
    truth = load_truth(truth_path)
    directory = Path(output_dir or Path("outputs") / f"dynamic_{Path(truth_path).stem}")
    directory.mkdir(parents=True, exist_ok=True)
    config = load_system_config(config_path)
    config.update(
        {
            "mode": mode,
            "source": source,
            "max_frames": frames,
            "display": False,
            "log": True,
            "log_dir": str(directory),
        }
    )
    if detection is not None:
        if detection not in ("simulated", "model"):
            raise ValueError("detection must be 'simulated' or 'model'")
        config["detection"] = detection
    if stabilize is not None:
        config["stabilize"] = bool(stabilize)
    processed = run_pipeline(config, display=False)
    write_truth(directory / "truth.csv", truth)
    return directory, processed, truth


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="approach clip")
    parser.add_argument("--truth", required=True, type=Path, help="frame,true_distance_m table")
    parser.add_argument("--frames", type=int, default=0, help="frames to process, 0 = all")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mode", choices=("camera", "simulate"), default="camera")
    parser.add_argument("--detection", choices=("simulated", "model"), default=None,
                        help="override pipeline.detection (use 'model' for real experiments)")
    parser.add_argument("--stabilize", action=argparse.BooleanOptionalAction, default=None,
                        help="override pipeline.stabilize")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.frames < 0:
        parser.error("--frames must be >= 0")
    directory, processed, truth = run_dynamic(
        args.source, args.truth, args.config, args.frames, args.mode, args.output_dir,
        detection=args.detection, stabilize=args.stabilize,
    )
    print(f"{processed} frame(s), {len(truth)} truth rows -> {directory}")
    print("next: python -m experiments.error_analysis "
          f"--log {directory}\\pipeline_*.csv --truth {directory}\\truth.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
