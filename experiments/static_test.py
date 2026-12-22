"""Static multi-distance test driver (issue #10).

One clip per measured distance: the stand is fixed at a distance read with a
tape measure, the camera records a still scene, and that reading is the ground
truth for every frame of the clip.  The script runs the full pipeline through
:func:`main.run_pipeline`, so the per-detection log and the matching truth file
land in the same directory for :mod:`experiments.error_analysis`.

Detection (③) is still the simulated source until #8 delivers
``detection.detector``, so what this driver exercises today is the chain and the
statistics, not the model’s accuracy.  The truth is what was measured on site,
never a value copied from the output.
"""

import argparse
import csv
from pathlib import Path

from main import DEFAULT_CONFIG, load_system_config, run_pipeline

TRUTH_FIELDS = ("frame", "true_distance_m")


def write_truth(path, frames, distance_m):
    """Write one truth row per processed frame."""
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(TRUTH_FIELDS)
        for frame in range(1, frames + 1):
            writer.writerow((frame, f"{distance_m:.3f}"))


def run_static(source, distance_m, config_path=DEFAULT_CONFIG, frames=60, mode="camera",
               output_dir=None):
    """Run one static clip and write its truth file; returns the output directory."""
    directory = Path(output_dir or Path("outputs") / f"static_{distance_m:g}m")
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
    processed = run_pipeline(config, display=False)
    write_truth(directory / "truth.csv", processed, distance_m)
    return directory, processed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="clip recorded at this distance")
    parser.add_argument("--distance", type=float, required=True, help="tape-measured distance, m")
    parser.add_argument("--frames", type=int, default=60, help="frames to process, 0 = all")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mode", choices=("camera", "simulate"), default="camera")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.distance <= 0:
        parser.error("--distance must be positive")
    directory, processed = run_static(
        args.source, args.distance, args.config, args.frames, args.mode, args.output_dir
    )
    print(f"{processed} frame(s) at {args.distance:g} m -> {directory}")
    print("next: python -m experiments.error_analysis "
          f"--log {directory}\\pipeline_*.csv --truth {directory}\\truth.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
