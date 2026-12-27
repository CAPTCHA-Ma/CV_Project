"""Accuracy, fluctuation and timing statistics over a pipeline log (issue #10).

Input is what #9 already produces — the per-detection CSV under ``outputs/`` — plus
a ``frame,true_distance_m`` truth table measured on site.  The report keeps the
raw and the filtered distance side by side so the filter can be judged instead of
assumed, and it never drops invalid frames silently: they count in the detection
and validity rates even though they cannot enter an error metric.

Only records whose frame appears in the truth table are scored; a frame with no
truth is reported as uncovered rather than compared against a guessed value.
"""

import argparse
import csv
import statistics
from datetime import datetime
from pathlib import Path

TRUTH_FIELDS = ("frame", "true_distance_m")
RESPONSE_BAND = 0.1
REPORT_FIELDS = ("metric", "value", "unit")


def load_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_truth(path):
    truth = {}
    for row in load_rows(path):
        truth[int(float(row["frame"]))] = float(row["true_distance_m"])
    return truth


def _float(value):
    return None if value in (None, "") else float(value)


def _mean(values):
    return sum(values) / len(values) if values else None


def _percentile(values, fraction):
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(sorted(values), n=100, method="inclusive")[
        min(99, int(fraction * 100) - 1)
    ]


def _error_scores(errors, apes):
    if not errors:
        return {"n": 0, "mae": None, "rmse": None, "bias": None, "mape": None}
    return {
        "n": len(errors),
        "mae": _mean([abs(error) for error in errors]),
        "rmse": (_mean([error * error for error in errors])) ** 0.5,
        "bias": _mean(errors),
        "mape": _mean(apes) if apes else None,
    }


def _has_detection(row):
    """True for detection rows; frame rows for no-detection frames are blank."""
    return any(
        row.get(key) not in (None, "") for key in ("track_id", "class_name", "x1")
    )


def _column_scores(rows, truth, column):
    errors = []
    apes = []
    for row in rows:
        value = _float(row.get(column))
        frame = int(row["frame"])
        if value is None or frame not in truth:
            continue
        error = value - truth[frame]
        errors.append(error)
        if truth[frame] > 0:
            apes.append(abs(error) / truth[frame] * 100.0)
    return _error_scores(errors, apes)


def _jitter(rows, column, jump_threshold):
    series = {}
    for row in rows:
        value = _float(row.get(column))
        if value is None:
            continue
        series.setdefault(row["track_id"], []).append(value)
    deltas = [
        abs(later - earlier)
        for values in series.values()
        for earlier, later in zip(values, values[1:])
    ]
    return {
        "mean_abs_delta": _mean(deltas),
        "jumps": sum(1 for delta in deltas if delta > jump_threshold),
    }


def _response_delay(rows, truth):
    """Frames between the raw and the filtered estimate entering the final band."""
    if not truth:
        return None
    final = truth[max(truth)]
    band = abs(final) * RESPONSE_BAND

    def first_frame(column):
        for row in sorted(rows, key=lambda item: int(item["frame"])):
            value = _float(row.get(column))
            if value is not None and abs(value - final) <= band:
                return int(row["frame"])
        return None

    raw_frame = first_frame("forward_raw")
    filtered_frame = first_frame("forward")
    if raw_frame is None or filtered_frame is None:
        return None
    return filtered_frame - raw_frame


def _first_rows(rows):
    frames = {}
    for row in rows:
        frames.setdefault(int(row["frame"]), row)
    return [frames[frame] for frame in sorted(frames)]


def compute_metrics(rows, truth, jump_threshold=0.3):
    """Return a flat ``{metric: value}`` mapping, ``None`` when not computable."""
    first_rows = _first_rows(rows)
    frames = len(first_rows)
    detection_rows = [row for row in rows if _has_detection(row)]
    detections = len(detection_rows)
    frames_with_detection = sum(
        1 for row_set in _frames(rows) if any(_has_detection(row) for row in row_set)
    )
    valid = sum(1 for row in detection_rows if _float(row.get("forward")) is not None)

    raw = _column_scores(detection_rows, truth, "forward_raw")
    filtered = _column_scores(detection_rows, truth, "forward")
    raw_jitter = _jitter(detection_rows, "forward_raw", jump_threshold)
    filtered_jitter = _jitter(detection_rows, "forward", jump_threshold)

    timings = {}
    for key in ("stabilize_ms", "detect_ms", "measure_ms", "render_ms", "total_ms"):
        values = [value for value in (_float(row.get(key)) for row in first_rows) if value is not None]
        timings[f"{key}_mean"] = _mean(values)
        timings[f"{key}_p95"] = _percentile(values, 0.95)

    stamps = [
        datetime.fromisoformat(row["timestamp"])
        for row in first_rows
        if row.get("timestamp")
    ]
    fps = None
    interval = None
    if len(stamps) >= 2:
        span = (stamps[-1] - stamps[0]).total_seconds()
        fps = (len(stamps) - 1) / span if span > 0 else None
        intervals = [
            (later - earlier).total_seconds() * 1000.0
            for earlier, later in zip(stamps, stamps[1:])
        ]
        interval = _mean(intervals)

    metrics = {
        "frames": frames,
        "detections": detections,
        "frames_with_detection": frames_with_detection,
        "detection_rate": (frames_with_detection / frames * 100.0) if frames else None,
        "valid_detections": valid,
        "valid_rate": (valid / detections * 100.0) if detections else None,
        "truth_frames": len(truth),
        "scored_detections": filtered["n"],
        "raw_mae": raw["mae"],
        "raw_rmse": raw["rmse"],
        "raw_bias": raw["bias"],
        "raw_mape": raw["mape"],
        "filtered_mae": filtered["mae"],
        "filtered_rmse": filtered["rmse"],
        "filtered_bias": filtered["bias"],
        "filtered_mape": filtered["mape"],
        "raw_mean_abs_delta": raw_jitter["mean_abs_delta"],
        "raw_jumps": raw_jitter["jumps"],
        "filtered_mean_abs_delta": filtered_jitter["mean_abs_delta"],
        "filtered_jumps": filtered_jitter["jumps"],
        "fps": fps,
        "frame_interval_ms": interval,
        "response_delay_frames": _response_delay(detection_rows, truth),
        **timings,
    }
    return metrics


def _frames(rows):
    frames = {}
    for row in rows:
        frames.setdefault(int(row["frame"]), []).append(row)
    return [frames[frame] for frame in sorted(frames)]


def _format(value, digits=3):
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def format_summary(metrics, log_path="", truth_path="", jump_threshold=0.3):
    """Render the report as Markdown."""
    lines = [
        "# Error and real-time analysis",
        "",
        f"- Log: `{log_path}`",
        f"- Truth: `{truth_path}`",
        f"- Jump threshold: {jump_threshold:g} m",
        "",
        "## Coverage",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Frames processed | {metrics['frames']} |",
        f"| Detection boxes | {metrics['detections']} |",
        f"| Frames with detections | {_format(metrics['detection_rate'], 1)} % |",
        f"| Valid-distance detections | {_format(metrics['valid_rate'], 1)} % |",
        f"| Truth frames | {metrics['truth_frames']} |",
        f"| Detections scored | {metrics['scored_detections']} |",
        "",
        "## Distance error (against truth)",
        "",
        "| Metric | Raw | Filtered |",
        "| --- | --- | --- |",
        f"| MAE (m) | {_format(metrics['raw_mae'])} | {_format(metrics['filtered_mae'])} |",
        f"| RMSE (m) | {_format(metrics['raw_rmse'])} | {_format(metrics['filtered_rmse'])} |",
        f"| MAPE (%) | {_format(metrics['raw_mape'], 1)} | {_format(metrics['filtered_mape'], 1)} |",
        f"| Mean bias (m) | {_format(metrics['raw_bias'])} | {_format(metrics['filtered_bias'])} |",
        "",
        "## Fluctuation and jumps",
        "",
        "| Metric | Raw | Filtered |",
        "| --- | --- | --- |",
        f"| Mean change between adjacent frames (m) | {_format(metrics['raw_mean_abs_delta'])} | "
        f"{_format(metrics['filtered_mean_abs_delta'])} |",
        f"| Jumps (> threshold) | {metrics['raw_jumps']} | {metrics['filtered_jumps']} |",
        f"| Delay entering final truth ±10% (frames) | reference | {metrics['response_delay_frames']} |",
        "",
        "## Real-time performance",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Frame rate (FPS) | {_format(metrics['fps'], 1)} |",
        f"| Mean frame interval (ms) | {_format(metrics['frame_interval_ms'], 1)} |",
        f"| stabilize mean / p95 (ms) | {_format(metrics['stabilize_ms_mean'], 2)} / "
        f"{_format(metrics['stabilize_ms_p95'], 2)} |",
        f"| detect mean / p95 (ms) | {_format(metrics['detect_ms_mean'], 2)} / "
        f"{_format(metrics['detect_ms_p95'], 2)} |",
        f"| measure mean / p95 (ms) | {_format(metrics['measure_ms_mean'], 2)} / "
        f"{_format(metrics['measure_ms_p95'], 2)} |",
        f"| render mean / p95 (ms) | {_format(metrics['render_ms_mean'], 2)} / "
        f"{_format(metrics['render_ms_p95'], 2)} |",
        f"| total per-frame time mean / p95 (ms) | {_format(metrics['total_ms_mean'], 2)} / "
        f"{_format(metrics['total_ms_p95'], 2)} |",
        "",
        "## Notes",
        "",
        "- End-to-end latency needs a capture-side timestamp (when the frame was grabbed). "
        "The current log only records processing time, so per-frame total time is reported here; "
        "end-to-end latency will be computed once capture timestamps are added.",
        "- Frames without truth only count in coverage, not in error metrics.",
        "- Detections with invalid distance count in detections but not in error metrics.",
    ]
    return "\n".join(lines) + "\n"


def write_report(metrics, directory, log_path="", truth_path="", jump_threshold=0.3):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(REPORT_FIELDS)
        for key, value in metrics.items():
            writer.writerow((key, "" if value is None else value, ""))
    summary = directory / "summary.md"
    summary.write_text(
        format_summary(metrics, log_path, truth_path, jump_threshold), encoding="utf-8"
    )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path, help="pipeline_*.csv from main.py")
    parser.add_argument("--truth", required=True, type=Path, help="frame,true_distance_m table")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--jump-threshold", type=float, default=0.3, help="metres")
    args = parser.parse_args(argv)

    metrics = compute_metrics(
        load_rows(args.log), load_truth(args.truth), args.jump_threshold
    )
    directory = args.output_dir or args.log.parent
    summary = write_report(
        metrics, directory, args.log, args.truth, args.jump_threshold
    )
    print(summary)
    print(summary.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
