"""Per-frame experiment log written to ``outputs/`` (issue #9).

One CSV row per detection keeps the raw and filtered distance next to the
module timings, which is what the later experiments need to show that filtering
actually helps and where the frame budget goes.
"""

import csv
from datetime import datetime
from pathlib import Path

FIELDS = (
    "timestamp",
    "frame",
    "track_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "contact_u",
    "contact_v",
    "forward_raw",
    "ground_raw",
    "lateral_raw",
    "forward",
    "ground",
    "lateral",
    "valid",
    "detect_ms",
    "measure_ms",
    "render_ms",
    "total_ms",
    "stabilize_ms",
    "calibrated_u",
    "calibrated_v",
)


class PipelineLogger:
    """Append detection rows to a timestamped CSV until :meth:`close`."""

    def __init__(self, log_dir="outputs", prefix="pipeline"):
        directory = Path(log_dir)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}.csv"
        self._stream = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._stream, fieldnames=FIELDS)
        self._writer.writeheader()

    def log(self, frame_index, results, timings=None):
        """Write one row per result; frames with no detections get one empty row.

        The empty row keeps the frame count and timings so error_analysis can
        compute detection_rate and FPS over all processed frames.  Detection
        rows are identified by their track_id/class_name/x1 fields.
        """
        timings = timings or {}
        timestamp = datetime.now().isoformat(timespec="milliseconds")
        base = {
            "timestamp": timestamp,
            "frame": frame_index,
            "stabilize_ms": _number(timings.get("stabilize_ms")),
            "detect_ms": _number(timings.get("detect_ms")),
            "measure_ms": _number(timings.get("measure_ms")),
            "render_ms": _number(timings.get("render_ms")),
            "total_ms": _number(timings.get("total_ms")),
        }
        if not results:
            self._writer.writerow(base)
            return
        for result in results:
            contact = result.get("contact") or (None, None)
            calibrated = result.get("calibrated_contact", contact) or (None, None)
            raw = result.get("raw_distance") or {}
            filtered = result.get("distance") or {}
            x1, y1, x2, y2 = result["bbox"]
            self._writer.writerow(
                {
                    **base,
                    "track_id": result.get("track_id"),
                    "class_name": result.get("class_name"),
                    "confidence": _number(result.get("confidence")),
                    "x1": _number(x1),
                    "y1": _number(y1),
                    "x2": _number(x2),
                    "y2": _number(y2),
                    "contact_u": _number(contact[0]),
                    "contact_v": _number(contact[1]),
                    "forward_raw": _number(raw.get("forward")),
                    "ground_raw": _number(raw.get("ground")),
                    "lateral_raw": _number(raw.get("lateral")),
                    "forward": _number(filtered.get("forward")),
                    "ground": _number(filtered.get("ground")),
                    "lateral": _number(filtered.get("lateral")),
                    "valid": int(result.get("distance") is not None),
                    "calibrated_u": _number(calibrated[0]),
                    "calibrated_v": _number(calibrated[1]),
                }
            )

    def close(self):
        self._stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()
        return False


def _number(value):
    return "" if value is None else round(float(value), 3)
