"""Tests for the #10 experiment drivers and the error analysis.

The CSV fixtures here are synthetic on purpose: they check that the arithmetic
and the bookkeeping rules are right, they are **not** experimental results.
"""

import csv
import tempfile
import unittest
from pathlib import Path

from experiments.dynamic_test import load_truth, run_dynamic
from experiments.error_analysis import compute_metrics, load_rows, write_report
from experiments.pipeline_logger import PipelineLogger
from experiments.static_test import run_static, write_truth


def row(frame, forward=None, raw=None, track_id="1", timestamp=None, total_ms=10.0):
    def cell(value):
        return "" if value is None else str(value)

    return {
        "frame": str(frame),
        "track_id": str(track_id),
        "timestamp": timestamp or f"2026-12-20T10:00:{frame:02d}.000",
        "forward": cell(forward),
        "forward_raw": cell(raw),
        "detect_ms": "1.0",
        "measure_ms": "2.0",
        "render_ms": "3.0",
        "total_ms": str(total_ms),
    }


class ScoreTests(unittest.TestCase):
    def test_scores_match_hand_calculation(self):
        rows = [
            row(1, 2.05, 2.1),
            row(2, 2.0, 2.0),
            row(3, 1.95, 1.9),
        ]
        truth = {1: 2.0, 2: 2.0, 3: 2.0}
        metrics = compute_metrics(rows, truth)
        self.assertAlmostEqual(metrics["raw_mae"], 0.0667, places=4)
        self.assertAlmostEqual(metrics["raw_rmse"], 0.0816, places=4)
        self.assertAlmostEqual(metrics["raw_bias"], 0.0, places=6)
        self.assertAlmostEqual(metrics["raw_mape"], 3.3333, places=3)
        self.assertAlmostEqual(metrics["filtered_mae"], 0.0333, places=4)
        self.assertAlmostEqual(metrics["filtered_mape"], 1.6667, places=3)

    def test_invalid_rows_count_in_rates_but_not_in_errors(self):
        rows = [row(1, 2.0, 2.0), row(2, 2.0, 2.0), row(3, None, None)]
        metrics = compute_metrics(rows, {1: 2.0, 2: 2.0, 3: 2.0})
        self.assertEqual(metrics["detections"], 3)
        self.assertEqual(metrics["valid_detections"], 2)
        self.assertAlmostEqual(metrics["valid_rate"], 66.6667, places=3)
        self.assertEqual(metrics["scored_detections"], 2)

    def test_frames_without_truth_are_not_scored(self):
        rows = [row(1, 2.0, 2.0), row(2, 9.9, 9.9)]
        metrics = compute_metrics(rows, {1: 2.0})
        self.assertEqual(metrics["scored_detections"], 1)
        self.assertAlmostEqual(metrics["filtered_mae"], 0.0, places=6)
        self.assertEqual(metrics["truth_frames"], 1)

    def test_jumps_use_adjacent_frames_per_track(self):
        rows = [
            row(1, 5.0, 5.0, track_id="1"),
            row(2, 1.0, 1.0, track_id="1"),
            row(3, 1.0, 1.0, track_id="2"),
        ]
        metrics = compute_metrics(rows, {1: 5.0, 2: 1.0, 3: 1.0}, jump_threshold=0.3)
        self.assertEqual(metrics["raw_jumps"], 1)
        self.assertAlmostEqual(metrics["raw_mean_abs_delta"], 4.0)

    def test_response_delay_compares_raw_and_filtered(self):
        rows = [
            row(1, 5.0, 5.0),
            row(2, 4.0, 3.0),
            row(3, 2.5, 2.0),
            row(4, 1.5, 1.02),
            row(5, 1.05, 1.0),
        ]
        truth = {1: 5.0, 2: 3.0, 3: 2.0, 4: 1.02, 5: 1.0}
        metrics = compute_metrics(rows, truth)
        self.assertEqual(metrics["response_delay_frames"], 1)

    def test_stabilize_timing_is_optional(self):
        rows = [row(1, 2.0, 2.0)]
        self.assertIsNone(compute_metrics(rows, {1: 2.0})["stabilize_ms_mean"])
        rows[0]["stabilize_ms"] = "4.0"
        self.assertAlmostEqual(compute_metrics(rows, {1: 2.0})["stabilize_ms_mean"], 4.0)

    def test_report_files_are_written(self):
        with tempfile.TemporaryDirectory() as directory:
            metrics = compute_metrics([row(1, 2.0, 2.0)], {1: 2.0})
            summary = write_report(metrics, directory, "log.csv", "truth.csv")
            self.assertTrue(summary.exists())
            self.assertIn("MAE", summary.read_text(encoding="utf-8"))
            metrics_csv = (Path(directory) / "metrics.csv").read_text(encoding="utf-8")
            self.assertIn("filtered_mae", metrics_csv)


class StaticRunnerTests(unittest.TestCase):
    def test_truth_matches_processed_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            output, processed = run_static(
                "unused.mp4", 3.0, frames=2, mode="simulate", output_dir=directory
            )
            self.assertEqual(processed, 2)
            truth_rows = list(csv.DictReader((output / "truth.csv").open(encoding="utf-8")))
            self.assertEqual(len(truth_rows), 2)
            self.assertEqual(truth_rows[0]["true_distance_m"], "3.000")
            self.assertTrue(list(output.glob("pipeline_*.csv")))

    def test_write_truth_uses_one_row_per_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "truth.csv"
            write_truth(path, 3, 1.5)
            self.assertEqual(len(path.read_text(encoding="utf-8").strip().splitlines()), 4)


class DynamicRunnerTests(unittest.TestCase):
    def _write_truth(self, directory, rows):
        path = Path(directory) / "truth.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("frame", "true_distance_m"))
            writer.writerows(rows)
        return path

    def test_truth_is_read_and_sorted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_truth(directory, [(1, 5.0), (10, 2.5)])
            self.assertEqual(load_truth(path), [(1, 5.0), (10, 2.5)])

    def test_empty_truth_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_truth(directory, [])
            with self.assertRaises(ValueError):
                load_truth(path)

    def test_unsorted_truth_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_truth(directory, [(10, 5.0), (1, 2.5)])
            with self.assertRaises(ValueError):
                load_truth(path)

    def test_non_positive_distance_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_truth(directory, [(1, 0.0)])
            with self.assertRaises(ValueError):
                load_truth(path)

    def test_duplicate_and_non_finite_truth_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            duplicate = self._write_truth(directory, [(1, 2.0), (1, 2.0)])
            with self.assertRaises(ValueError):
                load_truth(duplicate)
            non_finite = self._write_truth(directory, [(1, float("nan"))])
            with self.assertRaises(ValueError):
                load_truth(non_finite)

    def test_runner_writes_normalised_truth(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_truth(directory, [(1, 4.0), (2, 3.0)])
            output, processed, truth = run_dynamic(
                "unused.mp4", path, frames=2, mode="simulate", output_dir=Path(directory) / "run"
            )
            self.assertEqual(processed, 2)
            self.assertEqual(len(truth), 2)
            self.assertTrue((output / "truth.csv").exists())
            self.assertTrue(list(output.glob("pipeline_*.csv")))


class ReaderTests(unittest.TestCase):
    def test_load_rows_keeps_missing_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "log.csv"
            path.write_text(
                "frame,track_id,timestamp,forward,forward_raw,detect_ms,measure_ms,render_ms,total_ms\n"
                "1,1,2026-12-20T10:00:01.000,,,1,2,3,10\n",
                encoding="utf-8",
            )
            rows = load_rows(path)
            self.assertEqual(rows[0]["forward"], "")
            metrics = compute_metrics(rows, {1: 2.0})
            self.assertEqual(metrics["valid_detections"], 0)
            self.assertIsNone(metrics["filtered_mae"])

    def test_empty_frame_rows_count_towards_detection_rate(self):
        empty = {"frame": "2", "track_id": "", "class_name": "", "x1": "",
                 "forward": "", "forward_raw": "", "timestamp": "2026-12-20T10:00:02.000",
                 "detect_ms": "1", "measure_ms": "1", "render_ms": "1", "total_ms": "3"}
        rows = [row(1, 2.0, 2.0), empty]
        metrics = compute_metrics(rows, {1: 2.0, 2: 2.0})
        self.assertEqual(metrics["frames"], 2)
        self.assertEqual(metrics["detections"], 1)
        self.assertEqual(metrics["frames_with_detection"], 1)
        self.assertAlmostEqual(metrics["detection_rate"], 50.0)
        self.assertEqual(metrics["scored_detections"], 1)

    def test_logger_writes_a_frame_row_when_no_detections(self):
        with tempfile.TemporaryDirectory() as directory:
            with PipelineLogger(directory) as logger:
                logger.log(1, [], {"detect_ms": 1.0, "total_ms": 2.0})
            rows = load_rows(logger.path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["frame"], "1")
            self.assertEqual(rows[0]["track_id"], "")
            self.assertEqual(float(rows[0]["total_ms"]), 2.0)


if __name__ == "__main__":
    unittest.main()
