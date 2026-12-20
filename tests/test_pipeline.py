"""Pipeline tests for the simulated mode (issue #6).

Detection (③) and rendering (⑧) are not implemented yet, so what #6 can verify
without hardware is the frame loop, the config plumbing and the ②④⑤⑥
hand-off.  Expected distances come from the worked example in
``docs/interface.md`` and use the repository calibration in ``configs/``.
"""

import tempfile
import unittest
from pathlib import Path

import yaml

from camera.capture import FrameSource
from main import (
    load_system_config,
    process_frame,
    run_pipeline,
    simulated_detections,
    synthetic_frame,
)

IMAGE_SIZE_WH = (1920, 1080)
DOCUMENTED_BBOX = (700.0, 720.0, 1220.0, 790.0)
ABOVE_HORIZON_BBOX = (800.0, 400.0, 1100.0, 450.0)


def build_frame():
    return synthetic_frame(IMAGE_SIZE_WH)


class ConfigTests(unittest.TestCase):
    def test_repository_config(self):
        config = load_system_config()
        self.assertEqual(config["mode"], "simulate")
        self.assertEqual(config["image_size_wh"], IMAGE_SIZE_WH)
        self.assertEqual(config["contact_method"], "p0")
        self.assertAlmostEqual(config["max_range_m"], 10.0)
        self.assertGreaterEqual(len(config["detections"]), 1)
        for box in config["detections"]:
            self.assertEqual(len(box), 4)
            self.assertTrue(all(isinstance(value, float) for value in box))

    def test_invalid_mode_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "system.yaml"
            path.write_text(
                yaml.safe_dump(
                    {"camera": {"image_size_wh": list(IMAGE_SIZE_WH)}, "run": {"mode": "replay"}}
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_system_config(path)

    def test_unknown_contact_method_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "system.yaml"
            path.write_text(
                yaml.safe_dump(
                    {
                        "camera": {"image_size_wh": list(IMAGE_SIZE_WH)},
                        "pipeline": {"contact_method": "p2"},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_system_config(path)


class SimulatedDetectionTests(unittest.TestCase):
    def test_structure_matches_the_detect_contract(self):
        detect = simulated_detections([DOCUMENTED_BBOX])
        detections = detect(build_frame())
        self.assertEqual(len(detections), 1)
        detection = detections[0]
        self.assertEqual(set(detection), {"class_id", "class_name", "confidence", "bbox"})
        self.assertEqual(detection["class_id"], 0)
        self.assertEqual(detection["class_name"], "speed_bump")
        self.assertTrue(0.0 <= detection["confidence"] <= 1.0)
        self.assertEqual(detection["bbox"], DOCUMENTED_BBOX)

    def test_results_are_independent_copies(self):
        detect = simulated_detections([DOCUMENTED_BBOX])
        first = detect(build_frame())
        first[0]["confidence"] = 0.0
        self.assertEqual(detect(build_frame())[0]["confidence"], 0.99)


class ProcessFrameTests(unittest.TestCase):
    def test_documented_example(self):
        """docs/interface.md: bbox (700, 720, 1220, 790) -> forward 2.148 m."""
        rectified, results = process_frame(build_frame(), simulated_detections([DOCUMENTED_BBOX]))
        self.assertEqual(rectified.shape, (IMAGE_SIZE_WH[1], IMAGE_SIZE_WH[0], 3))
        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertEqual(result["contact"], (960.0, 790.0))
        self.assertIsNotNone(result["distance"])
        self.assertAlmostEqual(result["distance"]["forward"], 2.148, places=3)
        self.assertAlmostEqual(result["distance"]["ground"], 2.173, places=3)
        self.assertAlmostEqual(result["distance"]["lateral"], 0.327, places=3)

    def test_above_horizon_target_has_no_distance(self):
        """The contact point is below the box centre but still above the horizon."""
        _, results = process_frame(build_frame(), simulated_detections([ABOVE_HORIZON_BBOX]))
        self.assertEqual(results[0]["contact"], (950.0, 450.0))
        self.assertIsNone(results[0]["distance"])

    def test_max_range_override_is_forwarded(self):
        _, far = process_frame(build_frame(), simulated_detections([DOCUMENTED_BBOX]))
        self.assertIsNotNone(far[0]["distance"])
        _, near = process_frame(
            build_frame(), simulated_detections([DOCUMENTED_BBOX]), max_range_m=1.0
        )
        self.assertIsNone(near[0]["distance"])

    def test_one_result_per_detection_in_order(self):
        boxes = (DOCUMENTED_BBOX, ABOVE_HORIZON_BBOX)
        _, results = process_frame(build_frame(), simulated_detections(boxes))
        self.assertEqual([result["bbox"] for result in results], list(boxes))
        self.assertIsNotNone(results[0]["distance"])
        self.assertIsNone(results[1]["distance"])


class LoopTests(unittest.TestCase):
    def test_simulate_loop_stops_at_max_frames(self):
        config = load_system_config()
        config["max_frames"] = 3
        self.assertEqual(run_pipeline(config, display=False), 3)

    def test_simulate_loop_produces_results_every_frame(self):
        config = load_system_config()
        config["max_frames"] = 1
        self.assertEqual(run_pipeline(config, display=False), 1)


class FrameSourceTests(unittest.TestCase):
    def test_read_before_open_returns_none(self):
        self.assertIsNone(FrameSource(0).read_frame())

    def test_release_is_idempotent(self):
        source = FrameSource(0)
        source.release()
        source.release()
        self.assertIsNone(source.read_frame())

    def test_non_positive_size_rejected(self):
        with self.assertRaises(ValueError):
            FrameSource(0, (0, 1080))


if __name__ == "__main__":
    unittest.main()
