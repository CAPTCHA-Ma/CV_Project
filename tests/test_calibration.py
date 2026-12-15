"""Regression checks against the checked-in calibration data."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

from calibration import extrinsic_calibration as ground
from calibration import intrinsic_calibration as intrinsic
from calibration.undistortion import DEFAULT_CAMERA, load_camera, read_image, undistort

FIXTURES = DEFAULT_CAMERA.parents[1] / "calibration" / "fixtures" / "ground"
POSITIONS = FIXTURES / "camera_positions_cm.txt"


class CalibrationTests(unittest.TestCase):
    def test_positions_require_exactly_one_record_per_group(self):
        lines = POSITIONS.read_text(encoding="utf-8-sig").strip().splitlines()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "positions.txt"
            for rows in (lines[:-1], lines + ["6 0 0"], lines[:-1] + [lines[0]]):
                path.write_text("\n".join(rows), encoding="utf-8")
                with self.subTest(rows=rows), self.assertRaises(ValueError):
                    ground.read_positions(path)

    def test_alpha_bounds(self):
        for alpha in (-0.1, 1.1, float("nan")):
            with self.subTest(alpha=alpha), self.assertRaisesRegex(ValueError, "alpha"):
                intrinsic.calibrate(FIXTURES, alpha=alpha)

    def test_rectification_keeps_bottom_center(self):
        camera = load_camera()
        rect = yaml.safe_load(DEFAULT_CAMERA.read_text(encoding="utf-8"))["rectification"]
        self.assertEqual(rect["alpha"], intrinsic.DEFAULT_ALPHA)
        size = camera.image_size_wh
        expected, _ = cv2.getOptimalNewCameraMatrix(camera.K, camera.D, size, rect["alpha"], size)
        np.testing.assert_allclose(camera.P, expected, atol=1e-5)
        bottom = np.array([[[960., 1079.]]])
        point = cv2.undistortPointsIter(bottom, camera.K, camera.D, None, camera.P,
                                        (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 120, 1e-12))
        self.assertTrue(((point >= 0) & (point < size)).all())
        frame = read_image(FIXTURES / "images" / "1.jpg")
        self.assertEqual(undistort(frame).shape, frame.shape)
        with self.assertRaises(ValueError):
            undistort(frame[::2, ::2])

    def test_pose_and_held_out_metrics(self):
        camera = load_camera()
        fit = ground.calibrate(FIXTURES / "corners.csv", POSITIONS, camera)
        pose = ground.load_ground()
        np.testing.assert_allclose(fit["R"], pose.R, atol=1e-6)
        np.testing.assert_allclose(fit["t"], pose.t, atol=1e-6)
        H = pose.ground_to_rectified_homography(camera)
        ray = np.linalg.solve(H, [960, 900, 1])
        np.testing.assert_allclose(ray[:2] / ray[2], [0.2342, 1.5231], atol=0.0001)
        stats = fit["validation"]
        self.assertEqual(stats["measured_observations"], 570)
        self.assertEqual(stats["observations"], 531)
        self.assertEqual(stats["unique_group_grid_points"], 178)
        self.assertEqual(stats["observations"] + stats["outside_canvas"]
                         + stats["failed_reprojection"], stats["measured_observations"])
        bands = stats["held_out_group_by_reference_distance"]
        self.assertEqual(sum(b["observations"] for b in bands), stats["observations"])
        saved = yaml.safe_load(ground.DEFAULT_GROUND.read_text(encoding="utf-8"))
        for name in ("lateral", "forward", "distance"):
            prefix = f"held_out_group_{name}"
            for metric in ("bias", "mae", "rmse"):
                key = f"{prefix}_{metric}_m"
                self.assertAlmostEqual(stats[key], saved["validation"][key], places=6)
            weighted = sum(b["observations"] * b[f"{name}_mae_m"] for b in bands)
            self.assertAlmostEqual(weighted / stats["observations"], stats[f"{prefix}_mae_m"])


if __name__ == "__main__":
    unittest.main()
