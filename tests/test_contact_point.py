"""Tests for contact point extraction (issue #7).

Covers P0 bottom-centre extraction and boundary cases, and P1 front-edge
refinement on synthetic rectified frames with known ground truth.
"""

import math
import unittest

import cv2
import numpy as np

from calibration.extrinsic_calibration import load_ground
from calibration.undistortion import load_camera
from detection.contact_point import (
    TRUNCATION_MARGIN_PX,
    extract_contact_point,
    extract_front_edge_point,
)
from measurement.homography import pixel_to_ground

WIDTH, HEIGHT = 1920, 1080
CAMERA = load_camera()
GROUND = load_ground()
H = GROUND.ground_to_rectified_homography(CAMERA)


def ground_to_pixel(X, Y):
    homogeneous = H @ np.array([X, Y, 1.0])
    return homogeneous[0] / homogeneous[2], homogeneous[1] / homogeneous[2]


def blank_frame():
    return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)


def synthetic_bump(front_left, front_right, depth=0.35):
    """Draw a bump quad on the ground plane and return (frame, bbox, truth_Y).

    ``front_left`` / ``front_right`` are ground ``(X, Y)`` points of the near
    edge.  The ground truth contact point is the front edge at ``X = 0``.
    """
    points = [
        ground_to_pixel(front_left[0], front_left[1]),
        ground_to_pixel(front_right[0], front_right[1]),
        ground_to_pixel(front_right[0], front_right[1] + depth),
        ground_to_pixel(front_left[0], front_left[1] + depth),
    ]
    frame = np.full((HEIGHT, WIDTH, 3), 110, dtype=np.uint8)
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 8, (HEIGHT, WIDTH, 1)).astype(np.int16)
    frame = (frame.astype(np.int16) + noise).clip(0, 255).astype(np.uint8)
    polygon = np.array(points, dtype=np.int32)
    cv2.fillPoly(frame, [polygon], (0, 210, 255))
    cv2.polylines(frame, [polygon], True, (0, 0, 0), 2)
    array = np.array(points)
    x1, y1 = array.min(axis=0)
    x2, y2 = array.max(axis=0)
    bbox = (float(x1), float(y1), float(x2), float(y2))
    t = (0.0 - front_left[0]) / (front_right[0] - front_left[0])
    truth_y = front_left[1] + t * (front_right[1] - front_left[1])
    return frame, bbox, float(truth_y)


class P0BottomCenterTests(unittest.TestCase):
    def test_normal_box_returns_bottom_center(self):
        frame = blank_frame()
        self.assertEqual(extract_contact_point(frame, (700, 720, 1220, 790)),
                         (960.0, 790.0))

    def test_documented_example(self):
        # docs/interface.md: bbox (700,720,1220,790) -> (960, 790)
        frame = blank_frame()
        point = extract_contact_point(frame, (700.0, 720.0, 1220.0, 790.0))
        self.assertIsNotNone(point)
        self.assertAlmostEqual(point[0], 960.0)
        self.assertAlmostEqual(point[1], 790.0)

    def test_degenerate_box_returns_none(self):
        frame = blank_frame()
        for bbox in ((700, 720, 700, 790), (700, 720, 1220, 720),
                     (900, 800, 800, 700), (100, 100, 100, 100)):
            self.assertIsNone(extract_contact_point(frame, bbox), str(bbox))

    def test_malformed_box_returns_none(self):
        frame = blank_frame()
        for bbox in (None, (1, 2, 3), (1, 2, 3, 4, 5),
                     (float("nan"), 1, 2, 3), (1, 1, float("inf"), 3),
                     ("a", 1, 2, 3)):
            self.assertIsNone(extract_contact_point(frame, bbox), str(bbox))

    def test_box_disjoint_from_image_returns_none(self):
        frame = blank_frame()
        for bbox in ((-100, -100, -10, -10), (2000, 500, 2100, 900),
                     (500, -200, 900, -10), (500, 1200, 900, 1300)):
            self.assertIsNone(extract_contact_point(frame, bbox), str(bbox))

    def test_box_extending_past_border_returns_none(self):
        """Interface example: bbox (1800,900,2000,1000) is clipped -> None."""
        frame = blank_frame()
        self.assertIsNone(extract_contact_point(frame, (1800, 900, 2000, 1000)))
        self.assertIsNone(extract_contact_point(frame, (-10, 500, 200, 600)))
        self.assertIsNone(extract_contact_point(frame, (500, -10, 600, 200)))
        self.assertIsNone(extract_contact_point(frame, (500, 900, 600, 1090)))

    def test_truncated_bottom_box_returns_none(self):
        frame = blank_frame()
        last_row = HEIGHT - 1
        # Within the truncation margin of the last row.
        y2 = last_row - TRUNCATION_MARGIN_PX + 1
        self.assertIsNone(extract_contact_point(frame, (300, 1000, 500, y2)))
        self.assertIsNone(extract_contact_point(frame, (300, 1000, 500, last_row)))
        # Clearly clear of the margin and with image data: accepted.
        valid_box = (300, 1000, 500, 1040)
        self.assertIsNotNone(extract_contact_point(frame, valid_box))

    def test_black_border_contact_returns_none(self):
        """Contact point on the rectified black border is invalid (issue #13)."""
        frame = blank_frame()
        # Bottom black border at center column.
        self.assertIsNone(extract_contact_point(frame, (800, 1055, 1100, 1075)))
        # Top black border at center column.
        self.assertIsNone(extract_contact_point(frame, (900, 30, 1020, 60)))
        # Same columns but valid row: accepted.
        self.assertIsNotNone(extract_contact_point(frame, (900, 200, 1020, 300)))

    def test_invalid_method_raises(self):
        frame = blank_frame()
        with self.assertRaises(ValueError):
            extract_contact_point(frame, (700, 720, 1220, 790), method="p2")

    def test_wrong_frame_size_raises(self):
        with self.assertRaises(ValueError):
            extract_contact_point(blank_frame()[::2, ::2], (700, 720, 1220, 790))
        with self.assertRaises(ValueError):
            extract_contact_point(None, (700, 720, 1220, 790))


class CenterPointTests(unittest.TestCase):
    def test_returns_diagonal_intersection(self):
        frame = blank_frame()
        self.assertEqual(
            extract_contact_point(frame, (700, 720, 1220, 790), method="center"),
            (960.0, 755.0),
        )

    def test_center_rejects_invalid_boxes_and_black_border(self):
        frame = blank_frame()
        self.assertIsNone(extract_contact_point(frame, (700, 720, 700, 790), method="center"))
        self.assertIsNone(extract_contact_point(frame, (1800, 900, 2000, 1000), method="center"))
        self.assertIsNone(extract_contact_point(frame, (900, 30, 1020, 60), method="center"))


class P1FrontEdgeTests(unittest.TestCase):
    def test_angled_bump_improves_over_p0(self):
        frame, bbox, truth_y = synthetic_bump((-0.8, 2.6), (0.8, 2.2))
        p1 = extract_contact_point(frame, bbox, method="p1")
        p0 = extract_contact_point(frame, bbox, method="p0")
        self.assertIsNotNone(p1)
        self.assertIsNotNone(p0)

        ground_p1 = pixel_to_ground(*p1)
        ground_p0 = pixel_to_ground(*p0)
        self.assertIsNotNone(ground_p1)
        self.assertIsNotNone(ground_p0)

        err_p1 = abs(ground_p1[1] - truth_y)
        err_p0 = abs(ground_p0[1] - truth_y)
        self.assertLess(err_p1, 0.05, f"P1 error {err_p1:.3f} m")
        self.assertGreater(err_p0, 0.10, f"P0 unexpectedly accurate: {err_p0:.3f} m")
        # Refined point should sit on the forward centre line (X ~ 0).
        self.assertAlmostEqual(ground_p1[0], 0.0, delta=0.03)

    def test_straight_bump_accuracy(self):
        for y in (2.0, 3.0, 5.0):
            with self.subTest(y=y):
                frame, bbox, truth_y = synthetic_bump((-0.7, y), (0.7, y))
                p1 = extract_contact_point(frame, bbox, method="p1")
                self.assertIsNotNone(p1)
                ground_p1 = pixel_to_ground(*p1)
                self.assertIsNotNone(ground_p1)
                self.assertLess(abs(ground_p1[1] - truth_y), 0.05)

    def test_angled_distances(self):
        cases = [
            ((-0.8, 2.1), (0.8, 1.9)),
            ((-0.8, 3.75), (0.8, 3.25)),
            ((-0.8, 5.25), (0.8, 4.75)),
        ]
        for left, right in cases:
            with self.subTest(left=left, right=right):
                frame, bbox, truth_y = synthetic_bump(left, right)
                p1 = extract_contact_point(frame, bbox, method="p1")
                self.assertIsNotNone(p1)
                ground_p1 = pixel_to_ground(*p1)
                self.assertIsNotNone(ground_p1)
                self.assertLess(abs(ground_p1[1] - truth_y), 0.05)

    def test_refined_point_inside_bbox(self):
        frame, bbox, _ = synthetic_bump((-0.8, 2.6), (0.8, 2.2))
        u, v = extract_contact_point(frame, bbox, method="p1")
        x1, y1, x2, y2 = bbox
        self.assertTrue(x1 <= u <= x2)
        self.assertTrue(y1 <= v <= y2 + 0.5)

    def test_failure_falls_back_to_p0(self):
        frame = blank_frame()  # no edges to find
        bbox = (700, 720, 1220, 790)
        self.assertIsNone(extract_front_edge_point(frame, bbox))
        self.assertEqual(extract_contact_point(frame, bbox, method="p1"),
                         extract_contact_point(frame, bbox, method="p0"))

    def test_invalid_box_returns_none_in_p1(self):
        frame = blank_frame()
        self.assertIsNone(extract_front_edge_point(frame, (1800, 900, 2000, 1000)))
        self.assertIsNone(extract_contact_point(frame, (1800, 900, 2000, 1000), method="p1"))


if __name__ == "__main__":
    unittest.main()
