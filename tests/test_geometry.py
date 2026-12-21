"""Geometry tests for the measurement modules (issue #4).

Covers:
- known ground points round-trip through the forward homography
- homography and ray-plane agree on valid pixels
- invalid inputs return None (canvas bounds, black border, horizon, range)

Expected values use the repository calibration in ``configs/``.
"""

import math
import unittest

import numpy as np

from calibration.extrinsic_calibration import load_ground
from calibration.undistortion import load_camera
from measurement import distance, homography, ray_plane
from measurement.homography import GroundProjector
from measurement.ray_plane import GroundRayProjector

CAMERA = load_camera()
GROUND = load_ground()


class KnownGroundPointTests(unittest.TestCase):
    def test_forward_projection_then_inverse_recovers_ground_point(self):
        """A ground point projected to a pixel maps back to itself."""
        H = GROUND.ground_to_rectified_homography(CAMERA)
        projector = GroundProjector(CAMERA, GROUND)
        for X, Y in ((0.0, 2.0), (0.5, 3.0), (-0.7, 2.5), (0.0, 1.5), (1.0, 4.0)):
            u_h = H @ np.array([X, Y, 1.0])
            u, v = u_h[0] / u_h[2], u_h[1] / u_h[2]
            result = projector.pixel_to_ground(u, v)
            self.assertIsNotNone(result, f"({X}, {Y}) -> ({u:.1f}, {v:.1f}) rejected")
            got_X, got_Y = result
            self.assertAlmostEqual(got_X, X, places=9)
            self.assertAlmostEqual(got_Y, Y, places=9)

    def test_documented_example(self):
        """docs/interface.md example: pixel (960, 790) -> (0.327, 2.148)."""
        result = homography.pixel_to_ground(960.0, 790.0)
        self.assertIsNotNone(result)
        X, Y = result
        self.assertAlmostEqual(X, 0.327, places=3)
        self.assertAlmostEqual(Y, 2.148, places=3)

    def test_distance_dictionary_matches_documented_example(self):
        ground = homography.pixel_to_ground(960.0, 790.0)
        result = distance.calculate_distance(ground)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["forward"], 2.148, places=3)
        self.assertAlmostEqual(result["ground"], 2.173, places=3)
        self.assertAlmostEqual(result["lateral"], 0.327, places=3)

    def test_distance_identity(self):
        """ground^2 == forward^2 + lateral^2 for valid outputs."""
        for u, v in ((960.0, 790.0), (700.0, 800.0), (1200.0, 1000.0), (960.0, 900.0)):
            ground = homography.pixel_to_ground(u, v)
            self.assertIsNotNone(ground)
            result = distance.calculate_distance(ground)
            self.assertAlmostEqual(
                result["ground"] ** 2,
                result["forward"] ** 2 + result["lateral"] ** 2,
                places=9,
            )


class CrossMethodTests(unittest.TestCase):
    def test_homography_and_ray_plane_agree(self):
        """The two independent methods agree on valid pixels."""
        h_proj = GroundProjector(CAMERA, GROUND)
        r_proj = GroundRayProjector(CAMERA, GROUND)
        pixels = [
            (960.0, 790.0), (960.0, 1000.0), (700.0, 800.0),
            (1200.0, 1000.0), (960.0, 900.0), (960.0, 640.0),
            (300.0, 950.0), (1600.0, 950.0),
        ]
        for u, v in pixels:
            h = h_proj.pixel_to_ground(u, v)
            r = r_proj.pixel_to_ground(u, v)
            self.assertEqual(h is None, r is None, f"validity differs at ({u}, {v})")
            if h is not None:
                self.assertAlmostEqual(h[0], r[0], places=9)
                self.assertAlmostEqual(h[1], r[1], places=9)

    def test_both_methods_reject_the_same_invalid_pixels(self):
        h_proj = GroundProjector(CAMERA, GROUND)
        r_proj = GroundRayProjector(CAMERA, GROUND)
        for u, v in ((-10, 900), (960, 450), (960, 1075), (960, 528), (960, 530)):
            self.assertIsNone(h_proj.pixel_to_ground(u, v), f"homography accepted ({u}, {v})")
            self.assertIsNone(r_proj.pixel_to_ground(u, v), f"ray-plane accepted ({u}, {v})")


class InvalidInputTests(unittest.TestCase):
    def setUp(self):
        self.h = GroundProjector(CAMERA, GROUND)
        self.r = GroundRayProjector(CAMERA, GROUND)

    def test_outside_canvas(self):
        for u, v in ((-1, 900), (1920, 900), (960, -1), (960, 1080), (-100, -100)):
            self.assertIsNone(self.h.pixel_to_ground(u, v))
            self.assertIsNone(self.r.pixel_to_ground(u, v))

    def test_black_border_rejected(self):
        """Pixels without image data must return None (issue #13)."""
        # Center-column black border measured on the current alpha=0.5 canvas.
        for u, v in ((960, 50), (960, 1075), (700, 1070)):
            self.assertIsNone(self.h.pixel_to_ground(u, v),
                              f"({u}, {v}) is black border but was accepted")
            self.assertIsNone(self.r.pixel_to_ground(u, v))

    def test_above_horizon_rejected(self):
        for u, v in ((960, 450), (960, 500), (960, 520)):
            self.assertIsNone(self.h.pixel_to_ground(u, v))
            self.assertIsNone(self.r.pixel_to_ground(u, v))

    def test_beyond_max_range_rejected(self):
        # v=530 gives Y ~ 259 m, well beyond the 10 m limit.
        self.assertIsNone(self.h.pixel_to_ground(960, 530))
        self.assertIsNone(self.r.pixel_to_ground(960, 530))

    def test_non_finite_input_rejected(self):
        for u, v in ((float("nan"), 900), (960, float("inf")), (None, 900), ("abc", 900)):
            self.assertIsNone(self.h.pixel_to_ground(u, v))
            self.assertIsNone(self.r.pixel_to_ground(u, v))

    def test_distance_rejects_invalid(self):
        self.assertIsNone(distance.calculate_distance(None))
        self.assertIsNone(distance.calculate_distance((0.0, 0.0)))       # Y == 0
        self.assertIsNone(distance.calculate_distance((0.5, -1.0)))      # behind camera
        self.assertIsNone(distance.calculate_distance((0.5, 11.0)))      # beyond range
        self.assertIsNone(distance.calculate_distance((float("nan"), 2.0)))


class ConfigurableRangeTests(unittest.TestCase):
    def test_custom_max_range(self):
        # v=640 -> Y ~ 4.98 m, inside default range but outside a 3 m limit.
        self.assertIsNone(GroundProjector(CAMERA, GROUND, max_range_m=3.0)
                          .pixel_to_ground(960, 640))
        self.assertIsNotNone(GroundProjector(CAMERA, GROUND)
                             .pixel_to_ground(960, 640))

    def test_non_positive_range_rejected(self):
        for value in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                GroundProjector(CAMERA, GROUND, max_range_m=value)


class GroundCoordinateConventionTests(unittest.TestCase):
    def test_forward_distance_is_y(self):
        ground = homography.pixel_to_ground(960.0, 790.0)
        result = distance.calculate_distance(ground)
        self.assertEqual(result["forward"], ground[1])
        self.assertEqual(result["lateral"], ground[0])

    def test_ground_distance_is_hypot(self):
        ground = homography.pixel_to_ground(960.0, 790.0)
        result = distance.calculate_distance(ground)
        self.assertAlmostEqual(result["ground"], math.hypot(*ground), places=12)


if __name__ == "__main__":
    unittest.main()
