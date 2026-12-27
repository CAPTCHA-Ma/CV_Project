"""Stabilization runs before inference; geometry still uses the same frame's original calibration coordinates."""

import unittest
from unittest.mock import patch
from types import SimpleNamespace

import cv2
import numpy as np

from detection.stabilization import FrameMap, RealtimeStabilizer, prepare_frames
from detection.video import stabilized_stream
from main import process_frame
from measurement.homography import pixel_to_ground


def shift(dx, dy):
    return FrameMap(np.full((3, 4, 2), (dx, dy), dtype=np.float32))


def image():
    return np.zeros((1080, 1920, 3), dtype=np.uint8)


class StabilizationTests(unittest.TestCase):
    def test_mesh_mapping_equals_rendered_sample_coordinates(self):
        field = np.random.default_rng(5).uniform(-3, 3, (6, 5, 2)).astype("f")
        mapping = FrameMap(field)
        y, x = np.mgrid[:120, :200]
        pixels = np.stack([x, y], axis=-1).astype("f")
        view = mapping.warp(pixels)
        points = np.array([[15, 16], [76, 73], [105, 80], [189, 99]])
        np.testing.assert_allclose(
            view[points[:, 1], points[:, 0]],
            mapping.calibrated(points, (200, 120)),
            atol=0.02,
        )

    def test_camera_translation_is_reduced_and_scene_cut_resets(self):
        rng = np.random.default_rng(10)
        base = rng.integers(50, 200, (288, 512, 3), dtype=np.uint8)
        base = cv2.GaussianBlur(base, (7, 7), 1.5)
        moved = cv2.warpAffine(base, np.float32([[1, 0, 2], [0, 1, 4]]), (512, 288))
        st = RealtimeStabilizer()
        first, identity = st.apply(base)
        self.assertIs(first, base)
        self.assertIsNone(identity.offsets)
        corrected, field = st.apply(moved)
        self.assertIsNotNone(field.offsets)
        crop = np.s_[30:-30, 30:-30]
        self.assertLess(
            cv2.absdiff(base, corrected)[crop].mean(),
            cv2.absdiff(base, moved)[crop].mean() * 0.65,
        )
        blank = np.zeros_like(moved)
        self.assertIsNone(st.apply(blank)[1].offsets)
        self.assertIsNone(st.apply(blank)[1].offsets)
        self.assertIsNone(st.apply(base[:144])[1].offsets)

    def test_detector_and_geometry_receive_different_coordinates(self):
        rectified = image()
        rectified[790, 960] = 255
        mapping = shift(10, 20)
        st = SimpleNamespace(apply=lambda frame: (mapping.warp(frame), mapping))

        def detect(frame):
            self.assertEqual(frame[770, 950, 0], 255)
            return [{"bbox": (690.0, 700.0, 1210.0, 770.0)}]

        with patch("main.undistort", return_value=rectified):
            view, rows = process_frame(rectified, detect, stabilizer=st)
        self.assertEqual(view[770, 950, 0], 255)
        self.assertEqual(rows[0]["contact"], (950, 770))
        self.assertEqual(rows[0]["calibrated_contact"], (960, 790))
        self.assertAlmostEqual(
            rows[0]["distance"]["forward"], pixel_to_ground(960, 790)[1]
        )

    def test_forward_line_uses_original_canvas(self):
        im = image()
        with patch(
            "detection.stabilization.extract_front_edge_point",
            return_value=(960.0, 790.0),
        ) as refine:
            screen, point = shift(10, 20).contacts(im, (690, 700, 1210, 770), "p1")
        refine.assert_called_once_with(im, (700, 720, 1220, 790))
        self.assertEqual(screen, (950, 770))
        self.assertEqual(point, (960, 790))

    def test_center_point_maps_to_calibrated_canvas(self):
        screen, point = shift(10, 20).contacts(image(), (690, 700, 1210, 770), "center")
        self.assertEqual(screen, (950.0, 735.0))
        self.assertEqual(point, (960.0, 755.0))

    def test_truncated_source_and_display_boxes(self):
        self.assertEqual(
            shift(0, 90).contacts(image(), (400, 910, 1200, 1000)), (None, None)
        )
        self.assertEqual(
            shift(0, -90).contacts(image(), (400, 910, 1200, 1079)), (None, None)
        )
        self.assertEqual(
            shift(0, 0).contacts(image(), (800, 1040, 1100, 1072)), (None, None)
        )

    def test_lookahead_preserves_mapping_order(self):
        class DelayedDetector:
            def stream(self, frames, lookahead):
                pending = []
                for i, frame in enumerate(frames):
                    pending.append((i, frame, [], 1.0))
                    if len(pending) > lookahead:
                        yield pending.pop(0)
                yield from pending

        frames = [np.full((12, 12, 3), i, dtype=np.uint8) for i in range(6)]

        def apply(im):
            n = int(im[0, 0, 0])
            return im + 1, shift(n, 0)

        with patch(
            "detection.stabilization.RealtimeStabilizer.apply", side_effect=apply
        ):
            results = list(stabilized_stream(DelayedDetector(), frames, 2, True))
        self.assertEqual(len(results), 6)
        for n, view, _, _, m, _ in results:
            self.assertEqual(view[0, 0, 0], n + 1)
            self.assertEqual(m.calibrated([0, 0], (12, 12))[0], n)

    def test_bypass_is_identity(self):
        im = image()
        (result,) = prepare_frames([im], False)
        self.assertIs(result.image, im)
        self.assertEqual(result.stabilize_ms, 0)
