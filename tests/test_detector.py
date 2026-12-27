"""Detection interface and adjacent-frame association regression tests; no GPU, weights, or downloads needed."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from detection.detector import Detector, detect
from experiments.detection_evaluation import match, distance_bin


class Boxes:
    def __init__(self, rows):
        self.rows = rows
        self.data = self

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.rows


class Net:
    task = "detect"
    names = {0: "speed_bump"}

    def __init__(self, *outputs):
        self.outputs = iter(outputs)
        self.args = []

    def predict(self, **kwargs):
        self.args.append(kwargs["conf"])
        return [
            SimpleNamespace(
                orig_shape=kwargs["source"].shape[:2], boxes=Boxes(next(self.outputs))
            )
        ]


def frame(value=0):
    return np.full((1080, 1920, 3), value, dtype=np.uint8)


left = [360, 720, 730, 750, 0.8, 0]
right = [800, 717, 1140, 747, 0.7, 0]
wide = [360, 715, 1140, 751, 0.93, 0]
weak = [370, 725, 740, 755, 0.14, 0]


class DetectionTests(unittest.TestCase):
    def test_callable(self):
        model = Net([], [left, right, weak])
        detector = Detector(model=model)
        with patch("detection.detector.default_detector", return_value=detector):
            self.assertEqual(detect(frame()), [])
            found = detect(frame())
        self.assertEqual(model.args, [0.25, 0.25])
        self.assertEqual(len(found), 2)
        self.assertEqual(
            found[1],
            dict(
                class_id=0,
                class_name="speed_bump",
                confidence=0.7,
                bbox=(800.0, 717.0, 1140.0, 747.0),
            ),
        )
        self.assertTrue(all(isinstance(x, float) for x in found[1]["bbox"]))

    def test_bad_input(self):
        model = Net()
        with self.assertRaises(ValueError):
            Detector(model=model, temporal=True, low=0.7)
        with self.assertRaises(ValueError):
            Detector(model=model).detect(None)
        model.names = {0: "person", 1: "speedbump"}
        with self.assertRaises(ValueError):
            Detector(model=model)

    def test_filter(self):
        out = Detector(
            model=Net(
                [
                    [10, 5, 3, 8, 0.9, 0],
                    [1, 1, 2, 2, 0.6, 1],
                    [1, 2, float("nan"), 3, 0.5, 0],
                ]
            )
        ).detect(frame())
        self.assertEqual(out, [])

    def test_history(self):
        model = Net([weak], [left], [], [weak], [weak], [left], [weak])
        detector = Detector(model=model, temporal=True, max_gap=2)
        im = frame()
        self.assertFalse(detector.detect(im))
        self.assertTrue(detector.detect(im))
        self.assertFalse(detector.detect(im))
        self.assertEqual(detector.detect(im)[0]["bbox"], tuple(weak[:4]))
        self.assertFalse(detector.detect(im))
        self.assertTrue(detector.detect(im))
        detector.reset()
        self.assertFalse(detector.detect(im))
        self.assertEqual(model.args, [0.1] * 7)

    def test_split_and_bridge(self):
        detector = Detector(
            model=Net([wide, left, right], [wide], [weak, right]), temporal=True
        )
        im = frame()
        self.assertEqual(len(detector.detect(im)), 2)
        self.assertEqual(detector.detect(im), [])
        self.assertEqual(len(detector.detect(im)), 2)

    def test_strong_priority_and_one_to_one(self):
        detector = Detector(
            model=Net([left], [weak, left], [weak, weak]), temporal=True
        )
        im = frame()
        detector.detect(im)
        self.assertEqual([r["confidence"] for r in detector.detect(im)], [0.8])
        self.assertEqual(len(detector.detect(im)), 1)

    def test_lookahead_keeps_source_frame_and_flushes_tail(self):
        detector = Detector(model=Net([weak], [left], [], [weak]), temporal=True)
        rows = list(detector.stream((frame(i) for i in range(4)), lookahead=2))
        self.assertEqual(
            [(i, int(im[0, 0, 0])) for i, im, _, _ in rows], [(n, n) for n in range(4)]
        )
        self.assertEqual(rows[0][2][0]["bbox"], tuple(weak[:4]))
        self.assertEqual(rows[2][2], [])
        self.assertEqual(len(rows[3][2]), 1)

    def test_cut_and_independent_stream(self):
        detector = Detector(model=Net([weak], [left], [weak], [weak]), temporal=True)
        rows = list(detector.stream([frame(), frame(255), frame()], lookahead=2))
        self.assertEqual([len(row[2]) for row in rows], [0, 1, 0])
        self.assertFalse(next(detector.stream([frame()]))[2])
        with self.assertRaises(ValueError):
            list(detector.stream([], lookahead=4))

    def test_evaluation_one_box_one_match(self):
        d = dict(bbox=tuple(left[:4]), confidence=0.8)
        self.assertEqual(match([left[:4]], [d, d]), {0: 0})
        self.assertEqual(match([left[:4], right[:4]], [d]), {0: 0})
        self.assertEqual(distance_bin(None), "unknown")
        self.assertEqual(distance_bin(3), "3-6m")
