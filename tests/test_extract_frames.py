"""Frame extraction regression tests; no model weights or real footage needed."""

import csv
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np

from scripts.extract_frames import extract, ssim


class FrameTests(unittest.TestCase):
    def test_similarity(self):
        patch = np.arange(256, dtype=np.uint8).reshape(16, 16)
        self.assertAlmostEqual(ssim(patch, patch), 1, places=4)
        self.assertLess(ssim(patch, 255 - patch), 0.96)

    def test_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "test.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"),
                                     10, (320, 180))
            self.assertTrue(writer.isOpened())
            sharp = np.random.default_rng(3).integers(0, 256, (180, 320, 3), dtype=np.uint8)
            try:
                for i in range(20):
                    # The best frames of the first two windows repeat; the third window has new content.
                    frame = sharp if i in (3, 7) else 255 - sharp if i == 12 else np.zeros_like(sharp)
                    writer.write(frame)
            finally:
                writer.release()
            args = Namespace(scan=root / "scan.csv", output=root / "out",
                             conf=0.5, fps=2, before=0.4, after=0.4, ssim=0.96)
            with args.scan.open("w", newline="", encoding="utf-8") as file:
                rows = csv.writer(file)
                rows.writerow(["video", "frame", "fps", "score"])
                for idx, score in [(4, 0.9), (9, 0.7), (18, 0.1)]:
                    rows.writerow([video, idx, 10, score])
            extract(args)
            with (args.output / "frames.csv").open(encoding="utf-8-sig") as file:
                records = list(csv.DictReader(file))
            self.assertEqual([int(r["frame"]) for r in records], [3, 12])
            for row in records:
                path = args.output / "images" / row["image"]
                self.assertEqual(cv2.imdecode(np.fromfile(path, np.uint8), 1).shape, sharp.shape)
            with self.assertRaises(ValueError):
                extract(args)
            args.conf = 1
            args.output = root / "empty"
            extract(args)
            self.assertEqual(list((args.output / "images").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
