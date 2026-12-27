"""Pre-label format and output protection tests; no Darknet needed."""

import tempfile
import unittest
from pathlib import Path

from scripts.prelabel import annotation, collect, export


def detection(class_id=1, score=0.8, x=0.5):
    return {"class_id": class_id, "confidence": score,
            "relative_coordinates": {"center_x": x, "center_y": 0.5,
                                     "width": 0.2, "height": 0.1}}


class PrelabelTests(unittest.TestCase):
    def test_clip_and_filter(self):
        self.assertIsNone(annotation(detection(class_id=0), 0.25))
        self.assertIsNone(annotation(detection(score=0.1), 0.25))
        self.assertIsNone(annotation(detection(x=2), 0.25))
        line = annotation(detection(x=0), 0.25)
        self.assertEqual(list(map(float, line.split())), [0, 0.05, 0.5, 0.1, 0.1])

    def test_pairs_and_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            output = Path(tmp) / "review"
            (source / "a.01.jpg").write_bytes(b"a")
            (source / "b.png").write_bytes(b"b")
            items = collect(source, output)
            records = [{"objects": [detection(), detection(x=0.1)]},
                       {"objects": [detection(class_id=0)]}]
            export(items, records, output, 0.25)
            folder = output / "images"
            self.assertEqual((folder / "a_01.jpg").read_bytes(), b"a")
            self.assertEqual(len((folder / "a_01.txt").read_text().splitlines()), 2)
            self.assertEqual((folder / "b.txt").read_bytes(), b"")
            self.assertEqual((output / "classes.txt").read_text().strip(), "speed_bump")
            with self.assertRaises(ValueError):
                collect(source, output)
            (source / "a_01.png").write_bytes(b"c")
            with self.assertRaises(ValueError):
                collect(source, Path(tmp) / "new")


if __name__ == "__main__":
    unittest.main()
