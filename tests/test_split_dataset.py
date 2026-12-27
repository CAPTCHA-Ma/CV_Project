import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from scripts.split_dataset import build, collect


class SplitTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "input"
        self.dest = Path(tmp.name) / "output"
        self.source.mkdir()
        for i, name in enumerate(("v001_a", "v001_b", "v002_a", "v003_a")):
            Image.new("RGB", (32, 32), (60*i, 0, 0)).save(self.source / f"{name}.png")
            (self.source / f"{name}.txt").write_text("" if i == 1 else "0 0.5 0.5 0.8 0.1\n")

    def test_split(self):
        build(self.source, self.dest, {"v002"}, {"v003"})
        with (self.dest / "manifest.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([row["split"] for row in rows], ["train", "train", "val", "test"])
        self.assertEqual((self.dest / "labels/train/v001_b.txt").read_bytes(), b"")
        for row in rows:
            image = row["image"]
            copy = self.dest / "images" / row["split"] / image
            self.assertEqual(copy.read_bytes(), (self.source / image).read_bytes())
        with self.assertRaises(FileExistsError):
            build(self.source, self.dest, {"v002"}, {"v003"})

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            collect(self.source, {"v002"}, {"v002"})
        label = self.source / "v001_a.txt"
        for invalid in ("1 0.1 0.1 0.1 0.1", "0 0.9 0.5 0.9 0.1", "0 nan 0.5 0.5 0.1"):
            label.write_text(invalid)
            with self.assertRaises(ValueError):
                collect(self.source, {"v002"}, {"v003"})
        label.unlink()
        with self.assertRaises(ValueError):
            collect(self.source, {"v002"}, {"v003"})

    def test_cross_split_duplicate(self):
        (self.source / "v003_a.png").write_bytes((self.source / "v001_a.png").read_bytes())
        with self.assertRaisesRegex(ValueError, "Identical image"):
            collect(self.source, {"v002"}, {"v003"})
