"""使用合成图像验证标注校验、按来源划分和坐标迁移。"""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
import numpy as np

from calibration.undistortion import load_camera
from scripts.build_external_dataset import build
from scripts.check_labels import audit
from scripts.clean_external import clean
from scripts.generate_crops import project_boxes
from scripts.preprocess_images import grid, jobs_for, migrate
from scripts.sensor_mesh import SensorMeshWarp


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.raw = self.root / "input"
        self.raw.mkdir()

    def sample(self, folder, name, color, label):
        Image.new("RGB", (80, 64), (color, 20, 30)).save(folder / (name + ".jpg"))
        (folder / (name + ".txt")).write_text(label)

    def test_check(self):
        self.sample(self.raw, "a", 20, "")
        self.assertEqual(audit(self.raw), (1, 1, 0))
        (self.raw / "a.txt").write_text("0 .5 .5 .4 .1\n" * 2)
        with self.assertRaisesRegex(ValueError, "重复"):
            audit(self.raw)

    def test_external(self):
        pair = "1 .3 .5 .2 .05\n1 .7 .5 .2 .05\n"
        person = "0 .3 .3 .2 .2\n"
        for i, name in enumerate(["road_1", "a_2", "a_3"]):
            self.sample(self.raw, name, 50 + i * 20, pair + person)
        self.sample(self.raw, "a_2_flip", 70, pair)
        self.sample(self.raw, "a_4", 120, person)
        self.sample(self.raw, "123", 140, person)
        clean(self.raw, self.root / "clean")
        source = self.root / "clean/external"
        self.assertEqual(audit(source), (4, 1, 6))
        crops = self.root / "crops"
        crops.mkdir()
        for i, name in enumerate(
            ["road_1_pair0", "a_2_pair0", "a_2_fov169", "a_3_fov169"]
        ):
            self.sample(crops, name, 150 + 20 * i, pair)
        dest = self.root / "result"
        build(source, crops, dest, holdout="road")
        with (dest / "manifest.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(
            [r["image"] for r in rows if r["split"] == "val"], ["road_1.jpg"]
        )
        self.assertEqual(
            [r["image"] for r in rows if r["kind"] != "original"],
            ["a_2_pair0.jpg", "a_3_fov169.jpg"],
        )
        with self.assertRaises(FileExistsError):
            build(source, crops, dest, holdout="road")

    def test_partial_crop_rejected(self):
        self.assertIsNone(project_boxes([(1, 0.5, 0.5, 0.4, 0.2)], 0.5, 0, 0.5, 1))

    def test_mapping_and_frame_lookup(self):
        self.sample(self.raw, "v001_a_b", 10, "0 .5 .5 .25 .1\n")
        table = self.root / "frames.csv"
        table.write_text(
            "image,video,frame\nv001_a.b.jpg,videos/test.sensor-mesh-offline.mp4,7\n"
        )
        self.assertEqual(
            jobs_for([Path("test.mp4")], self.raw, table), {"test": {7: "v001_a_b.jpg"}}
        )
        cam = load_camera()
        g = grid(cam)
        text, error = migrate(
            self.raw / "v001_a_b.txt", g, g, np.eye(3)[:2], np.array(cam.image_size_wh)
        )
        np.testing.assert_allclose(
            list(map(float, text.split())), [0, 0.5, 0.5, 0.25, 0.1]
        )
        self.assertLess(error, 1e-5)

    def test_short_video_flush(self):
        mesh = SensorMeshWarp((96, 64), 30, lambda im, field: int(im[0, 0, 0]))
        for i in range(3):
            self.assertIsNone(mesh.apply(np.full((64, 96, 3), i, dtype=np.uint8)))
        self.assertEqual(list(mesh.flush()), [0, 1, 2])
