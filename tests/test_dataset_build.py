"""Validate label checking, source-based splitting, and coordinate migration with synthetic images."""

import csv
import json
import subprocess
import sys

import cv2
import yaml
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
import numpy as np

from calibration.undistortion import load_camera, read_image
from scripts.build_external_dataset import build
from scripts.check_labels import audit, audit_dataset
from scripts.clean_external import clean
from scripts.generate_crops import project_boxes, generate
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

    def test_generate_and_clean_unicode(self):
        source = self.root / "raw images"
        source.mkdir()
        labels = "1 .35 .5 .18 .07\n1 .65 .5 .18 .07\n"
        for n in (1, 2):
            self.sample(source, f"road_{n}", 60 * n, labels)
        output = self.root / "crops"
        generate(source, output)
        clean(source, self.root / "clean")
        self.assertEqual(audit(self.root / "clean/external"), (2, 0, 4))
        self.assertEqual(
            {p.stem for p in output.glob("*.jpg")},
            {"road_1_fov169", "road_1_pair0", "road_1_pair1"},
        )
        for p in output.glob("*.jpg"):
            h, w = read_image(p).shape[:2]
            self.assertAlmostEqual(h, w * 9 / 16, delta=1)
            rows = p.with_suffix(".txt").read_text().splitlines()
            self.assertEqual(len(rows), 2)
            for row in rows:
                c, x, y, bw, bh = map(float, row.split())
                self.assertEqual(c, 1)
                self.assertTrue(bw > 0 and bh > 0 and 0 < x < 1 and 0 < y < 1)

    def test_mesh_fits_camera_translation(self):
        mesh = SensorMeshWarp((320, 180), 30, None)
        points = np.mgrid[10:310:30, 10:170:15].reshape(2, -1).T.astype(float)
        motion = mesh.fit((points, points + [3, -2]))
        self.assertIsNotNone(motion)
        np.testing.assert_allclose(motion[..., 0], 3, atol=1e-5)
        np.testing.assert_allclose(motion[..., 1], -2, atol=1e-5)

    def test_preprocess_mp4_with_migration(self):
        size = (320, 180)
        k = np.array([[240.0, 0.0, 160.0], [0.0, 240.0, 90.0], [0.0, 0.0, 1.0]])
        camera = self.root / "camera.yaml"
        camera.write_text(
            yaml.safe_dump(
                dict(
                    model="opencv_pinhole",
                    image_size_wh=list(size),
                    distortion_order=["k1", "k2", "p1", "p2", "k3"],
                    K=k.tolist(),
                    D=[0.0] * 5,
                    rectification=dict(P=k.tolist(), alpha=0.5, crop=False),
                )
            )
        )
        path = self.raw / "road.mp4"
        video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
        if not video.isOpened():
            self.skipTest("OpenCV lacks the mp4v encoder")
        texture = np.random.default_rng(42).integers(
            0, 256, (180, 320, 3), dtype=np.uint8
        )
        try:
            for i in range(8):
                video.write(np.roll(texture, i, axis=1))
        finally:
            video.release()
        labels = self.root / "labels"
        labels.mkdir()
        first = "v001_road_f0000000"
        last = "v001_road_f0000007"
        self.sample(labels, first, 50, "0 .5 .5 .25 .1\n")
        self.sample(labels, last, 50, "")
        table = self.root / "frames.csv"
        table.write_text(
            f"image,video,frame\n{first}.jpg,road.mp4,0\n{last}.jpg,road.mp4,7\n"
        )
        out = self.root / "prepared"
        script = Path(__file__).resolve().parents[1] / "scripts/preprocess_images.py"
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(script),
                str(self.raw),
                str(out),
                "--camera",
                str(camera),
                "--labels",
                str(labels),
                "--csv",
                str(table),
            ],
            check=True,
            timeout=60,
        )
        report = json.loads((out / "logs/road.json").read_text())
        self.assertEqual(
            (report["frames"], report["fps"], report["size"]), (8, 10, list(size))
        )
        self.assertEqual(report["untracked"], 0)
        self.assertEqual(set(report["selected"]), {"0", "7"})
        self.assertEqual(audit(out / "local"), (2, 1, 1))
        box = (out / "local" / (first + ".txt")).read_text().split()
        np.testing.assert_allclose(
            list(map(float, box)), [0, 0.5, 0.5, 0.2, 0.08], atol=0.01
        )
        self.assertEqual((out / "local" / (last + ".txt")).read_text(), "")
        self.assertEqual(
            read_image(out / "local" / (last + ".jpg")).shape[:2], size[::-1]
        )

    def test_check(self):
        self.sample(self.raw, "a", 20, "")
        self.assertEqual(audit(self.raw), (1, 1, 0))
        (self.raw / "a.txt").write_text("0 .5 .5 .4 .1\n" * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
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
        stats, digest = audit_dataset(dest)
        self.assertEqual(stats, {"train": (5, 1, 8), "val": (1, 0, 2)})
        (dest / "labels/train/a_4.txt").write_text("0 .5 .5 .4 .1")
        self.assertNotEqual(digest, audit_dataset(dest)[1])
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
