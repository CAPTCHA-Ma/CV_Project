"""Check the published counts without a GPU, training data or weights."""

import csv
import json
import unittest
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1] / "docs/stage3"


class Stage3ResultsTest(unittest.TestCase):
    def test_independent_results(self):
        report = json.loads((REPORT / "test_summary.json").read_text())
        checkpoint = json.loads((REPORT / "complete.json").read_text())
        with (REPORT / "test_images.csv").open(encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 384)
        self.assertEqual(report["results"][2]["sha256"], checkpoint["sha256"])
        self.assertEqual(report["results"][1]["sha256"], checkpoint["initial_sha256"])
        reference = None
        for i, model in enumerate(report["results"], 1):
            self.assertEqual(model["stage"], f"Stage{i}")
            images = [r for r in rows if r["stage"] == model["stage"]]
            keys = {(r["image"], r["video"], r["boxes"]) for r in images}
            self.assertEqual(len(keys), 128)
            if reference is None:
                reference = keys
            self.assertEqual(keys, reference)
            self.assertEqual(sum(int(r["boxes"]) for r in images), 160)
            for row in images:
                self.assertEqual(int(row["tp"]) + int(row["fn"]), int(row["boxes"]))
                self.assertEqual(
                    sum(int(row[k]) for k in model["all"]["breakdown"]), int(row["fp"])
                )
            self.check_counts(images, model["all"])
            self.assertEqual(set(model["videos"]), {"v007", "v008", "v016"})
            for video, stats in model["videos"].items():
                self.check_counts([r for r in images if r["video"] == video], stats)

    def check_counts(self, rows, stats):
        self.assertEqual(len(rows), stats["images"])
        for key, val in stats["breakdown"].items():
            self.assertEqual(sum(int(r[key]) for r in rows), val)
        for key in ("tp", "fp", "fn"):
            self.assertEqual(sum(int(r[key]) for r in rows), stats[key])
        empty = [r for r in rows if int(r["boxes"]) == 0]
        self.assertEqual(len(empty), stats["empty"])
        self.assertEqual(sum(int(r["fp"]) > 0 for r in empty), stats["alarms"])
        tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
        self.assertAlmostEqual(tp / max(1, tp + fp), stats["precision"])
        self.assertAlmostEqual(tp / max(1, tp + fn), stats["recall"])
        self.assertAlmostEqual(2 * tp / max(1, 2 * tp + fp + fn), stats["f1"])
