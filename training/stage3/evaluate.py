"""Run the locked three-checkpoint comparison on the relabeled test split."""

import json
import shutil
import tempfile
from pathlib import Path
from mine import one, two, root, weights, digest, read, write, inventory, truth
from compare import evaluate
import torch
import ultralytics


def prepare(tmp):
    inventory()
    rows = read(two / "runs/independent_relabel/test_manifest.csv")
    assert rows == read(one / "runs/independent_relabel/test_manifest.csv")
    held = {"v007", "v008", "v016"}
    assert len(rows) == len({r["sha256"] for r in rows}) == 128
    assert {r["video"] for r in rows} == held
    assert sum(int(r["boxes"]) for r in rows) == 160
    assert sum(r["boxes"] == "0" for r in rows) == 32
    prior = read(root / "manifest.csv")
    assert len(prior) == 1394 and not held.intersection(r["group"] for r in prior)
    used = {r["sha256"] for r in prior}
    for base in (one, two):
        used.update(
            r["sha256"] for r in read(base / "manifest.csv") if r["split"] != "test"
        )
    items = []
    for folder in ["images", "labels"]:
        (tmp / folder / "test").mkdir(parents=True)
    for r in rows:
        assert r["sha256"] not in used and r["image"].split("_")[0] == r["video"]
        src = root.parent / "rebuild/relabel" / r["image"]
        dst = tmp / "images/test" / src.name
        shutil.copyfile(src, dst)
        shutil.copyfile(
            src.with_suffix(".txt"), tmp / "labels/test" / src.with_suffix(".txt").name
        )
        item = dict(
            path=dst,
            group=r["video"],
            n=int(r["boxes"]),
            sha=r["sha256"],
            lh=r["label_sha256"],
        )
        truth(item)
        items.append(item)
    yaml = tmp / "test.yaml"
    yaml.write_text(
        f"path: {tmp.as_posix()}\ntrain: {(two / 'images/train').as_posix()}\nval: {(two / 'images/val').as_posix()}\ntest: images/test\nnames: [speed_bump]\n",
        encoding="utf8",
    )
    return items, yaml


if __name__ == "__main__":
    pts = [
        one / "runs/external/weights/best.pt",
        weights,
        root / "runs/finetune/weights/best.pt",
    ]
    expected = [
        json.loads((base / "runs/independent_relabel/summary.json").read_text())[
            "weights_sha256"
        ]
        for base in (one, two)
    ]
    expected.append(json.loads((root / "complete.json").read_text())["sha256"])
    assert [digest(p) for p in pts] == expected
    report = dict(
        ultralytics=ultralytics.__version__,
        torch=torch.__version__,
        imgsz=960,
        batch=8,
        conf=0.25,
        iou=0.5,
        results=[],
    )
    detail = []
    with tempfile.TemporaryDirectory(dir=root) as work:
        items, yaml = prepare(Path(work))
        for i, pt in enumerate(pts, 1):
            stage = f"Stage{i}"
            result, rows = evaluate(stage, pt, items, yaml, "test")
            print(stage, result["all"])
            report["results"].append(result)
            detail.extend(dict(stage=stage, **r) for r in rows)
    write(root / "test_images.csv", detail)
    (root / "test_summary.json").write_text(json.dumps(report, indent=2) + "\n")
