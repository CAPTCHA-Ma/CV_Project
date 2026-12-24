from pathlib import Path
import csv
import hashlib
import json
import os
import cv2

workspace = Path(
    os.environ.get("CV_STAGE_ROOT", Path(__file__).resolve().parents[3])
).resolve()
root = workspace / "v2d_stage3"
root.mkdir(exist_ok=True)
os.chdir(root)
one, two = [root.parent / f"v2d_stage{i}" for i in (1, 2)]
weights = two / "runs/finetune/weights/best.pt"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(p, rows):
    with Path(p).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def inventory():
    if not __debug__:
        raise RuntimeError("Run without -O")
    assert (
        digest(weights)
        == "cd054f8d6e86d50e91efe2c002bea8c26a81a548cd3d0aa105cfb283a61accbd"
    )
    groups = {}
    seen = set()
    data = {}
    for base in (two, one):
        for r in read(base / "manifest.csv"):
            split = r["split"]
            local = base == two
            name = (
                r["image"]
                if local
                else Path(r["source_path"].replace(chr(92), "/")).name
            )
            group = r["video"] if local else r["source_frame"]
            assert groups.setdefault(group, split) == split
            if local:
                assert group == name.split("_")[0]
            else:
                assert (split == "val") == group.startswith("180416_")
            assert r["sha256"] not in seen
            seen.add(r["sha256"])
            if split == "test":
                continue
            p = base / "images" / split / name
            key = base.name + "/" + name
            assert key not in data
            data[key] = dict(
                path=p,
                group=group,
                split=split,
                kind=r.get("kind", "local"),
                sha=r["sha256"],
                n=int(r["boxes"]),
                lh=r.get("label_sha256"),
            )
    assert {k for k, v in groups.items() if v == "test"} == {"v007", "v008", "v016"}
    assert (
        len(seen) == 6794 and sum(r["split"] == "train" for r in data.values()) == 6193
    )
    return data


def label(p):
    return p.parents[2] / "labels" / p.parent.name / p.with_suffix(".txt").name


def truth(r):
    p = r["path"]
    label_path = label(p)
    assert digest(p) == r["sha"] and (not r["lh"] or digest(label_path) == r["lh"]), p
    boxes = []
    for line in label_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        c, x, y, w, h = map(float, line.split())
        assert (
            c == 0
            and w > 0
            and h > 0
            and min(x - w / 2, y - h / 2, 1 - x - w / 2, 1 - y - h / 2) >= -1e-4
        ), p
        boxes.append([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
    assert len(boxes) == r["n"]
    return boxes


if __name__ == "__main__":
    os.environ.update(YOLO_CONFIG_DIR=str(two / "settings"), YOLO_OFFLINE="true")
    from ultralytics import YOLO

    model = YOLO(str(weights))
    train = [(k, r) for k, r in inventory().items() if r["split"] == "train"]
    cv2.setNumThreads(1)
    with open("predictions.jsonl", "w") as f:
        for i in range(0, len(train), 12):
            batch = train[i : i + 12]
            imgs = [cv2.imread(str(r["path"])) for k, r in batch]
            results = model.predict(
                imgs, imgsz=960, conf=0.25, device=0, verbose=False, rect=False
            )
            for (k, r), res in zip(batch, results, strict=True):
                pred = [
                    [*a, b]
                    for a, b in zip(res.boxes.xyxyn.tolist(), res.boxes.conf.tolist())
                ]
                print(json.dumps(dict(key=k, gt=truth(r), pred=pred)), file=f)
            if i % 480 == 0:
                print(i, len(train), flush=True)
    print("Finished", len(train))
