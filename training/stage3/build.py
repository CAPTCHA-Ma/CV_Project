from pathlib import Path
import json
import cv2
import numpy as np
from mine import digest, label, read, root, truth, write
from review import cases, data, sheet
from collections import Counter
import random

rng = random.Random(42)
train = {k for k, r in data.items() if r["split"] == "train"}
pred = [json.loads(line) for line in open("predictions.jsonl")]
assert len(pred) == len(train) and {p["key"] for p in pred} == train
dist = read(root / "distance.csv")
assert {r["key"] for r in dist} == train and min(float(r["mae"]) for r in dist) >= 5
errors = cases()
exclude = {data[r["key"]]["group"] for r in errors if r["kind"] in ("review", "empty")}
rows = []


def add(k, kind, p=None, roi=""):
    r = data[k]
    if p is None:
        p = r["path"]
        truth(r)
        n = r["n"]
    else:
        assert r["split"] == "train"
        label_path = label(p)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.touch(exist_ok=True)
        assert label_path.stat().st_size == 0
        n = 0
    rows.append(
        dict(
            split=r["split"],
            image=str(p),
            source=k,
            group=r["group"],
            kind=kind,
            boxes=n,
            roi=roi,
            sha256=digest(p),
            label_sha256=digest(label(p)),
        )
    )


for k, r in data.items():
    if r["kind"] == "local":
        add(k, "local")
external = [
    k
    for k, r in data.items()
    if r["split"] == "train" and r["kind"] == "original" and r["group"] not in exclude
]
rng.shuffle(external)


# Limit the number of adjacent frames in each recording.
def select(pos, night, limit, gap):
    chosen = []
    for k in external:
        r = data[k]
        if bool(r["n"]) != pos or ("night" in k) != night:
            continue
        prefix, _, frame = r["group"].rpartition("_")
        if not frame.isdigit():
            continue
        if any(prefix == q and abs(int(frame) - v) < gap for q, v in chosen):
            continue
        chosen.append((prefix, int(frame)))
        add(k, "external_positive" if pos else "external_background")
        if len(chosen) == limit:
            break
    return len(chosen)


print(
    "day/night positives, day/night backgrounds",
    select(True, False, 160, 6),
    select(True, True, 40, 8),
    select(False, False, 54, 3),
    select(False, True, 24, 5),
)
dest = root / "images/train"
dest.mkdir(parents=True, exist_ok=True)


def crop(k, name, x, y, w, h):
    r = data[k]
    gt = truth(r)
    img = cv2.imread(str(r["path"]))
    H, W = img.shape[:2]
    assert x >= 0 and y >= 0 and x + w <= W and y + h <= H
    assert all(
        x + w <= a * W or x >= c * W or y + h <= b * H or y >= d * H
        for a, b, c, d in gt
    )
    p = dest / name
    assert cv2.imwrite(str(p), img[y : y + h, x : x + w])
    add(k, "hard_crop" if name.startswith("hard") else "road_crop", p, [x, y, w, h])


for a in read(root / "pool/patches.csv"):
    crop(a["key"], a["name"], *[int(a[i]) for i in ["x", "y", "w", "h"]])
# Reviewed crosswalks and painted arrow. Skip the adjacent v018 frame 36.
for a in errors:
    k = a["key"]
    reviewed = {"v004": "0000335", "v018": "0000001", "v019": "0000031"}
    local_ok = any(
        k.startswith("v2d_stage2/" + v + "_") and k.endswith("f" + frame + ".jpg")
        for v, frame in reviewed.items()
    )
    local_ok |= k.startswith("v2d_stage2/v018_") and k.endswith("f0000034.jpg")
    if (k == "v2d_stage1/1250.jpg" and a["kind"] == "review") or (
        local_ok and a["kind"] == "empty"
    ):
        H, W = cv2.imread(str(data[k]["path"])).shape[:2]
        x, y, X, Y = a["box"]
        w, h = int(0.62 * W), int(0.48 * H)
        left = max(0, min(int((x + X) * W / 2 - w / 2), W - w))
        top = max(0, min(int((y + Y) * H / 2 - h / 2), H - h))
        crop(k, "hard_" + Path(k).name, left, top, w, h)
assert len({a["sha256"] for a in rows}) == len(rows)
assert sum(a["kind"] == "hard_crop" for a in rows) == 5
assert len({Path(a["image"]).stem for a in rows}) == len(rows)
assert len({a["image"] for a in rows}) == len(rows)
assert {a["group"] for a in rows if a["split"] == "train"}.isdisjoint(
    a["group"] for a in rows if a["split"] == "val"
)
assert sum(a["split"] == "val" for a in rows) == 183
write("manifest.csv", rows)
sheet(
    [(r["source"], None) for r in rows if r["kind"] == "external_background"],
    "selected",
)
tiles = [
    cv2.resize(cv2.imread(r["image"]), (420, 230))
    for r in rows
    if r["kind"] == "hard_crop"
]
cv2.imwrite("hard.jpg", np.vstack(tiles))
for s in ("train", "val"):
    Path(s + ".txt").write_text(
        "".join(r["image"] + "\n" for r in rows if r["split"] == s), encoding="utf-8"
    )
Path("dataset.yaml").write_text(
    f"path: {root.as_posix()}\ntrain: train.txt\nval: val.txt\nnames: [speed_bump]\n"
)
print(Counter((a["split"], a["kind"], bool(a["boxes"])) for a in rows))
