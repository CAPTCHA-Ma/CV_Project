import os
from pathlib import Path
import cv2
import numpy as np
from mine import digest, inventory, read, root, two

os.environ.update(YOLO_CONFIG_DIR=str(two / "settings"), YOLO_OFFLINE="true")
from ultralytics.data.utils import (
    check_det_dataset,
    img2label_paths,
    verify_image_label,
)

cv2.setNumThreads(2)
ds = check_det_dataset(str(root / "dataset.yaml"), autodownload=False)
data = inventory()
rows = read(root / "manifest.csv")
test = read(two / "runs/independent_relabel/test_manifest.csv")
reserved = {r["sha256"] for r in test} | {
    r["sha"] for r in data.values() if r["split"] == "val"
}
assert len(reserved) == 601 and len({r["sha256"] for r in rows}) == len(rows)


def thumb(p):
    return cv2.resize(cv2.imread(str(p), 0), (32, 18), interpolation=cv2.INTER_AREA)


refs = [thumb(r["path"]) for r in data.values() if r["split"] == "val"]
refs.extend(thumb(root.parent / "rebuild/relabel" / r["image"]) for r in test)
refs = np.float32(refs + [im[:, ::-1] for im in refs]).reshape(-1, 576)
for s in ["train", "val"]:
    group = [r for r in rows if r["split"] == s]
    files = Path(ds[s]).read_text(encoding="utf8").splitlines()
    assert len(files) == {"train": 1211, "val": 183}[s]
    assert files == [r["image"] for r in group]
    for r, p, label_path in zip(group, files, img2label_paths(files), strict=True):
        assert data[r["source"]]["split"] == s
        assert (
            digest(Path(p)) == r["sha256"]
            and digest(Path(label_path)) == r["label_sha256"]
        )
        if s == "train":
            assert r["sha256"] not in reserved
        result = verify_image_label((p, label_path, "", False, 1, 0, 0, False))
        assert result[0] and len(result[1]) == int(r["boxes"]) and not result[-1], (
            p,
            result[-1],
        )
    if s == "train":
        x = np.float32([thumb(p) for p in files]).reshape(-1, 576)
        matches = cv2.BFMatcher(cv2.NORM_L1).match(x, refs)
        minimum = min(m.distance for m in matches) / 576
        assert minimum >= 5
        print("minimum holdout MAE", minimum)
    print(
        s,
        len(files),
        "empty",
        sum(r["boxes"] == "0" for r in group),
        "boxes",
        sum(int(r["boxes"]) for r in group),
    )
print("OK")
