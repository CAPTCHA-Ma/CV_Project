import cv2
import numpy as np
from mine import digest, inventory, read, root, two, write

cv2.setNumThreads(3)
data = inventory()


def thumb(p):
    im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(im, (32, 18), interpolation=cv2.INTER_AREA)


test = read(two / "runs/independent_relabel/test_manifest.csv")
assert len(test) == 128
hold = {k: r["path"] for k, r in data.items() if r["split"] == "val"}
for row in test:
    p = root.parent / "rebuild/relabel" / row["image"]
    assert (
        digest(p) == row["sha256"]
        and digest(p.with_suffix(".txt")) == row["label_sha256"]
    )
    hold[row["image"]] = p


def flatten(ims):
    return np.array(ims, np.float32).reshape(len(ims), -1)


refs = [thumb(p) for p in hold.values()]
refs = flatten(refs + [im[:, ::-1] for im in refs])
keys = [k for k, r in data.items() if r["split"] == "train"]
x = flatten([thumb(data[k]["path"]) for k in keys])
matches = cv2.BFMatcher(cv2.NORM_L1).match(x, refs)
rows = [
    dict(
        key=keys[m.queryIdx],
        nearest=list(hold)[m.trainIdx % len(hold)],
        mae=m.distance / 576,
    )
    for m in matches
]
write("distance.csv", rows)
print(
    len(rows), len(hold), sum(r["mae"] < 5 for r in rows), min(r["mae"] for r in rows)
)
