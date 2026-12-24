import os
import cv2
import numpy as np
from mine import root, truth, write
from review import data
import random

cv2.setNumThreads(1)
rng = random.Random(42)


def make():
    pool = [
        k
        for k, r in data.items()
        if r["kind"] == "local" and r["split"] == "train" and r["n"]
    ]
    rng.shuffle(pool)
    chosen = []
    thumbs = []
    counts = {}
    for k in pool:
        r = data[k]
        group = r["group"]
        if counts.get(group, 0) >= 12:
            continue
        gt = truth(r)
        top = max(g[3] for g in gt) + 0.06
        if top > 0.73:
            continue
        im = cv2.imread(str(r["path"]))
        h, w = im.shape[:2]
        y = int(np.ceil(h * top))
        width = int((h - y) * 1.9)
        x = rng.randint(int(0.1 * w), int(0.9 * w) - width)
        tile = im[y:, x : x + width]
        thumb = cv2.resize(
            cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY),
            (32, 18),
            interpolation=cv2.INTER_AREA,
        )
        if thumb.std() < 9 or any(
            cv2.norm(t, thumb, cv2.NORM_L1) < 576 * 10 for t in thumbs
        ):
            continue
        thumbs.append(thumb)
        counts[group] = counts.get(group, 0) + 1
        name = f"road{len(chosen):03}.jpg"
        assert cv2.imwrite(name, tile)
        chosen.append(dict(name=name, key=k, x=x, y=y, w=width, h=h - y))
        if len(chosen) == 120:
            break
    write("patches.csv", chosen)
    print(len(chosen), counts)
    for i in range(0, len(chosen), 60):
        canvas = np.zeros((800, 1200, 3), np.uint8)
        for j, r in enumerate(chosen[i : i + 60]):
            a, b = divmod(j, 6)
            img = cv2.resize(cv2.imread(r["name"]), (200, 80))
            cv2.putText(img, str(i + j), (3, 17), 0, 0.5, (0, 255, 255), 1)
            canvas[a * 80 : a * 80 + 80, b * 200 : b * 200 + 200] = img
        cv2.imwrite(f"roads{i}.jpg", canvas)


if __name__ == "__main__":
    (root / "pool").mkdir(exist_ok=True)
    os.chdir(root / "pool")
    make()
