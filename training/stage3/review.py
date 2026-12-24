import json
import cv2
import numpy as np
from mine import inventory, write

data = inventory()


def iou(a, b):
    x, y, X, Y = a[:4]
    u, v, U, V = b
    inter = max(0, min(X, U) - max(x, u)) * max(0, min(Y, V) - max(y, v))
    return inter / ((X - x) * (Y - y) + (U - u) * (V - v) - inter)


def cases():
    result = []
    for line in open("predictions.jsonl"):
        r = json.loads(line)
        gt = r["gt"]
        left = gt.copy()
        for box in sorted(r["pred"], key=lambda z: -z[-1]):
            best = max(left, key=lambda g: iou(box, g), default=None)
            if best and iou(box, best) >= 0.5:
                left.remove(best)
                continue
            m = max([iou(box, g) for g in gt], default=0)
            kind = (
                "empty"
                if not gt
                else "duplicate"
                if m >= 0.5
                else "offset"
                if m >= 0.1
                else "review"
            )
            result.append(
                dict(key=r["key"], kind=kind, conf=box[-1], iou=m, box=box[:4])
            )
    return result


def sheet(items, name, w=180, h=102, cols=8, per=80):
    for start in range(0, len(items), per):
        canvas = np.zeros((h * (per // cols), w * cols, 3), np.uint8)
        for j, (key, box) in enumerate(items[start : start + per]):
            im = cv2.resize(cv2.imread(str(data[key]["path"])), (w, h))
            if box:
                x, y, X, Y = (np.array(box) * [w, h, w, h]).astype(int)
                cv2.rectangle(im, (x, y), (X, Y), (0, 0, 255), 1)
            cv2.putText(im, str(start + j), (2, 16), 0, 0.52, (0, 255, 255), 2)
            a, b = divmod(j, cols)
            canvas[a * h : (a + 1) * h, b * w : (b + 1) * w] = im
        cv2.imwrite(f"{name}{start}.jpg", canvas)


if __name__ == "__main__":
    neg = [(k, None) for k, r in data.items() if not r["n"] and r["split"] == "train"]
    sheet(neg, "neg")
    cases_all = cases()
    write("errors.csv", cases_all)
    review = sorted(
        [r for r in cases_all if r["kind"] in ("review", "empty")],
        key=lambda r: -r["conf"],
    )
    write("review.csv", review)
    sheet([(r["key"], r["box"]) for r in review], "review", 260, 150, 5, 40)
    from collections import Counter

    print(Counter((r["key"][:10], r["kind"]) for r in cases_all))
