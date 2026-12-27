"""Adjacent frames only provide confidence support. Position and confidence always come from the current frame."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np


def geometry(det):
    x1, y1, x2, y2 = det["bbox"]
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=float)


def affinity(a, b, height):
    """When a thin target shifts a few pixels vertically, IoU may be zero; check centre and scale together."""
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    width = max(a[2], b[2])
    ratio = width / min(a[2], b[2])
    y_limit = min(0.05 * height, max(0.012 * height, 1.5 * max(a[3], b[3])))
    if dx > 0.45 * width or dy > y_limit or ratio > 1.55:
        return None
    overlap = np.maximum(0, (a[2:] + b[2:]) / 2 - [dx, dy])
    area = np.minimum(overlap, np.minimum(a[2:], b[2:])).prod()
    iou = area / (a[2] * a[3] + b[2] * b[3] - area)
    return iou - 0.3 * dx / width - 0.2 * (ratio - 1) - 0.25 * dy / y_limit


def spans_pair(box, parts):
    """Drop a wide box that spans two separate bumps only when their horizontal ranges are really apart and they overlap vertically."""
    x, y, w, h = box
    inside = [
        p
        for p in parts
        if p[2] < 0.78 * w
        and abs(p[1] - y) < 0.5 * (h + p[3])
        and abs(p[0] - x) + 0.25 * p[2] <= 0.5 * w
    ]
    return any(
        abs(a[0] - b[0]) > (a[2] + b[2]) / 2 and abs(a[1] - b[1]) < (a[3] + b[3]) / 2
        for a, b in combinations(inside, 2)
    )


@dataclass
class Track:
    box: np.ndarray
    velocity: np.ndarray
    age: int = 0
    weak: int = 0

    def prediction(self):
        box = self.box + self.velocity * (self.age + 1)
        box[2:] = np.maximum(box[2:], 1)
        return box


class Association:
    """Match strong candidates first, then let remaining tracks support weak candidates. Weak candidates cannot confirm themselves."""

    def __init__(self, confidence, max_gap):
        self.confidence = confidence
        self.max_gap = max_gap
        self.tracks = []

    def step(self, detections, height):
        boxes = [geometry(d) for d in detections]
        strong = {
            i for i, d in enumerate(detections) if d["confidence"] >= self.confidence
        }
        parts = [boxes[i] for i in strong]
        active = [t.prediction() for t in self.tracks]
        visible = [p for t, p in zip(self.tracks, active) if t.age == 0]
        # When two separate bumps suddenly become one wide box, hold it back so distance is not measured in the gap.
        rejected = {
            i
            for i, b in enumerate(boxes)
            if spans_pair(b, parts) or spans_pair(b, visible)
        }
        strong -= rejected
        weak = set(range(len(boxes))) - strong - rejected
        free = set(range(len(active)))
        accepted = set(strong)
        matched = set()
        for group in (strong, weak):
            edges = []
            for j in free:
                t = self.tracks[j]
                if group is weak and t.weak + t.age >= self.max_gap:
                    continue
                for i in group:
                    score = affinity(active[j], boxes[i], height)
                    if score is not None and score >= -0.15:
                        edges.append((score, detections[i]["confidence"], j, i))
            for _, _, j, i in sorted(edges, reverse=True):
                if j not in free or i in matched:
                    continue
                t = self.tracks[j]
                t.velocity = 0.7 * t.velocity + 0.3 * (boxes[i] - t.box) / (1 + t.age)
                t.box = boxes[i]
                t.weak = t.weak + t.age + 1 if i in weak else 0
                t.age = 0
                free.remove(j)
                matched.add(i)
                accepted.add(i)
        for j in free:
            self.tracks[j].age += 1
        self.tracks = [t for t in self.tracks if t.age + t.weak <= self.max_gap]
        for i in sorted(strong - matched):
            self.tracks.append(Track(boxes[i], np.zeros(4)))
        return accepted
