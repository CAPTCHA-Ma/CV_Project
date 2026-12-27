"""Greedy IoU association across frames (issue #9, ⑦ associate).

Short misses and disappearance follow ``docs/interface.md`` ⑦:

* a detection that overlaps a live track keeps that ``track_id``, so a bump that
  is missed for a few frames and comes back is still the same target;
* a track that is unmatched for more than ``max_age`` frames is dropped and its
  id is never reused, which is how "target disappeared" is represented;
* missed tracks are **not** returned by :meth:`Tracker.associate`, so no ghost
  box is drawn from a stale position.
"""


def iou(box_a, box_b):
    """Intersection over union of two ``xyxy`` boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    intersection_width = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    intersection_height = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = intersection_width * intersection_height
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0.0 else 0.0


class Tracker:
    """Assign stable ``track_id`` values to per-frame detections."""

    def __init__(self, iou_threshold=0.3, max_age=5):
        self.iou_threshold = float(iou_threshold)
        self.max_age = int(max_age)
        self._boxes = {}
        self._missed = {}
        self._next_id = 1

    def reset(self):
        """Forget every track, e.g. when switching video source."""
        self._boxes.clear()
        self._missed.clear()
        self._next_id = 1

    def associate(self, detections):
        """Return the detections with a ``track_id`` added to each dict."""
        candidates = []
        for index, detection in enumerate(detections):
            for track_id, box in self._boxes.items():
                score = iou(detection["bbox"], box)
                if score >= self.iou_threshold:
                    candidates.append((score, index, track_id))
        candidates.sort(reverse=True)

        matched = {}
        claimed = set()
        for _, index, track_id in candidates:
            if index in matched or track_id in claimed:
                continue
            matched[index] = track_id
            claimed.add(track_id)

        results = []
        fresh = set()
        for index, detection in enumerate(detections):
            track_id = matched.get(index)
            if track_id is None:
                track_id = self._next_id
                self._next_id += 1
                fresh.add(track_id)
            self._boxes[track_id] = tuple(detection["bbox"])
            self._missed[track_id] = 0
            results.append({**detection, "track_id": track_id})

        for track_id in list(self._boxes):
            if track_id in claimed or track_id in fresh:
                continue
            self._missed[track_id] += 1
            if self._missed[track_id] > self.max_age:
                del self._boxes[track_id]
                del self._missed[track_id]
        return results

    @property
    def active_ids(self):
        return tuple(sorted(self._boxes))


_default_tracker = Tracker()


def associate(detections):
    """Module-level wrapper matching the signature in ``docs/interface.md`` ⑦."""
    return _default_tracker.associate(detections)
