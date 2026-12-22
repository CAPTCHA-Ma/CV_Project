"""Overlay boxes, contact points, distances and FPS (issue #9, ⑧ render).

``docs/interface.md`` ⑧ requires an invalid distance to stay visible: drawing
nothing would look like "no detection" to whoever watches the stream, so the
box turns red and the label reads ``distance: invalid``.
"""

import cv2

FONT = cv2.FONT_HERSHEY_SIMPLEX
COLOR_VALID = (0, 200, 0)
COLOR_INVALID = (0, 0, 255)
COLOR_CONTACT = (0, 255, 255)
COLOR_TEXT = (255, 255, 255)
INVALID_TEXT = "distance: invalid"
BOX_THICKNESS = 2
FONT_SCALE = 0.5


def render(frame, results, fps=None):
    """Draw every result on ``frame`` and return it.

    ``fps`` is passed explicitly so the counter still shows on frames with no
    detection; otherwise the first result carrying an ``fps`` value is used.
    """
    height, width = frame.shape[:2]
    if fps is None:
        fps = next(
            (result["fps"] for result in results if result.get("fps") is not None), None
        )

    for result in results:
        x1, y1, x2, y2 = (int(round(value)) for value in result["bbox"])
        distance = result.get("distance")
        color = COLOR_VALID if distance is not None else COLOR_INVALID
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, BOX_THICKNESS)

        label = "#{} {} {:.2f}".format(
            result.get("track_id", "-"), result.get("class_name", ""), result.get("confidence", 0.0)
        )
        cv2.putText(
            frame, label, (x1, max(14, y1 - 8)), FONT, FONT_SCALE, color, 1, cv2.LINE_AA
        )

        point = result.get("contact")
        if point is not None:
            cv2.circle(
                frame, (int(round(point[0])), int(round(point[1]))), 4, COLOR_CONTACT, -1
            )

        if distance is None:
            text, text_color = INVALID_TEXT, COLOR_INVALID
        else:
            text = "forward {:.2f}m  ground {:.2f}m".format(
                distance["forward"], distance["ground"]
            )
            text_color = COLOR_TEXT
        baseline = min(height - 6, y2 + 20)
        cv2.putText(frame, text, (x1, baseline), FONT, FONT_SCALE, text_color, 1, cv2.LINE_AA)

    if fps is not None:
        cv2.putText(
            frame, "FPS {:.1f}".format(fps), (12, 28), FONT, 0.7, COLOR_TEXT, 2, cv2.LINE_AA
        )
    return frame
