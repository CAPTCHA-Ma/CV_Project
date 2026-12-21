"""Compare the three contact-point choices on synthetic rectified frames.

Real speed-bump frames are not stored in the repository (they live in the
team shared dataset directory).  This script generates controlled rectified
frames with a known ground-truth front edge so the three methods can be
compared reproducibly:

- box centre
- bottom centre (P0)
- front-edge refinement (P1)

Usage:
    py -3.12 -m experiments.contact_point_comparison
    py -3.12 -m experiments.contact_point_comparison --output-dir outputs
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from calibration.extrinsic_calibration import load_ground
from calibration.undistortion import load_camera
from detection.contact_point import extract_contact_point
from measurement.homography import pixel_to_ground

WIDTH, HEIGHT = 1920, 1080
DEPTH_M = 0.35

# (name, front_left (X, Y), front_right (X, Y))
SCENES = [
    ("straight_2.0m", (-0.7, 2.0), (0.7, 2.0)),
    ("straight_3.0m", (-0.7, 3.0), (0.7, 3.0)),
    ("straight_5.0m", (-0.7, 5.0), (0.7, 5.0)),
    ("angled_2.0m", (-0.8, 2.1), (0.8, 1.9)),
    ("angled_2.4m", (-0.8, 2.6), (0.8, 2.2)),
    ("angled_3.5m", (-0.8, 3.75), (0.8, 3.25)),
    ("angled_5.0m", (-0.8, 5.25), (0.8, 4.75)),
]


def build_scene(camera, ground, front_left, front_right):
    """Return (frame, bbox, truth_Y, points) for one synthetic scene."""
    H = ground.ground_to_rectified_homography(camera)

    def to_pixel(X, Y):
        homogeneous = H @ np.array([X, Y, 1.0])
        return homogeneous[0] / homogeneous[2], homogeneous[1] / homogeneous[2]

    corners = [
        to_pixel(front_left[0], front_left[1]),
        to_pixel(front_right[0], front_right[1]),
        to_pixel(front_right[0], front_right[1] + DEPTH_M),
        to_pixel(front_left[0], front_left[1] + DEPTH_M),
    ]
    frame = np.full((HEIGHT, WIDTH, 3), 110, dtype=np.uint8)
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 8, (HEIGHT, WIDTH, 1)).astype(np.int16)
    frame = (frame.astype(np.int16) + noise).clip(0, 255).astype(np.uint8)
    polygon = np.array(corners, dtype=np.int32)
    cv2.fillPoly(frame, [polygon], (0, 210, 255))
    cv2.polylines(frame, [polygon], True, (0, 0, 0), 2)

    array = np.array(corners)
    x1, y1 = array.min(axis=0)
    x2, y2 = array.max(axis=0)
    bbox = (float(x1), float(y1), float(x2), float(y2))

    # Ground-truth contact point: front edge at X = 0.
    t = (0.0 - front_left[0]) / (front_right[0] - front_left[0])
    truth_y = front_left[1] + t * (front_right[1] - front_left[1])
    truth_pixel = to_pixel(0.0, truth_y)
    return frame, bbox, truth_y, truth_pixel


def draw_overlay(frame, bbox, centre, p0, p1, truth):
    image = frame.copy()
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    cv2.rectangle(image, (x1, y1), (x2, y2), (255, 120, 0), 2)
    for point, colour, radius, label in (
        (centre, (160, 160, 160), 6, "centre"),
        (p0, (0, 180, 0), 8, "P0"),
        (p1, (0, 0, 255), 8, "P1"),
    ):
        if point is not None:
            px = (int(round(point[0])), int(round(point[1])))
            cv2.circle(image, px, radius, colour, -1)
            cv2.putText(image, label, (px[0] + 10, px[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
    tx, ty = (int(round(truth[0])), int(round(truth[1])))
    cv2.drawMarker(image, (tx, ty), (255, 0, 255), cv2.MARKER_CROSS, 24, 2)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path,
                        help="directory to write overlay images (optional)")
    args = parser.parse_args()

    camera = load_camera()
    ground = load_ground()
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'scene':=^16} {'truth Y':>8} {'centre err':>11} {'P0 err':>10} {'P1 err':>10}")
    for name, front_left, front_right in SCENES:
        frame, bbox, truth_y, truth_pixel = build_scene(camera, ground, front_left, front_right)
        centre = ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)
        p0 = extract_contact_point(frame, bbox, method="p0")
        p1 = extract_contact_point(frame, bbox, method="p1")

        errors = []
        for point in (centre, p0, p1):
            ground_point = pixel_to_ground(*point) if point is not None else None
            errors.append(None if ground_point is None else ground_point[1] - truth_y)
        print(f"{name:16s} {truth_y:8.2f} {errors[0]:+11.3f} {errors[1]:+10.3f} {errors[2]:+10.3f}")

        if args.output_dir is not None:
            overlay = draw_overlay(frame, bbox, centre, p0, p1, truth_pixel)
            path = args.output_dir / f"contact_point_{name}.png"
            success, data = cv2.imencode(".png", overlay)
            if not success:
                raise ValueError(f"Cannot encode {path}")
            data.tofile(path)
    if args.output_dir is not None:
        print(f"overlays written to {args.output_dir}")


if __name__ == "__main__":
    main()
