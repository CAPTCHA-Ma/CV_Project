"""Click points on a rectified image to read ground coordinates and distance.

Usage:
    py -3.12 -m experiments.manual_measurement calibration/fixtures/ground/images/1.jpg

Left click: report ground (X, Y) and distances for that pixel.
Right click or 'q': quit.

The image is first rectified with ``configs/camera.yaml`` so that clicked
pixels are in the same canvas the measurement modules expect.  Invalid
pixels (black border, above the horizon, beyond range) print as invalid.

This is the manual verification required by issue #4: it checks the
geometry against a tape measure without involving YOLO or the detector.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from calibration.undistortion import DEFAULT_CAMERA, Undistorter, read_image
from measurement.distance import calculate_distance
from measurement.homography import pixel_to_ground


def describe(u, v, max_range_m):
    """Return a one-line report for pixel (u, v)."""
    ground = pixel_to_ground(u, v, max_range_m=max_range_m)
    if ground is None:
        return f"({u:6.1f}, {v:6.1f})  invalid"
    distance = calculate_distance(ground, max_range_m=max_range_m)
    if distance is None:
        return f"({u:6.1f}, {v:6.1f})  invalid"
    X, Y = ground
    return (f"({u:6.1f}, {v:6.1f})  X={X:+.3f} m  Y={Y:+.3f} m  "
            f"forward={distance['forward']:.3f} m  "
            f"ground={distance['ground']:.3f} m  "
            f"lateral={distance['lateral']:+.3f} m")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path, help="raw image to rectify and click on")
    parser.add_argument("--camera", type=Path, default=DEFAULT_CAMERA)
    parser.add_argument("--max-range-m", type=float, default=10.0)
    parser.add_argument("--output", type=Path,
                        help="optional path to save the annotated image")
    args = parser.parse_args()

    undistorter = Undistorter(args.camera)
    frame = undistorter.undistort(read_image(args.image))

    window = "manual measurement"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    state = {"last": None}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["last"] = (x, y)
            print(describe(x, y, args.max_range_m), flush=True)

    cv2.setMouseCallback(window, on_mouse)

    while True:
        display = frame.copy()
        if state["last"] is not None:
            x, y = state["last"]
            cv2.drawMarker(display, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
        cv2.imshow(window, display)
        key = cv2.waitKey(20) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()

    if args.output is not None:
        success, data = cv2.imencode(args.output.suffix, frame)
        if not success:
            raise ValueError(f"Cannot encode image: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        data.tofile(args.output)
        print(f"wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
