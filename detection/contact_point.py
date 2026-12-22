"""Extract the ground contact point of a speed bump from a detection box.

The YOLO bounding box covers the whole visible bump, not its contact with
the ground.  Because the bump has height, the box centre lies on the raised
surface and does not satisfy the ground-plane constraint ``Z = 0``.  The
contact point must be lowered to the bump's ground edge first.

Three methods are provided:

- **P0** (:func:`extract_contact_point`, ``method="p0"``): bottom-centre of
  the detection box, ``u = (xmin + xmax) / 2``, ``v = ymax``.  Simple and
  valid when the bump is roughly horizontal across the image.
- **P1** (:func:`extract_front_edge_point`, or ``method="p1"``): locate the
  bump's front edge inside the box ROI with Canny edges and line fitting,
  then intersect that line with the ground forward centre line (``X = 0``)
  in pixel space.  Falls back to P0 when the front edge cannot be located.
- **center** (``method="center"``): intersection of the box diagonals,
  ``u = (xmin + xmax) / 2``, ``v = (ymin + ymax) / 2``.  Provided for
  field comparison against P0.

Invalid boxes return ``None``; see ``docs/interface.md`` for the contract.
The returned coordinates are in the rectified image canvas that
``calibration.undistortion.undistort`` produces.
"""

import math
from functools import lru_cache

import cv2
import numpy as np

from calibration.extrinsic_calibration import load_ground
from calibration.undistortion import load_camera
from measurement.validity import has_image_data, in_canvas

# Pixels within this distance of the bottom image row are treated as
# truncated: the bump's lower edge may continue past the image border.
TRUNCATION_MARGIN_PX = 2.0

# P1 parameters.
_ROI_PAD_PX = 4
_LOWER_BAND_FRACTION = 0.35
_MAX_EDGE_ANGLE_DEG = 30.0
_CANNY_LOW = 50
_CANNY_HIGH = 150
_HOUGH_THRESHOLD = 20
_HOUGH_MAX_GAP_FRACTION = 0.08
_MIN_SEGMENT_FRACTION = 0.15
_CLUSTER_V_TOLERANCE_PX = 6.0
_CLUSTER_SLOPE_TOLERANCE = 0.15
_REFINE_TOLERANCE_PX = 2.0

# Same kernel as cv2.GaussianBlur(..., (5, 5), 0), applied via sepFilter2D.
_GAUSSIAN_KERNEL_5 = cv2.getGaussianKernel(5, 0)


@lru_cache(maxsize=1)
def _default_camera():
    return load_camera()


@lru_cache(maxsize=1)
def _default_ground():
    return load_ground()


@lru_cache(maxsize=1)
def _homography_inverse():
    camera = _default_camera()
    ground = _default_ground()
    H = ground.ground_to_rectified_homography(camera)
    return np.linalg.inv(H)


def _parse_bbox(bbox):
    """Return four floats ``(x1, y1, x2, y2)`` or ``None``."""
    if bbox is None:
        return None
    try:
        if len(bbox) != 4:
            return None
        x1, y1, x2, y2 = (float(value) for value in bbox)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _frame_size(frame):
    """Return ``(height, width)`` and validate the frame shape."""
    if frame is None or not hasattr(frame, "shape") or len(frame.shape) < 2:
        raise ValueError("frame must be a rectified image")
    height, width = frame.shape[:2]
    camera_width, camera_height = _default_camera().image_size_wh
    if (width, height) != (camera_width, camera_height):
        raise ValueError(
            f"Expected a rectified frame at (width, height) "
            f"{(camera_width, camera_height)}, got {(width, height)}"
        )
    return height, width


def _validated_bbox(bbox, height, width):
    """Return a bbox that is fully inside the canvas and not truncated."""
    parsed = _parse_bbox(bbox)
    if parsed is None:
        return None
    x1, y1, x2, y2 = parsed
    # The box must be fully inside the canvas.  A box extending past the
    # border is clipped there and its bottom edge is unreliable.
    if x1 < 0.0 or y1 < 0.0 or x2 > width or y2 > height:
        return None
    # Bottom edge within the truncation margin of the last row.
    if y2 > (height - 1) - TRUNCATION_MARGIN_PX:
        return None
    return parsed


def _p0_point(bbox, height, width):
    """Bottom-centre point for an already validated bbox."""
    x1, y1, x2, y2 = bbox
    u = (x1 + x2) / 2.0
    v = y2
    camera = _default_camera()
    if not in_canvas(camera, u, v):
        return None
    if not has_image_data(camera, u, v):
        return None
    return float(u), float(v)


def _center_point(bbox, height, width):
    """Diagonal intersection (box centre) for an already validated bbox."""
    x1, y1, x2, y2 = bbox
    u = (x1 + x2) / 2.0
    v = (y1 + y2) / 2.0
    camera = _default_camera()
    if not in_canvas(camera, u, v):
        return None
    if not has_image_data(camera, u, v):
        return None
    return float(u), float(v)


def _refine_line(edges, line_model, origin_x, origin_y, x_min, x_max, y_min, y_max):
    """Least-squares refit a line to edge points within a tolerance."""
    m, b_global = line_model
    # Edge pixel coordinates in global image coordinates.
    ys, xs = np.nonzero(edges)
    if len(xs) == 0:
        return None
    gx = xs + origin_x
    gy = ys + origin_y
    mask = (gx >= x_min) & (gx <= x_max) & (gy >= y_min) & (gy <= y_max)
    if mask.sum() < 4:
        return None
    gx = gx[mask].astype(float)
    gy = gy[mask].astype(float)
    distance = np.abs(gy - (m * gx + b_global))
    inliers = distance <= _REFINE_TOLERANCE_PX
    if inliers.sum() < 4:
        return None
    gx = gx[inliers]
    gy = gy[inliers]
    if np.ptp(gx) < 2.0:
        return None
    design = np.column_stack((gx, np.ones_like(gx)))
    solution, *_ = np.linalg.lstsq(design, gy, rcond=None)
    return float(solution[0]), float(solution[1])


def _front_edge_line(frame, bbox):
    """Fit the bump front edge as ``v = m * u + b`` in global pixels."""
    x1, y1, x2, y2 = bbox
    height, width = frame.shape[:2]
    box_width = x2 - x1
    box_height = y2 - y1
    pad = _ROI_PAD_PX
    rx1 = max(0, int(math.floor(x1)) - pad)
    ry1 = max(0, int(math.floor(y1)) - pad)
    rx2 = min(width, int(math.ceil(x2)) + pad)
    ry2 = min(height, int(math.ceil(y2)) + pad)
    roi = np.ascontiguousarray(frame[ry1:ry2, rx1:rx2])
    if roi.size == 0:
        return None
    if roi.ndim == 3:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    else:
        gray = roi
    # Use an explicit separable Gaussian filter instead of cv2.GaussianBlur:
    # OpenCV 4.13's GaussianBlur intermittently raises "Unknown C++ exception"
    # under multithreading on this platform.  sepFilter2D with the same
    # kernel is deterministic and agrees within 1 gray level.
    kernel = _GAUSSIAN_KERNEL_5
    gray = cv2.sepFilter2D(gray, -1, kernel, kernel)
    edges = cv2.Canny(gray, _CANNY_LOW, _CANNY_HIGH)
    if not edges.any():
        return None

    # Front edge lives in the lower part of the box.  Mask out the upper
    # region so the bump's back edge (also horizontal) is not picked.
    band_top_global = y1 + _LOWER_BAND_FRACTION * box_height
    band_top_local = max(0, int(math.ceil(band_top_global)) - ry1)
    if band_top_local > 0:
        edges[:band_top_local, :] = 0
    if not edges.any():
        return None

    min_line_length = max(10, int(_MIN_SEGMENT_FRACTION * box_width))
    max_gap = max(5, int(_HOUGH_MAX_GAP_FRACTION * box_width))
    segments = cv2.HoughLinesP(
        edges, 1, np.pi / 180.0, threshold=_HOUGH_THRESHOLD,
        minLineLength=min_line_length, maxLineGap=max_gap,
    )
    if segments is None:
        return None

    max_slope = math.tan(math.radians(_MAX_EDGE_ANGLE_DEG))
    x_center = (x1 + x2) / 2.0
    candidates = []
    for segment in segments[:, 0, :]:
        sx1, sy1, sx2, sy2 = (float(v) for v in segment)
        gx1, gy1 = sx1 + rx1, sy1 + ry1
        gx2, gy2 = sx2 + rx1, sy2 + ry1
        dx = gx2 - gx1
        if abs(dx) < 1e-6:
            continue
        m = (gy2 - gy1) / dx
        if abs(m) > max_slope:
            continue
        length = math.hypot(gx2 - gx1, gy2 - gy1)
        v_mid = (gy1 + gy2) / 2.0
        if v_mid < band_top_global or v_mid > y2 + 2.0:
            continue
        v_at_center = gy1 + m * (x_center - gx1)
        candidates.append((length, m, v_at_center, gx1, gy1, gx2, gy2))
    if not candidates:
        return None

    # Prefer the lowest (largest v) substantial line, which is the front
    # edge closest to the camera.
    longest = max(c[0] for c in candidates)
    substantial = [c for c in candidates if c[0] >= 0.5 * longest]
    best = max(substantial, key=lambda c: c[2])
    best_m = best[1]
    best_v = best[2]

    # Collect segments belonging to the same line and fit endpoints.
    points = []
    for length, m, v_center, gx1, gy1, gx2, gy2 in candidates:
        if abs(m - best_m) <= _CLUSTER_SLOPE_TOLERANCE and abs(v_center - best_v) <= _CLUSTER_V_TOLERANCE_PX:
            points.append((gx1, gy1, length))
            points.append((gx2, gy2, length))
    if len(points) < 2:
        return None
    xs = np.array([p[0] for p in points], dtype=float)
    ys = np.array([p[1] for p in points], dtype=float)
    if np.ptp(xs) < 2.0:
        return None
    design = np.column_stack((xs, np.ones_like(xs)))
    solution, *_ = np.linalg.lstsq(design, ys, rcond=None)
    m = float(solution[0])
    b = float(solution[1])

    # Refit on nearby Canny edge points for sub-pixel accuracy.
    refined = _refine_line(edges, (m, b), rx1, ry1, x1, x2, band_top_global, y2 + 2.0)
    if refined is not None:
        m, b = refined
    return m, b


def extract_front_edge_point(frame, bbox):
    """P1: locate the bump front edge and intersect it with the forward centre line.

    Returns ``(u, v)`` in the rectified canvas, or ``None`` when the front
    edge cannot be located or the intersection is not a valid contact point.
    """
    height, width = _frame_size(frame)
    validated = _validated_bbox(bbox, height, width)
    if validated is None:
        return None
    x1, y1, x2, y2 = validated
    line = _front_edge_line(frame, validated)
    if line is None:
        return None
    m, b = line

    # Forward centre line of the vehicle in ground coordinates is X = 0.
    # With Hi = inv(H), X = (Hi[0,0] u + Hi[0,1] v + Hi[0,2]) / (row2 @ [u,v,1]).
    # Setting the numerator to zero gives u = a * v + c.
    Hi = _homography_inverse()
    if abs(Hi[0, 0]) < 1e-12:
        return None
    a = -Hi[0, 1] / Hi[0, 0]
    c = -Hi[0, 2] / Hi[0, 0]
    # v = m * (a v + c) + b  ->  v (1 - m a) = m c + b
    denominator = 1.0 - m * a
    if abs(denominator) < 1e-9:
        return None
    v = (m * c + b) / denominator
    u = a * v + c
    if not (math.isfinite(u) and math.isfinite(v)):
        return None

    box_height = y2 - y1
    if not (x1 - 0.5 <= u <= x2 + 0.5):
        return None
    if not (y1 + 0.25 * box_height <= v <= y2 + 0.5):
        return None
    if v > (height - 1) - TRUNCATION_MARGIN_PX:
        return None
    camera = _default_camera()
    if not in_canvas(camera, u, v):
        return None
    if not has_image_data(camera, u, v):
        return None
    return float(u), float(v)


def extract_contact_point(frame, bbox, method="p0"):
    """Extract the contact point ``(u, v)`` for a detection box.

    ``method="p0"`` returns the bottom-centre of the box (default,
    documented in ``docs/interface.md``).  ``method="p1"`` runs front-edge
    refinement and falls back to P0 when refinement fails; if P0 is also
    invalid the result is ``None``.  ``method="center"`` returns the
    intersection of the box diagonals (box centre).
    """
    if method not in ("p0", "p1", "center"):
        raise ValueError("method must be 'p0', 'p1', or 'center'")
    height, width = _frame_size(frame)
    validated = _validated_bbox(bbox, height, width)
    if validated is None:
        return None
    if method == "center":
        return _center_point(validated, height, width)
    if method == "p1":
        refined = extract_front_edge_point(frame, validated)
        if refined is not None:
            return refined
    return _p0_point(validated, height, width)
