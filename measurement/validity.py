"""Pixel validity checks shared by the geometric measurement modules.

A rectified pixel is usable for measurement only when it lies on the
rectified canvas and the rectified pixel maps back to a raw pixel that
actually exists.  The second condition is what rejects the black border
introduced by ``getOptimalNewCameraMatrix`` (issue #13).

The mapping below is the inverse of the rectification: a rectified pixel
gives normalized coordinates through ``P``, then the distortion model gives
the raw pixel.  This matches what ``cv2.initUndistortRectifyMap`` samples
from, and was verified to have no false positives against ``cv2.remap``.
"""

import numpy as np


def in_canvas(camera, u, v):
    """True when ``(u, v)`` lies on the rectified canvas."""
    width, height = camera.image_size_wh
    return 0.0 <= u < width and 0.0 <= v < height


def has_image_data(camera, u, v):
    """True when the rectified pixel maps back inside the raw image."""
    x = (u - camera.P[0, 2]) / camera.P[0, 0]
    y = (v - camera.P[1, 2]) / camera.P[1, 1]
    r2 = x * x + y * y
    k1, k2, p1, p2, k3 = camera.D
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    raw_u = camera.K[0, 0] * xd + camera.K[0, 2]
    raw_v = camera.K[1, 1] * yd + camera.K[1, 2]
    width, height = camera.image_size_wh
    return (0.0 <= raw_u < width) and (0.0 <= raw_v < height)


def is_measurable(camera, u, v):
    """True when ``(u, v)`` is on the canvas and has image data."""
    return in_canvas(camera, u, v) and has_image_data(camera, u, v)


def finite_pair(u, v):
    """Return ``(float(u), float(v))`` or ``None`` if not finite numbers."""
    try:
        u = float(u)
        v = float(v)
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    return u, v
