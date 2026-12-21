"""Compute forward, ground and lateral distances from ground coordinates.

Ground coordinates ``(X, Y)`` in metres come from
:func:`measurement.homography.pixel_to_ground` or
:func:`measurement.ray_plane.pixel_to_ground`.  ``+X`` is right, ``+Y`` is
forward, and the origin is the camera centre projected onto the ground.

The returned dictionary follows ``docs/interface.md``:

    {"forward": Y, "ground": hypot(X, Y), "lateral": X}

Invalid input returns ``None``.  ``Y <= 0`` means the point is behind the
camera or at the horizon; there is no forward distance to report.
"""

import math

DEFAULT_MAX_RANGE_M = 10.0


def calculate_distance(ground, max_range_m=DEFAULT_MAX_RANGE_M):
    """Return the distance dictionary for ground point ``(X, Y)``, or ``None``."""
    if ground is None:
        return None
    try:
        X, Y = float(ground[0]), float(ground[1])
    except (TypeError, ValueError, IndexError):
        return None
    if not (math.isfinite(X) and math.isfinite(Y)):
        return None
    if Y <= 0.0 or Y > max_range_m:
        return None
    return {
        "forward": Y,
        "ground": math.hypot(X, Y),
        "lateral": X,
    }
