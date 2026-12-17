"""Intersect the viewing ray of a rectified pixel with the ground plane.

This is an independent implementation of the same mapping as
:mod:`measurement.homography`, used to cross-check it (issue #4 requires
the two methods to agree).  A rectified pixel defines a ray from the camera
centre in the ground frame; intersecting that ray with ``Z = 0`` gives
``(X, Y)``.

The camera centre is ``C = -R.T @ t``.  A rectified pixel ``(u, v)`` maps
to normalized camera coordinates through ``P``, and the direction is rotated
into the ground frame with ``R.T``.

Invalid pixels return ``None``.  A ray with ``d_g[2] >= 0`` points at or
above the horizon and never meets the ground ahead of the camera.
"""

import numpy as np

from calibration.extrinsic_calibration import load_ground
from calibration.undistortion import load_camera
from .validity import finite_pair, is_measurable

DEFAULT_MAX_RANGE_M = 10.0
_EPS = 1e-9


class GroundRayProjector:
    """Intersect viewing rays with the ground plane for one camera pose."""

    def __init__(self, camera, ground, max_range_m=DEFAULT_MAX_RANGE_M):
        if not np.isfinite(max_range_m) or max_range_m <= 0:
            raise ValueError("max_range_m must be finite and positive")
        self.camera = camera
        self.ground = ground
        self.max_range_m = float(max_range_m)
        self.centre = -ground.R.T @ ground.t

    def pixel_to_ground(self, u, v):
        """Return ``(X, Y)`` in metres, or ``None`` when the pixel is invalid."""
        pair = finite_pair(u, v)
        if pair is None:
            return None
        u, v = pair
        if not is_measurable(self.camera, u, v):
            return None

        x = (u - self.camera.P[0, 2]) / self.camera.P[0, 0]
        y = (v - self.camera.P[1, 2]) / self.camera.P[1, 1]
        direction_camera = np.array([x, y, 1.0], dtype=float)
        direction_ground = self.ground.R.T @ direction_camera

        if not np.isfinite(direction_ground).all():
            return None
        if abs(direction_ground[2]) < _EPS:
            return None
        # The camera sits above the ground (centre[2] > 0).  A ray reaches
        # Z = 0 at a positive parameter only when direction_ground[2] < 0.
        if direction_ground[2] >= 0.0:
            return None
        scale = -self.centre[2] / direction_ground[2]
        if not np.isfinite(scale) or scale <= 0.0:
            return None

        point = self.centre + scale * direction_ground
        X, Y = float(point[0]), float(point[1])
        if not (np.isfinite(X) and np.isfinite(Y)):
            return None
        if Y <= 0.0 or Y > self.max_range_m:
            return None
        return X, Y


_DEFAULT_CACHE = {}


def _default_projector(camera=None, ground=None, max_range_m=DEFAULT_MAX_RANGE_M):
    key = (id(camera), id(ground), float(max_range_m))
    if key not in _DEFAULT_CACHE:
        cam = camera if camera is not None else load_camera()
        grd = ground if ground is not None else load_ground()
        _DEFAULT_CACHE[key] = GroundRayProjector(cam, grd, max_range_m)
    return _DEFAULT_CACHE[key]


def pixel_to_ground(u, v, camera=None, ground=None, max_range_m=DEFAULT_MAX_RANGE_M):
    """Module-level wrapper using the repository configuration by default."""
    return _default_projector(camera, ground, max_range_m).pixel_to_ground(u, v)
