"""Map rectified image pixels to ground coordinates by inverse homography.

The ground plane is ``Z = 0`` in the ground frame, so a ground point
``(X, Y)`` projects to rectified pixel ``(u, v)`` through

    H = P @ [R[:, 0], R[:, 1], t]

and the inverse mapping recovers ``(X, Y)``.  See ``docs/calibration.md``
for the coordinate conventions and ``docs/interface.md`` for the contract.

Invalid pixels return ``None`` rather than an extrapolated distance.  The
inverse mapping is defined for every pixel, including pixels with no image
data, so validity has to be checked explicitly (see :mod:`measurement.validity`).
"""

import numpy as np

from calibration.extrinsic_calibration import load_ground
from calibration.undistortion import load_camera
from .validity import finite_pair, is_measurable

DEFAULT_MAX_RANGE_M = 10.0
_EPS = 1e-9


class GroundProjector:
    """Convert rectified pixels to ground coordinates for one camera pose."""

    def __init__(self, camera, ground, max_range_m=DEFAULT_MAX_RANGE_M):
        if not np.isfinite(max_range_m) or max_range_m <= 0:
            raise ValueError("max_range_m must be finite and positive")
        self.camera = camera
        self.ground = ground
        self.max_range_m = float(max_range_m)
        self.H = ground.ground_to_rectified_homography(camera)
        self._H_inv = np.linalg.inv(self.H)

    def pixel_to_ground(self, u, v):
        """Return ``(X, Y)`` in metres, or ``None`` when the pixel is invalid."""
        pair = finite_pair(u, v)
        if pair is None:
            return None
        u, v = pair
        if not is_measurable(self.camera, u, v):
            return None

        homogeneous = self._H_inv @ np.array([u, v, 1.0], dtype=float)
        denominator = homogeneous[2]
        if not np.isfinite(denominator) or abs(denominator) < _EPS:
            return None
        X = homogeneous[0] / denominator
        Y = homogeneous[1] / denominator
        if not (np.isfinite(X) and np.isfinite(Y)):
            return None
        if Y <= 0.0 or Y > self.max_range_m:
            return None
        return float(X), float(Y)


_DEFAULT_CACHE = {}


def _default_projector(camera=None, ground=None, max_range_m=DEFAULT_MAX_RANGE_M):
    key = (id(camera), id(ground), float(max_range_m))
    if key not in _DEFAULT_CACHE:
        cam = camera if camera is not None else load_camera()
        grd = ground if ground is not None else load_ground()
        _DEFAULT_CACHE[key] = GroundProjector(cam, grd, max_range_m)
    return _DEFAULT_CACHE[key]


def pixel_to_ground(u, v, camera=None, ground=None, max_range_m=DEFAULT_MAX_RANGE_M):
    """Module-level wrapper using the repository configuration by default."""
    return _default_projector(camera, ground, max_range_m).pixel_to_ground(u, v)
