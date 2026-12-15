"""Fit the shared camera pose from the measured ground-grid observations."""

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from .undistortion import DEFAULT_CAMERA, load_camera

DEFAULT_GROUND = DEFAULT_CAMERA.with_name("ground.yaml")
GROUND_ORIGIN = "camera_center_projected_onto_ground"
GROUND_AXES = ("right", "forward", "up")
CAMERA_AXES = ("right", "down", "forward")
GROUPS = (1, 2, 3, 4, 5)
LEVEL_ROTATION = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])


@dataclass(frozen=True)
class GroundCalibration:
    R: np.ndarray
    t: np.ndarray

    def ground_to_rectified_homography(self, camera):
        """Map ground (X, Y) in metres to rectified pixels, up to homogeneous scale."""
        return camera.P @ np.column_stack((self.R[:, :2], self.t))


def load_ground(path=DEFAULT_GROUND):
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if (config["transform"] != "ground_to_camera" or config["length_unit"] != "m"
            or config["ground_origin"] != GROUND_ORIGIN
            or tuple(config["ground_axes"]) != GROUND_AXES
            or tuple(config["camera_axes"]) != CAMERA_AXES):
        raise ValueError("Unexpected ground-to-camera coordinate convention")
    R = np.asarray(config["R"], dtype=float)
    t = np.asarray(config["t"], dtype=float)
    if (R.shape != (3, 3) or not np.isfinite(R).all()
            or not np.allclose(R.T @ R, np.eye(3), rtol=0, atol=1e-8)
            or not np.isclose(np.linalg.det(R), 1.0, rtol=0, atol=1e-8)):
        raise ValueError("R must be a proper rotation matrix")
    if t.shape != (3,) or not np.isfinite(t).all():
        raise ValueError("t must contain three finite coordinates in metres")
    center = -R.T @ t
    height = float(config["camera_height_m"])
    if not np.isfinite(height) or height <= 0 or not np.allclose(
        center, [0, 0, height], rtol=0, atol=1e-8
    ):
        raise ValueError("R and t must put the camera above the stated ground origin")
    return GroundCalibration(R, t)


def read_positions(path):
    lines = [line for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
             if line.strip()]
    if len(lines) != len(GROUPS):
        raise ValueError(f"Expected {len(GROUPS)} position records, got {len(lines)}")
    positions = {int(g): np.array([float(x), float(y)]) / 100
                 for g, x, y in (line.split() for line in lines)}
    if set(positions) != set(GROUPS) or not np.isfinite(list(positions.values())).all():
        raise ValueError(f"Expected one finite position in cm for each group in {GROUPS}")
    return positions


def _project(H, points):
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ H.T
    return homogeneous[:, :2] / homogeneous[:, 2:]


def _observations(corners, positions, camera, step):
    keys, pixels, ground = [], [], []
    with Path(corners).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["status"] != "measured":
                continue
            group, ix, iy = (int(row[key]) for key in ("group", "ix", "iy"))
            if group not in positions:
                raise ValueError(f"Unknown camera group {group} in ground observations")
            # Grid indices (iy, ix) follow the survey axes. Express each
            # displacement as (right, forward) for the two camera headings:
            # groups 1–2 face survey +x, groups 3–5 face survey +y.
            dx, dy = np.array([iy, ix]) * step - positions[group]
            ground.append((dy, dx) if group <= 2 else (-dx, dy))
            pixels.append((float(row["u_px"]), float(row["v_px"])))
            keys.append((group, ix, iy))
    raw = np.asarray(pixels, dtype=float)
    if not len(raw) or not np.isfinite(raw).all():
        raise ValueError("Expected finite measured raw pixel coordinates")

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-12)
    rect = cv2.undistortPointsIter(raw[:, None], camera.K, camera.D, None, camera.P, criteria)
    rect = rect.reshape(-1, 2)
    inside = np.isfinite(rect).all(axis=1) & ((rect >= 0) & (rect < camera.image_size_wh)).all(axis=1)
    rect = rect[inside]
    if not len(rect):
        raise ValueError("No observations fall inside the rectified image")
    rays = np.column_stack((_project(np.linalg.inv(camera.P), rect), np.ones(len(rect))))
    projected, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), camera.K, camera.D)
    valid = np.linalg.norm(projected.reshape(-1, 2) - raw[inside], axis=1) < 0.01
    rect = rect[valid]
    ground = np.asarray(ground)[inside][valid]
    keys = np.asarray(keys)[inside][valid]
    if set(keys[:, 0]) != set(GROUPS):
        raise ValueError("Expected valid observations in all five ground calibration groups")
    counts = {
        "measured_observations": len(raw),
        "outside_canvas": int((~inside).sum()),
        "failed_reprojection": int((~valid).sum()),
        "observations": len(ground),
        "unique_group_grid_points": len(np.unique(keys, axis=0)),
    }
    return rect, ground, keys, counts


def _fit_pose(rect, xy, keys, camera, height):
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    point_keys = [tuple(key) for key in keys]
    repeats = Counter(point_keys)
    group_counts = Counter(key[0] for key in repeats)
    weights = np.array([1 / (group_counts[key[0]] * repeats[key]) for key in point_keys])
    residual_scale = np.sqrt(weights / weights.mean())[:, None]
    distance = np.linalg.norm(xy, axis=1)

    def unpack(rotation_vector):
        R = Rotation.from_rotvec(rotation_vector).as_matrix() @ LEVEL_ROTATION
        return GroundCalibration(R, -height * R[:, 2])

    def residual(rotation_vector):
        pose = unpack(rotation_vector)
        inverse = np.linalg.inv(pose.ground_to_rectified_homography(camera))
        inverse /= inverse[2, 2]
        estimated = _project(inverse, rect)
        # Give ground distance extra weight alongside the two coordinate errors.
        radial_error = np.linalg.norm(estimated, axis=1) - distance
        return (np.column_stack((estimated - xy, radial_error)) * residual_scale).ravel()

    result = least_squares(residual, np.zeros(3), loss="soft_l1", f_scale=0.05)
    if not result.success:
        raise RuntimeError(result.message)
    return unpack(result.x)


def calibrate(corners, positions, camera, height=0.8633, step=0.601):
    """Fit one rigid pose and evaluate it by holding out each camera position."""
    if not np.isfinite([height, step]).all() or min(height, step) <= 0:
        raise ValueError("Camera height and grid spacing must be finite and positive")
    rect, xy, keys, validation = _observations(corners, read_positions(positions), camera, step)
    pose = _fit_pose(rect, xy, keys, camera, height)
    estimates = np.empty_like(xy)
    for group in GROUPS:
        test = keys[:, 0] == group
        trained = _fit_pose(rect[~test], xy[~test], keys[~test], camera, height)
        inverse = np.linalg.inv(trained.ground_to_rectified_homography(camera))
        estimates[test] = _project(inverse, rect[test])
    distance = np.linalg.norm(xy, axis=1)
    distance_error = np.linalg.norm(estimates, axis=1) - distance
    lateral_error, forward_error = (estimates - xy).T
    errors = {"distance": distance_error, "lateral": lateral_error, "forward": forward_error}
    for name, error in errors.items():
        prefix = f"held_out_group_{name}"
        validation[f"{prefix}_bias_m"] = float(np.mean(error))
        validation[f"{prefix}_mae_m"] = float(np.mean(np.abs(error)))
        validation[f"{prefix}_rmse_m"] = float(np.sqrt(np.mean(error**2)))
    # Bin by reference ground distance, never by the estimated distance.
    bands = []
    for low, high in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 7), (7, None)):
        mask = distance >= low
        if high is not None:
            mask &= distance < high
        if mask.any():
            band = {"min_m": low, "max_exclusive_m": high, "observations": int(mask.sum())}
            for name, error in errors.items():
                band[f"{name}_mae_m"] = float(np.mean(np.abs(error[mask])))
            bands.append(band)
    validation["held_out_group_by_reference_distance"] = bands
    return {
        "transform": "ground_to_camera",
        "length_unit": "m",
        "ground_origin": GROUND_ORIGIN,
        "support_front_center_assumed_at_origin": True,
        "ground_axes": list(GROUND_AXES),
        "camera_axes": list(CAMERA_AXES),
        "camera_height_m": height,
        "R": pose.R.tolist(),
        "t": pose.t.tolist(),
        "validation": validation,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corners", type=Path)
    parser.add_argument("positions", type=Path)
    parser.add_argument("--camera", type=Path, default=DEFAULT_CAMERA)
    parser.add_argument("--height-m", type=float, default=0.8633)
    parser.add_argument("--step-m", type=float, default=0.601)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = calibrate(args.corners, args.positions, load_camera(args.camera), args.height_m, args.step_m)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(result, stream, sort_keys=False)
    print(result["validation"])


if __name__ == "__main__":
    main()
