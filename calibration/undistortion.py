"""Load the project camera model and rectify full-resolution frames."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import yaml

DEFAULT_CAMERA = Path(__file__).resolve().parents[1] / "configs" / "camera.yaml"
DISTORTION_ORDER = ("k1", "k2", "p1", "p2", "k3")


@dataclass(frozen=True)
class CameraCalibration:
    image_size_wh: tuple[int, int]
    K: np.ndarray
    D: np.ndarray
    P: np.ndarray


def load_camera(path=DEFAULT_CAMERA):
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    size = tuple(config["image_size_wh"])
    K = np.asarray(config["K"], dtype=float)
    D = np.asarray(config["D"], dtype=float)
    P = np.asarray(config["rectification"]["P"], dtype=float)
    if len(size) != 2 or any(type(n) is not int or n <= 0 for n in size):
        raise ValueError("image_size_wh must contain positive integer width and height")
    if config["model"] != "opencv_pinhole" or tuple(config["distortion_order"]) != DISTORTION_ORDER:
        raise ValueError("Expected the OpenCV five-coefficient pinhole model")
    if D.shape != (5,) or not np.isfinite(D).all():
        raise ValueError("D must contain five finite coefficients")
    for matrix in (K, P):
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or not np.array_equal(matrix[2], [0, 0, 1])
                or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
                or matrix[0, 1] != 0 or matrix[1, 0] != 0):
            raise ValueError("K and P must be valid OpenCV pinhole camera matrices")
    return CameraCalibration(size, K, D, P)


class Undistorter:
    """Reuse remap tables for a stream using one camera configuration."""

    def __init__(self, path=DEFAULT_CAMERA):
        self.camera = load_camera(path)
        camera = self.camera
        self._maps = cv2.initUndistortRectifyMap(
            camera.K, camera.D, None, camera.P, camera.image_size_wh, cv2.CV_16SC2
        )

    def undistort(self, frame):
        if frame is None or frame.shape[:2] != self.camera.image_size_wh[::-1]:
            raise ValueError(f"Expected a frame at (width, height) {self.camera.image_size_wh}")
        return cv2.remap(frame, *self._maps, cv2.INTER_LINEAR)


@lru_cache(maxsize=1)
def _default_undistorter():
    return Undistorter()


def undistort(frame):
    """Rectify a raw frame with configs/camera.yaml, preserving its size."""
    return _default_undistorter().undistort(frame)


def read_image(path, flags=cv2.IMREAD_COLOR):
    """Decode through NumPy to support non-ASCII paths on Windows."""
    data = np.fromfile(Path(path), dtype=np.uint8)
    frame = cv2.imdecode(data, flags) if data.size else None
    if frame is None:
        raise ValueError(f"Cannot decode image: {path}")
    return frame


def write_image(path, frame, params=()):
    """Encode before writing so Windows paths need not be representable in ANSI."""
    path = Path(path)
    success, data = cv2.imencode(path.suffix, frame, list(params))
    if not success:
        raise ValueError(f"Cannot encode image: {path}")
    data.tofile(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--camera", type=Path, default=DEFAULT_CAMERA)
    args = parser.parse_args()
    frame = Undistorter(args.camera).undistort(read_image(args.image))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_image(args.output, frame)


if __name__ == "__main__":
    main()
