"""Calibrate a five-coefficient pinhole camera from chessboard photos."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from .undistortion import DISTORTION_ORDER, read_image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DEFAULT_ALPHA = 0.5


def calibrate(photo_dir, pattern=(9, 6), square_size_mm=25.0, alpha=DEFAULT_ALPHA):
    """Return a camera configuration and the RMS error for each accepted image."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    if min(pattern) < 3 or not np.isfinite(square_size_mm) or square_size_mm <= 0:
        raise ValueError("Provide at least 3 × 3 inner corners and a positive square size")
    board = np.zeros((pattern[0] * pattern[1], 3), dtype=np.float32)
    board[:, :2] = np.mgrid[:pattern[0], :pattern[1]].T.reshape(-1, 2)
    board *= square_size_mm

    image_size = None
    names, observations, skipped = [], [], []
    for path in sorted(Path(photo_dir).iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        gray = read_image(path, cv2.IMREAD_GRAYSCALE)
        if image_size is None:
            image_size = gray.shape[::-1]
        elif gray.shape[::-1] != image_size:
            raise ValueError(f"Image size differs from {image_size}: {path}")
        found, corners = cv2.findChessboardCornersSB(gray, pattern)
        if not found:
            skipped.append(path.name)
            continue
        names.append(path.name)
        observations.append(corners)

    if len(observations) < 3:
        raise ValueError(f"Need at least three chessboard views, found {len(observations)}")
    rms, K, D, _, _, intrinsic_std, _, per_view = cv2.calibrateCameraExtended(
        [board] * len(observations), observations, image_size, None, None
    )
    P, _ = cv2.getOptimalNewCameraMatrix(K, D, image_size, alpha, image_size)
    return {
        "model": "opencv_pinhole",
        "image_size_wh": list(image_size),
        "K": K.tolist(),
        "distortion_order": list(DISTORTION_ORDER),
        "D": D.ravel().tolist(),
        "rectification": {"P": P.tolist(), "alpha": alpha, "crop": False},
        "principal_point_std_px": intrinsic_std.ravel()[2:4].tolist(),
        "chessboard": {"inner_corners_cols_rows": list(pattern), "square_size_mm": square_size_mm},
        "rms_px": float(rms),
        "per_view_rms_px": dict(zip(names, per_view.ravel().tolist())),
        "skipped_files": skipped,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path)
    parser.add_argument("--pattern", nargs=2, type=int, default=(9, 6), metavar=("COLS", "ROWS"))
    parser.add_argument("--square-mm", type=float, default=25.0)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA,
                        help="Rectification field of view, 0 to 1 (default: %(default)s)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = calibrate(args.photos, tuple(args.pattern), args.square_mm, args.alpha)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(result, stream, sort_keys=False)
    print(f"{len(result['per_view_rms_px'])} views, RMS {result['rms_px']:.4f} px, "
          f"{len(result['skipped_files'])} skipped")


if __name__ == "__main__":
    main()
