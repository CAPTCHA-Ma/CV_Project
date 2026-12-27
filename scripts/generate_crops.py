"""Generate 16:9 road-FOV and paired-bump crops. Keep person 0 and speed bump 1 so external dataset splitting can filter them."""

import argparse
import sys
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration.undistortion import read_image, write_image  # noqa: E402


def parse_seq_and_frame(path: Path):
    stem = path.stem
    is_flip = stem.endswith("_flip")
    base = stem[:-5] if is_flip else stem
    if base.isdigit():
        return "numeric", int(base), is_flip
    seq, fstr = base.rsplit("_", 1)
    return seq, int(fstr), is_flip


def read_yolo_rows(txt_path: Path):
    rows = []
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c, x, y, w, h = line.split()
        rows.append((int(c), float(x), float(y), float(w), float(h)))
    return rows


def project_boxes(rows, cx1: float, cy1: float, cw: float, ch: float):
    out = []
    for c, x, y, w, h in rows:
        bx1, by1, bx2, by2 = x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0
        ix1, iy1 = max(bx1, cx1), max(by1, cy1)
        ix2, iy2 = min(bx2, cx1 + cw), min(by2, cy1 + ch)
        iw, ih = ix2 - ix1, iy2 - iy1
        if iw <= 0.0 or ih <= 0.0:
            continue
        if c == 1 and (iw / w < 0.88 or ih / h < 0.75):
            return None
        if c == 0 and (iw * ih) / (w * h) < 0.55:
            return None
        nx = float(np.clip(((ix1 + ix2) / 2.0 - cx1) / cw, 1e-6, 1.0 - 1e-6))
        ny = float(np.clip(((iy1 + iy2) / 2.0 - cy1) / ch, 1e-6, 1.0 - 1e-6))
        nw = float(np.clip(iw / cw, 1e-6, 1.0))
        nh = float(np.clip(ih / ch, 1e-6, 1.0))
        out.append((c, nx, ny, nw, nh))
    return out if out else None


def save_crop(
    output,
    im,
    W_im: int,
    H_im: int,
    cx1: float,
    cy1: float,
    cw: float,
    ch: float,
    rows,
    out_stem: str,
):
    x1_px = max(0, min(W_im - 2, int(round(cx1 * W_im))))
    x2_px = max(x1_px + 2, min(W_im, int(round((cx1 + cw) * W_im))))
    y1_px = max(0, min(H_im - 2, int(round(cy1 * H_im))))
    y2_px = max(y1_px + 2, min(H_im, int(round((cy1 + ch) * H_im))))

    # Project using exact pixel bounds so annotations match the saved JPEG sub-pixel accurately
    cx1_ex = x1_px / W_im
    cy1_ex = y1_px / H_im
    cw_ex = (x2_px - x1_px) / W_im
    ch_ex = (y2_px - y1_px) / H_im
    proj = project_boxes(rows, cx1_ex, cy1_ex, cw_ex, ch_ex)
    if proj is None:
        return None

    crop_im = im[y1_px:y2_px, x1_px:x2_px]
    jpg_path = output / f"{out_stem}.jpg"
    txt_path = output / f"{out_stem}.txt"
    write_image(jpg_path, crop_im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    txt_content = "".join(
        f"{c} {nx:.6f} {ny:.6f} {nw:.6f} {nh:.6f}\n" for c, nx, ny, nw, nh in proj
    )
    txt_path.write_text(txt_content, encoding="ascii")
    return jpg_path, proj


def generate(source, output):
    if not any(source.glob("*.jpg")):
        raise ValueError(source)
    output.mkdir(parents=True, exist_ok=False)
    seq_frames = defaultdict(lambda: defaultdict(list))
    for p in sorted(source.glob("*.jpg")):
        seq, fnum, _ = parse_seq_and_frame(p)
        seq_frames[seq][fnum].append(p)

    train_orig = []
    for seq, fmap in sorted(seq_frames.items()):
        fnums = sorted(fmap.keys())
        n = len(fnums)
        cut = int(n * 0.85)
        for fn in fnums[:cut]:
            train_orig.extend(sorted(fmap[fn]))
    rng = np.random.default_rng(42)
    made = 0
    for p in train_orig:
        rows = read_yolo_rows(p.with_suffix(".txt"))

        seq, _, is_flip = parse_seq_and_frame(p)
        if seq == "numeric":
            continue

        im = read_image(p)
        H_im, W_im = im.shape[:2]

        # Crop A: Standard 16:9 borderless FOV crop (non-flip only)
        if not is_flip:
            cw = 0.74
            ch = cw * (W_im / H_im) * (9.0 / 16.0)
            cx1, cy1 = 0.13, 0.23
            res = save_crop(
                output, im, W_im, H_im, cx1, cy1, cw, ch, rows, f"{p.stem}_fov169"
            )
            if res is not None:
                made += 1

        # Crop B: 2-Speedbump Zoomed 16:9 Crops (both orig and _flip)
        sbs = [(x, y, w, h) for c, x, y, w, h in rows if c == 1]
        if len(sbs) == 2:
            sbs.sort(key=lambda t: t[0])
            (x1, y1, w1, h1), (x2, y2, w2, h2) = sbs
            lx, rx = x1 - w1 / 2.0, x2 + w2 / 2.0
            span = rx - lx
            if abs(y1 - y2) < 0.05 and 0.20 <= span <= 0.70:
                pair_mid = (lx + rx) / 2.0
                pair_y_mid = (y1 + y2) / 2.0
                span_ranges = [(0.62, 0.76), (0.76, 0.90)]
                for k, (s_lo, s_hi) in enumerate(span_ranges):
                    target_span = float(rng.uniform(s_lo, s_hi))
                    cw = float(np.clip(span / target_span, 0.36, 0.76))
                    ch = cw * (W_im / H_im) * (9.0 / 16.0)
                    max_jit = max(0.0, (cw - span) / 2.0 - 0.02)
                    cx1 = float(
                        np.clip(
                            pair_mid - cw / 2.0 + rng.uniform(-max_jit, max_jit),
                            0.05,
                            0.95 - cw,
                        )
                    )
                    target_cy = float(rng.uniform(0.43, 0.57))
                    cy1 = float(np.clip(pair_y_mid - target_cy * ch, 0.14, 0.86 - ch))

                    res = save_crop(
                        output,
                        im,
                        W_im,
                        H_im,
                        cx1,
                        cy1,
                        cw,
                        ch,
                        rows,
                        f"{p.stem}_pair{k}",
                    )
                    if res is None:
                        # Check if a person overlapping horizontally was clipped at the top
                        top_clipped_persons = [
                            py - ph / 2.0
                            for c, px, py, pw, ph in rows
                            if c == 0
                            and min(px + pw / 2.0, cx1 + cw) > max(px - pw / 2.0, cx1)
                            and (py - ph / 2.0) < cy1 < (py + ph / 2.0)
                        ]
                        if top_clipped_persons:
                            cy1_retry = max(0.0, min(top_clipped_persons) - 0.01)
                            if (cy1_retry + 0.30 * ch) <= pair_y_mid <= (
                                cy1_retry + 0.78 * ch
                            ) and (cy1_retry + ch) <= 1.0:
                                res = save_crop(
                                    output,
                                    im,
                                    W_im,
                                    H_im,
                                    cx1,
                                    cy1_retry,
                                    cw,
                                    ch,
                                    rows,
                                    f"{p.stem}_pair{k}",
                                )
                    if res is not None:
                        made += 1

    print("Generated crops:", made)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    generate(**vars(parser.parse_args()))
