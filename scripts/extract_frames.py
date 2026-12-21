"""从稳像视频中筛选减速带待标注图片。先 scan，再 extract。"""

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
YOLO = ROOT / "weights" / "yolov4"
DEFAULT_INPUT = ROOT / "data" / "stabilized"
DEFAULT_OUTPUT = ROOT / "data" / "candidates"
VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


def videos(source):
    if source.is_dir():
        files = sorted(p for p in source.rglob("*")
                       if p.is_file() and p.suffix.lower() in VIDEO_TYPES)
    else:
        files = [source] if source.is_file() and source.suffix.lower() in VIDEO_TYPES else []
    if not files:
        raise ValueError(f"没有找到视频：{source}")
    return files


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError(f"视频无法打开或帧率无效：{path}")
    return cap, fps


def scan(args):
    paths = videos(args.input)
    if args.scan.exists():
        raise FileExistsError(f"已有扫描记录，请用 --scan 指定新路径：{args.scan}")
    # OpenCV 的 Darknet Region 层已将 objectness 计入各类别分数。
    net = cv2.dnn.readNetFromDarknet(str(args.cfg), str(args.weights))
    layers = net.getUnconnectedOutLayersNames()
    args.scan.parent.mkdir(parents=True, exist_ok=True)
    partial = args.scan.with_name(args.scan.name + ".partial")
    with partial.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["video", "frame", "fps", "score"])
        for i, path in enumerate(paths, 1):
            cap, fps = open_video(path)
            step = max(1, round(fps / args.scan_fps))
            count = hits = 0
            try:
                while cap.grab():
                    idx = count
                    count += 1
                    if idx % step:
                        continue
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise OSError(f"解码失败：{path} 第 {idx} 帧")
                    blob = cv2.dnn.blobFromImage(frame, 1 / 255, (512, 288), swapRB=True)
                    net.setInput(blob)
                    heads = net.forward(layers)
                    if args.class_id >= heads[0].shape[-1] - 5:
                        raise ValueError("类别编号超出模型范围")
                    score = max(float(h[:, 5 + args.class_id].max()) for h in heads)
                    writer.writerow([path.resolve(), idx, fps, f"{score:.6f}"])
                    hits += score >= 0.5
                if not count or count < cap.get(cv2.CAP_PROP_FRAME_COUNT) - 1:
                    raise OSError(f"视频未完整解码：{path}，读取 {count} 帧")
                file.flush()
                print(f"[{i}/{len(paths)}] {path.name}  帧数 {count}  分数达到 0.5 的采样点 {hits}", flush=True)
            finally:
                cap.release()
    partial.rename(args.scan)


def road_patch(frame):
    # 只在道路区域评价清晰度和重复度，保存时仍使用全幅图像。
    road = frame[frame.shape[0] * 2 // 5:]
    small = cv2.resize(road, (480, 162), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def ssim(a, b):
    """灰度局部 SSIM，使用 7x7 均值窗口，像素范围 0..255。"""
    x, y = a.astype(np.float32), b.astype(np.float32)

    def mean(z):
        return cv2.blur(z, (7, 7))

    mx, my = mean(x), mean(y)
    cov = mean(x * y) - mx * my
    var_sum = mean(x * x + y * y) - mx * mx - my * my
    luminance = (2 * mx * my + 6.5025) / (mx * mx + my * my + 6.5025)
    return float((luminance * (2 * cov + 58.5225) / (var_sum + 58.5225)).mean())


def best_frames(cap, fps, hits, args):
    """按时间窗口选最清晰帧。重叠的检测区间只解码、输出一次。"""
    before, after = round(args.before * fps), round(args.after * fps)
    rate = min(fps, args.fps)
    pos = idx = 0
    best = None
    while pos < len(hits) and cap.grab():
        while pos < len(hits) and hits[pos][0] + after < idx:
            pos += 1
        if pos == len(hits):
            break
        if idx >= hits[pos][0] - before:
            ok, frame = cap.retrieve()
            if not ok:
                raise OSError(f"第 {idx} 帧解码失败")
            patch = road_patch(frame)
            sharp = cv2.Laplacian(patch, cv2.CV_32F).var()
            window = int(idx * rate / fps)
            if best is not None and best[0] != window:
                yield best[1:]
                best = None
            if best is None or sharp > best[1]:
                best = (window, sharp, idx, frame, patch)
        idx += 1
    if hits and idx <= hits[-1][0]:
        raise OSError("视频短于扫描记录，请检查输入是否已改变")
    if best is not None:
        yield best[1:]


def extract(args):
    groups = {}
    with args.scan.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            path = Path(row["video"])
            fps, hits = groups.setdefault(path, (float(row["fps"]), []))
            score = float(row["score"])
            if score >= args.conf:
                hits.append((int(row["frame"]), score))
    if not groups:
        raise ValueError("扫描记录为空")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(f"输出目录非空，请指定新的 -o 目录：{args.output}")
    images = args.output / "images"
    images.mkdir(parents=True)
    total = 0
    with (args.output / "frames.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "video", "frame", "seconds", "sharpness",
                         "ssim_previous", "nearby_hit_frame", "nearby_hit_score"])
        for i, (path, (source_fps, hits)) in enumerate(groups.items(), 1):
            cap, fps = open_video(path)
            saved = 0
            previous = None
            try:
                if not math.isclose(fps, source_fps):
                    raise ValueError(f"视频帧率已改变，请重新扫描：{path}")
                for sharp, idx, frame, patch in best_frames(cap, fps, hits, args):
                    similarity = ssim(previous, patch) if previous is not None else None
                    if similarity is not None and similarity >= args.ssim:
                        continue
                    name = f"v{i:03d}_{path.stem.replace(' ', '_')}_f{idx:07d}.jpg"
                    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 96])
                    if not ok:
                        raise OSError(f"图片编码失败：{name}")
                    data.tofile(images / name)
                    hit, score = min(hits, key=lambda h: abs(h[0] - idx))
                    writer.writerow([name, path, idx, round(idx / fps, 4), round(float(sharp), 3),
                                     "" if similarity is None else round(similarity, 5), hit, score])
                    saved += 1
                    previous = patch
            finally:
                cap.release()
            file.flush()
            total += saved
            print(f"[{i}/{len(groups)}] {path.name}  {saved} 张", flush=True)
    print(f"共导出 {total} 张候选帧：{images}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    locate = sub.add_parser("scan", help="稀疏运行 YOLOv4，缓存每个采样点的减速带分数")
    locate.add_argument("input", type=Path, nargs="?", default=DEFAULT_INPUT,
                        help="单个视频或目录，默认 data/stabilized")
    locate.add_argument("--cfg", type=Path, default=YOLO / "detector.cfg")
    locate.add_argument("--weights", type=Path,
                        default=YOLO / "detector.weights")
    locate.add_argument("--class-id", type=int, default=1, help="扫描模型中的减速带类别编号，默认 1")
    locate.add_argument("--scan-fps", type=float, default=2, help="每秒检测次数，默认 2")
    export = sub.add_parser("extract", help="读取扫描记录并导出待标注图片")
    for command in (locate, export):
        command.add_argument("--scan", type=Path, default=DEFAULT_OUTPUT / "scan.csv",
                             help="扫描记录路径，默认 data/candidates/scan.csv")
    export.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT / "selected")
    export.add_argument("--fps", type=float, default=6, help="每秒选帧窗口数，默认 6")
    export.add_argument("--conf", type=float, default=0.5, help="触发抽帧的检测分数，默认 0.5")
    export.add_argument("--before", type=float, default=0.5, help="向前扩展秒数，默认 0.5")
    export.add_argument("--after", type=float, default=0.25, help="向后扩展秒数，默认 0.25")
    export.add_argument("--ssim", type=float, default=0.96, help="去重相似度阈值，默认 0.96")
    args = parser.parse_args()
    try:
        if args.action == "scan":
            if args.class_id < 0 or not 0 < args.scan_fps < math.inf:
                parser.error("类别编号必须非负，扫描频率必须为正数")
            scan(args)
        else:
            if not 0 < args.fps < math.inf or not all(
                    0 <= v < math.inf for v in (args.before, args.after)):
                parser.error("抽帧频率必须为正数，扩展秒数必须非负")
            if not (0 < args.conf <= 1 and 0 < args.ssim <= 1):
                parser.error("conf 和 ssim 必须在 (0, 1] 内")
            extract(args)
    except (OSError, ValueError, KeyError, cv2.error) as exc:
        parser.exit(1, f"错误：{exc}\n")


if __name__ == "__main__":
    main()
