"""用 YOLOv4 批量预标注减速带，输出供 YOLO Label 审查的图片与同名 TXT。"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "weights" / "yolov4"
FORMATS = {".jpg", ".jpeg", ".png", ".bmp"}


def collect(source, output):
    if not source.is_dir():
        raise ValueError(f"找不到输入目录：{source}")
    if output == source or source.is_relative_to(output):
        raise ValueError("输出目录不能是输入目录或其上级目录")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"输出目录非空，请指定新目录，避免覆盖已审查的标注：{output}")

    images = []
    stems = {}
    for path in sorted(source.rglob("*")):
        if path.is_relative_to(output) or path.suffix.lower() not in FORMATS or not path.is_file():
            continue
        # 部分标注工具在第一个点截断文件名。统一输出到一个目录并记录原路径。
        stem = path.stem.replace(".", "_")
        key = stem.casefold()
        if key in stems:
            raise ValueError(f"输出标签重名，请分开处理或重命名：{stems[key]} 和 {path}")
        stems[key] = path
        images.append((path, stem + path.suffix.lower()))
    if not images:
        raise ValueError("输入目录下没有 JPG、JPEG、PNG 或 BMP 图片")
    return images


def predict(images, model, threshold, tmp, *, cfg=None, weights=None, names=None):
    exe = model / "darknet.exe"
    cfg = cfg.resolve() if cfg else model / "detector.cfg"
    weights = weights.resolve() if weights else model / "detector.weights"
    names = names.resolve() if names else model / "obj.names"
    for path in (exe, cfg, weights, names):
        if not path.is_file():
            raise FileNotFoundError(f"缺少模型文件：{path}")
    if names.read_text(encoding="utf-8-sig").splitlines() != ["person", "speedbump"]:
        raise ValueError("预标注模型的类别应依次为 person、speedbump，请核对 obj.names")

    # Darknet 会写 predictions.jpg。隔离工作目录，同时用短文件名兼容中文路径。
    shutil.copytree(model / "data/labels", tmp / "data/labels")
    shutil.copyfile(names, tmp / "obj.names")
    (tmp / "obj.data").write_text("classes = 2\nnames = obj.names\n", encoding="ascii")
    aliases = []
    for i, (path, _) in enumerate(images):
        alias = f"{i:07d}{path.suffix.lower()}"
        try:
            os.link(path, tmp / alias)
        except OSError:  # 跨磁盘时不能建立硬链接
            shutil.copyfile(path, tmp / alias)
        aliases.append(alias)

    cmd = [exe, "detector", "test", "obj.data", cfg, weights,
           "-dont_show", "-thresh", str(threshold), "-out", "boxes.json"]
    print(f"正在对 {len(images)} 张图片运行 YOLOv4…", flush=True)
    result = subprocess.run(cmd, cwd=tmp, input=("\n".join(aliases) + "\n").encode("ascii"),
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    errors = result.stderr.decode(errors="replace")
    if result.returncode or "Cannot load image" in errors or not (tmp / "boxes.json").is_file():
        raise RuntimeError(f"Darknet 推理失败（退出码 {result.returncode}）：{errors[-1200:]}")
    records = json.loads((tmp / "boxes.json").read_text(encoding="utf-8"))
    if len(records) != len(images):
        raise ValueError(f"模型返回 {len(records)} 条结果，预期 {len(images)} 条")
    for record, alias in zip(records, aliases):
        if record["filename"] != alias:
            raise ValueError(f"图片与推理结果顺序不符：{alias}")
    return records


def annotation(obj, threshold):
    # 预标注模型的类别 0 为行人，1 为减速带。单类输出将减速带映射为 0。
    if obj["class_id"] != 1 or obj["confidence"] < threshold:
        return None
    box = obj["relative_coordinates"]
    x, y, w, h = (float(box[k]) for k in ("center_x", "center_y", "width", "height"))
    if not all(math.isfinite(v) for v in (x, y, w, h, obj["confidence"])):
        raise ValueError("检测结果含非有限数值")
    left, right = max(0, x - w / 2), min(1, x + w / 2)
    top, bottom = max(0, y - h / 2), min(1, y + h / 2)
    if right <= left or bottom <= top:
        return None
    values = ((left + right) / 2, (top + bottom) / 2, right - left, bottom - top)
    return "0 " + " ".join(f"{v:.8f}" for v in values)


def export(images, records, output, threshold):
    folder = output / "images"
    folder.mkdir(parents=True)
    (output / "classes.txt").write_text("speed_bump\n", encoding="ascii")
    total = empty = 0
    with (output / "review.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "source", "boxes", "min_confidence"])
        for (source, name), record in zip(images, records, strict=True):
            boxes = {}
            for obj in record["objects"]:
                line = annotation(obj, threshold)
                if line:
                    boxes[line] = max(boxes.get(line, 0), obj["confidence"])
            target = folder / name
            shutil.copyfile(source, target)
            target.with_suffix(".txt").write_text("".join(line + "\n" for line in boxes),
                                                  encoding="ascii")
            writer.writerow([name, source, len(boxes), min(boxes.values(), default="")])
            total += len(boxes)
            empty += not boxes
    print(f"共 {len(images)} 张图片，{total} 个减速带框，{empty} 张空标注。输出目录：{output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="输入图片目录，包含子目录")
    parser.add_argument("-o", "--output", required=True, type=Path, help="新目录或空目录")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值，默认 0.25")
    parser.add_argument("--model-dir", type=Path, default=MODEL, help="YOLOv4 模型目录，默认 weights/yolov4")
    parser.add_argument("--cfg", type=Path, help="模型配置，默认取模型目录中的 detector.cfg")
    parser.add_argument("--weights", type=Path, help="预标注权重，默认取模型目录中的 detector.weights")
    parser.add_argument("--names", type=Path, help="类别文件，默认取模型目录中的 obj.names")
    args = parser.parse_args()
    if not 0 < args.conf <= 1:
        parser.error("--conf 必须在 (0, 1] 内")
    output = args.output.resolve()
    try:
        images = collect(args.input.resolve(), output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as work:
            records = predict(images, args.model_dir.resolve(), args.conf, Path(work),
                              cfg=args.cfg, weights=args.weights, names=args.names)
        export(images, records, output, args.conf)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(1, f"预标注失败：{exc}\n")


if __name__ == "__main__":
    main()
