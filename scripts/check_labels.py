"""检查单类 YOLO 图像、标签配对和归一化坐标，空 TXT 表示负样本。"""

import argparse
import math
import hashlib
import yaml
from pathlib import Path
from PIL import Image


def check_label(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    boxes = set()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5 or fields[0] != "0":
            raise ValueError(f"{path}:{number} 需要类别 0 和四个坐标")
        x, y, w, h = map(float, fields[1:])
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y, w, h)) or (
            min(w, h) <= 0
            or min(x - w / 2, y - h / 2, 1 - x - w / 2, 1 - y - h / 2) < -1e-5
        ):
            raise ValueError(f"{path}:{number} 标注框无效或越界")
        if (x, y, w, h) in boxes:
            raise ValueError(f"{path}:{number} 标注框重复")
        boxes.add((x, y, w, h))
    return len(boxes)


def pairs(source, labels_dir=None):
    images = sorted(
        p
        for p in source.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    labels = {p.stem: p for p in (labels_dir or source).glob("*.txt")}
    stems = {p.stem for p in images}
    if not images or len(stems) != len(images) or stems != labels.keys():
        raise ValueError(
            f"请检查图片与同名 TXT 是否一一对应：{sorted(stems ^ labels.keys())[:5]}"
        )
    for image in images:
        yield image, labels[image.stem]


def audit(source):
    counts = []
    for image, label in pairs(source):
        with Image.open(image) as im:
            im.load()
        counts.append(check_label(label))
    return len(counts), counts.count(0), sum(counts)


def audit_dataset(root):
    """按划分、文件名、图像及标签内容生成可跨目录复核的数据版本指纹。"""
    config = yaml.safe_load((root / "dataset.yaml").read_text(encoding="utf-8"))
    splits = ["train", "val"] + (["test"] if config.get("test") else [])
    version = hashlib.sha256()
    summary = {}
    for split in splits:
        counts = []
        for image, label in pairs(root / "images" / split, root / "labels" / split):
            counts.append(check_label(label))
            version.update(f"{split}/{image.name}\n".encode())
            version.update(hashlib.sha256(image.read_bytes()).digest())
            text = label.read_text(encoding="utf-8-sig").strip()
            version.update(hashlib.sha256(text.encode()).digest())
        summary[split] = (len(counts), counts.count(0), sum(counts))
    return summary, version.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--dataset", action="store_true", help="核对构建后的标准 images/labels 目录"
    )
    args = parser.parse_args()
    if args.dataset:
        summary, version = audit_dataset(args.source)
        for split, values in summary.items():
            print(split, "图片 %d，空标签 %d，框 %d" % values)
        print("SHA256", version)
    else:
        print("图片 %d，空标签 %d，框 %d" % audit(args.source))
