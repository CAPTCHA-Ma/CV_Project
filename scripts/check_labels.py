"""检查单类 YOLO 图像、标签配对和归一化坐标，空 TXT 表示负样本。"""

import argparse
import math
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


def pairs(source):
    images = sorted(
        p
        for p in source.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    labels = {p.stem: p for p in source.glob("*.txt")}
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    print("图片 %d，空标签 %d，框 %d" % audit(parser.parse_args().source))
