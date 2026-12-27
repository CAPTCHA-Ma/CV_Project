"""Run Ultralytics single-frame validation and record data, weights, and metrics."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def validate(weights, data, split="val", imgsz=960, batch=8, device=None, workers=0):
    import yaml
    from ultralytics import YOLO

    weights, data = Path(weights).resolve(), Path(data).resolve()
    if not weights.is_file():
        raise FileNotFoundError(weights)
    if not yaml.safe_load(data.read_text(encoding="utf-8")).get(split):
        raise ValueError(f"{data} has no {split} split")
    model = YOLO(str(weights))
    if model.task != "detect" or model.names != {0: "speed_bump"}:
        raise ValueError("Single-class speed_bump detection weights are required")
    result = model.val(
        data=str(data),
        split=split,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=workers,
        project=str(ROOT / "runs/detect"),
        name=f"{weights.stem}_{split}",
        plots=True,
        conf=0.001,
    )
    p, r = float(result.box.mp), float(result.box.mr)
    summary = dict(
        weights=weights.name,
        sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        data=str(data),
        split=split,
        imgsz=imgsz,
        precision=p,
        recall=r,
        f1=2 * p * r / (p + r) if p + r else 0.0,
        mAP50=float(result.box.map50),
        **{"mAP50-95": float(result.box.map)},
    )
    output = Path(result.save_dir) / f"{split}_metrics.json"
    output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(output, summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/best.pt")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=["test", "val"], default="val")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device")
    parser.add_argument("--workers", type=int, default=0)
    validate(**vars(parser.parse_args()))
