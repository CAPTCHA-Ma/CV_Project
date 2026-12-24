from mine import root, two, weights, digest, inventory, read
import os
import json
import sys

os.environ.update(YOLO_CONFIG_DIR=str(two / "settings"), YOLO_OFFLINE="true")
from ultralytics import YOLO
import torch

if __name__ == "__main__":
    inventory()
    assert torch.cuda.is_available()
    out = root / "runs/finetune"
    os.chdir(two)  # local AMP check model
    if sys.argv[1:] == ["resume"]:
        assert not (root / "complete.json").exists()
        YOLO(str(out / "weights/last.pt")).train(resume=True, device=0)
    else:
        assert len(sys.argv) == 1 and not out.exists()
        model = YOLO(str(weights))
        assert model.names == {0: "speed_bump"}
        print("Stage 2", weights, digest(weights))
        model.train(
            data=str(root / "dataset.yaml"),
            project=str(root / "runs"),
            name="finetune",
            epochs=20,
            patience=6,
            imgsz=960,
            batch=8,
            nbs=32,
            device=0,
            workers=2,
            optimizer="AdamW",
            lr0=0.00005,
            lrf=0.05,
            warmup_epochs=2,
            warmup_bias_lr=0.0,
            cos_lr=True,
            seed=42,
            amp=True,
            cache=False,
            mosaic=0.1,
            close_mosaic=5,
            scale=0.25,
            translate=0.05,
            fliplr=0.5,
            hsv_v=0.25,
            plots=True,
            save=True,
            resume=False,
            split="val",
        )
    rows = read(out / "results.csv")
    best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    (root / "complete.json").write_text(
        json.dumps(
            dict(
                epochs=len(rows),
                best=best,
                sha256=digest(out / "weights/best.pt"),
                initial_sha256=digest(weights),
            ),
            indent=2,
        )
    )
    print("STAGE3_COMPLETE")
