"""Train the speed-bump model on single-class data; independent testing requires an explicit config containing test."""

import argparse
from pathlib import Path

if __package__:
    from .validate import validate
else:
    from validate import validate

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=ROOT / "datasets/speed_bump/dataset.yaml"
    )
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/yolo26n.pt")
    parser.add_argument("--name", default="speed_bump")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path, help="Resume from last.pt of the same training run")
    mode.add_argument("--evaluate", type=Path, help="Only evaluate the given weights")
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Train and validate only; for external data without test",
    )
    args = parser.parse_args()
    checkpoint = (args.resume or args.evaluate or args.weights).resolve()
    if not checkpoint.is_file() or (not args.resume and not args.data.is_file()):
        parser.error("Check the weights file and dataset config path")
    if args.evaluate and args.skip_test:
        parser.error("--evaluate and --skip-test cannot be used together")
    data = args.data.resolve()
    if not args.evaluate:
        from ultralytics import YOLO

        model = YOLO(str(checkpoint))
        if model.task != "detect":
            parser.error("Please use object-detection weights")
        if args.resume:
            model.train(resume=True, device=args.device, workers=args.workers)
            data = Path(model.trainer.args.data)
        else:
            model.train(
                data=str(data),
                project=str(ROOT / "runs/detect"),
                name=args.name,
                epochs=args.epochs,
                patience=args.patience,
                batch=args.batch,
                imgsz=args.imgsz,
                workers=args.workers,
                device=args.device,
                seed=args.seed,
                amp=True,
                cache=False,
                optimizer="AdamW",
                lr0=0.001,
                mosaic=0.5,
                close_mosaic=15,
            )
        checkpoint = Path(model.trainer.best)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        print(f"Best weights: {checkpoint}")
        if args.skip_test:
            return
        del model
    validate(
        checkpoint, data, "test", args.imgsz, args.batch, args.device, args.workers
    )


if __name__ == "__main__":
    main()
