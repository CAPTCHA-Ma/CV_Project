"""使用单类数据训练减速带模型，独立测试需显式指定包含 test 的配置。"""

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
    mode.add_argument("--resume", type=Path, help="从同一次训练的 last.pt 继续")
    mode.add_argument("--evaluate", type=Path, help="只评估指定权重")
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="仅训练和验证，适用于无 test 的外部数据",
    )
    args = parser.parse_args()
    checkpoint = (args.resume or args.evaluate or args.weights).resolve()
    if not checkpoint.is_file() or (not args.resume and not args.data.is_file()):
        parser.error("请检查权重文件和数据集配置路径")
    if args.evaluate and args.skip_test:
        parser.error("--evaluate 与 --skip-test 不能同时指定")
    data = args.data.resolve()
    if not args.evaluate:
        from ultralytics import YOLO

        model = YOLO(str(checkpoint))
        if model.task != "detect":
            parser.error("请使用目标检测权重")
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
        print(f"最佳权重 {checkpoint}")
        if args.skip_test:
            return
        del model
    validate(
        checkpoint, data, "test", args.imgsz, args.batch, args.device, args.workers
    )


if __name__ == "__main__":
    main()
