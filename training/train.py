"""用指定的 YOLO26n 权重训练减速带检测器，结束后独立评估 best.pt。"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets/speed_bump/dataset.yaml")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/yolo26n.pt")
    parser.add_argument("--name", default="speed_bump")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0, help="Windows 默认在主进程加载图片")
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path, help="从未完成训练的 last.pt 恢复原训练参数")
    mode.add_argument("--evaluate", type=Path, help="仅在测试集上评估给定的 best.pt")
    parser.add_argument("--skip-test", action="store_true", help="训练完成后暂不评估测试集")
    args = parser.parse_args()
    checkpoint = (args.resume or args.evaluate or args.weights).resolve()
    if not checkpoint.is_file() or not args.data.is_file():
        parser.error(f"请确认权重和数据配置存在：{checkpoint}，{args.data}")
    from ultralytics import YOLO

    model = YOLO(str(checkpoint))
    if model.task != "detect":
        parser.error("请使用目标检测权重")
    common = dict(data=str(args.data.resolve()), device=args.device, imgsz=args.imgsz,
                  batch=args.batch, workers=args.workers, project=str(ROOT / "runs/detect"))
    if not args.evaluate:
        if args.resume:
            model.train(resume=True, device=args.device, workers=args.workers)
        else:
            model.train(**common, name=args.name, epochs=args.epochs, patience=args.patience,
                        seed=args.seed, amp=True, cache=False, optimizer="auto")
        checkpoint = Path(model.trainer.best)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"未生成最佳权重：{checkpoint}")
        print(f"最佳权重：{checkpoint}", flush=True)
        if args.skip_test:
            return
        if args.resume:
            common.update(data=model.trainer.args.data, imgsz=model.trainer.args.imgsz)
        del model
        model = YOLO(str(checkpoint))

    result = model.val(**common, split="test", name=checkpoint.parent.parent.name + "_test",
                       plots=True)
    summary = {"weights": str(checkpoint), "data": str(common["data"]), "split": "test",
               "imgsz": common["imgsz"], "precision": float(result.box.mp),
               "recall": float(result.box.mr), "mAP50": float(result.box.map50),
               "mAP50-95": float(result.box.map)}
    output = Path(result.save_dir) / "test_metrics.json"
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"测试结果：{output}\n{summary}")


if __name__ == "__main__":
    main()
