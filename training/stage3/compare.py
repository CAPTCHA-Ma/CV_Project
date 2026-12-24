"""Compare fixed checkpoints on the unchanged self-collected validation split."""

from mine import root, two, weights, write, digest, inventory, truth
from pathlib import Path
import os
import json

os.environ.update(YOLO_CONFIG_DIR=str(two / "settings"), YOLO_OFFLINE="true")
from ultralytics import YOLO


def iou(a, b):
    x, y, X, Y = a
    u, v, U, V = b
    overlap = max(0, min(X, U) - max(x, u)) * max(0, min(Y, V) - max(y, v))
    return overlap / ((X - x) * (Y - y) + (U - u) * (V - v) - overlap)


def count(gt, preds):
    left = gt.copy()
    tp = fp = 0
    errors = dict(empty_fp=0, low_overlap=0, partial_overlap=0, duplicate=0)
    for _, x, y, w, h, score in sorted(preds, key=lambda row: -row[-1]):
        if score < 0.25:
            continue
        box = [x - w / 2, y - h / 2, x + w / 2, y + h / 2]
        scores = [iou(box, g) for g in left]
        if scores and max(scores) >= 0.5:
            tp += 1
            left.pop(scores.index(max(scores)))
        else:
            fp += 1
            overlap = max((iou(box, g) for g in gt), default=0)
            kind = (
                "empty_fp"
                if not gt
                else "duplicate"
                if overlap >= 0.5
                else "partial_overlap"
                if overlap >= 0.1
                else "low_overlap"
            )
            errors[kind] += 1
    return tp, fp, len(left), errors


def summary(rows):
    tp, fp, fn = [sum(r[k] for r in rows) for k in ("tp", "fp", "fn")]
    empty = [r for r in rows if r["boxes"] == 0]
    breakdown = {
        k: sum(r[k] for r in rows)
        for k in ("empty_fp", "low_overlap", "partial_overlap", "duplicate")
    }
    assert sum(breakdown.values()) == fp
    return dict(
        images=len(rows),
        tp=tp,
        fp=fp,
        fn=fn,
        breakdown=breakdown,
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
        empty=len(empty),
        alarms=sum(r["fp"] > 0 for r in empty),
    )


def evaluate(stage, pt, items, yaml=root / "dataset.yaml", split="val"):
    m = YOLO(str(pt)).val(
        data=str(yaml),
        split=split,
        imgsz=960,
        batch=8,
        device=0,
        workers=0,
        conf=0.001,
        plots=False,
        save_txt=True,
        save_conf=True,
        project=str(root / "runs"),
        name=stage + "_" + split,
        exist_ok=False,
    )
    out = Path(m.save_dir)
    assert int(m.nt_per_class.sum()) == sum(r["n"] for r in items)
    rows = []
    for r in items:
        f = out / "labels" / r["path"].with_suffix(".txt").name
        pred = (
            [list(map(float, line.split())) for line in f.read_text().splitlines()]
            if f.exists()
            else []
        )
        tp, fp, fn, errors = count(truth(r), pred)
        rows.append(
            dict(
                video=r["group"],
                image=r["path"].name,
                boxes=r["n"],
                tp=tp,
                fp=fp,
                fn=fn,
                **errors,
            )
        )
    write(out / "conf025.csv", rows)
    res = dict(
        stage=stage,
        sha256=digest(pt),
        map50=float(m.box.map50),
        map95=float(m.box.map),
        all=summary(rows),
        videos={
            v: summary([r for r in rows if r["video"] == v])
            for v in sorted({r["video"] for r in rows})
        },
    )
    (out / "summary.json").write_text(json.dumps(res, indent=2))
    return res, rows


if __name__ == "__main__":
    items = [
        r for r in inventory().values() if r["kind"] == "local" and r["split"] == "val"
    ]
    assert [str(r["path"]) for r in items] == (
        root / "val.txt"
    ).read_text().splitlines()
    assert len(items) == 183
    done = json.loads((root / "complete.json").read_text())
    best = root / "runs/finetune/weights/best.pt"
    assert digest(best) == done["sha256"]
    results = [
        evaluate("Stage2", weights, items)[0],
        evaluate("Stage3", best, items)[0],
    ]
    lines = [
        "# 第三阶段验证结果",
        "",
        f"以第二阶段最佳权重为起点，训练 {done['epochs']} 轮。验证集 mAP50–95 最高的轮次为第 {done['best']['epoch']} 轮。训练集含 1211 张图，其中 205 张为空标签。",
        "",
        "沿用自采验证集 183 张图，包含 152 个目标和 77 张空标签图。输入 960，批量 8。固定置信度 0.25，按得分降序在同图内以 IoU ≥ 0.5 一对一匹配。mAP 使用完整置信度曲线。未使用独立测试集。",
        "",
        "|阶段|mAP50|mAP50–95|",
        "|---|---:|---:|",
    ]
    for r in results:
        lines.append(f"|{r['stage']}|{r['map50']:.2%}|{r['map95']:.2%}|")
    lines += [
        "",
        "|视频|阶段|正确|误检|漏检|精确率|召回率|F1|空图误报数/空图数|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for v in ["合计", *results[0]["videos"]]:
        for r in results:
            a = r["all"] if v == "合计" else r["videos"][v]
            alarm = f"{a['alarms']}/{a['empty']}" if a["empty"] else "—"
            p = f"{a['precision']:.2%}" if a["tp"] + a["fp"] else "—"
            recall = f"{a['recall']:.2%}" if a["tp"] + a["fn"] else "—"
            lines.append(
                f"|{v}|{r['stage']}|{a['tp']}|{a['fp']}|{a['fn']}|{p}|{recall}|{a['f1']:.2%}|{alarm}|"
            )
    lines += [
        "",
        "验证集参与早停和权重选择。同一视频的相邻帧相关，结果只反映这四段视频。各阶段同时改变了训练样本和优化参数，无法单独量化困难负样本的贡献。",
    ]
    (root / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("COMPARISON_COMPLETE")
