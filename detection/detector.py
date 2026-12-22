"""单类减速带检测。输入为已去畸变的 BGR 图像，输出为输入画布上的 xyxy。"""

from collections import deque
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import yaml

from .association import Association

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "weights/best.pt"


class Detector:
    """单个视频流复用一个模型。跨视频或跳帧时调用 reset()。"""

    def __init__(
        self,
        weights=DEFAULT_WEIGHTS,
        *,
        imgsz=960,
        conf=0.25,
        device=None,
        temporal=False,
        low=0.10,
        max_gap=3,
        model=None,
    ):
        if not (0 < conf <= 1 and 0 < low <= 1 and (not temporal or low <= conf)):
            raise ValueError("检测阈值须在 (0,1] 内，多帧模式要求 low <= conf")
        if (
            not isinstance(imgsz, int)
            or imgsz <= 0
            or not isinstance(max_gap, int)
            or max_gap < 1
        ):
            raise ValueError("imgsz 和 max_gap 必须为正整数")
        if model is None:
            weights = Path(weights).resolve()
            if not weights.is_file():
                raise FileNotFoundError(f"请提供单类检测权重 {weights}")
            # Ultralytics 导入会全局禁用 OpenCV 并行，保留调用方的稳像线程设置。
            threads = cv2.getNumThreads()
            try:
                from ultralytics import YOLO

                model = YOLO(str(weights))
            finally:
                if cv2.getNumThreads() != threads:
                    cv2.setNumThreads(threads)
        if model.task != "detect" or model.names != {0: "speed_bump"}:
            raise ValueError("需要类别 0 为 speed_bump 的单类检测模型")
        self.model = model
        self.imgsz, self.device = imgsz, device
        self.conf, self.low = conf, low
        self.temporal, self.max_gap = temporal, max_gap
        self.reset()

    def reset(self):
        self.history = Association(self.conf, self.max_gap)
        self.previous = None
        self.shape = None

    def candidates(self, frame):
        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[2] != 3
            or not frame.size
        ):
            raise ValueError("期望非空 uint8 BGR 图像")
        threshold = self.low if self.temporal else self.conf
        result = self.model.predict(
            source=frame,
            imgsz=self.imgsz,
            device=self.device,
            conf=threshold,
            verbose=False,
            save=False,
        )[0]
        # Ultralytics Results.boxes.xyxy 已还原至 orig_shape，禁止再次缩放。
        if tuple(result.orig_shape) != frame.shape[:2]:
            raise ValueError("模型返回的原图尺寸与检测输入不一致")
        boxes = result.boxes
        if boxes is None:
            return []
        out = []
        for x1, y1, x2, y2, score, cls in boxes.data.detach().cpu().tolist():
            if (
                cls != 0
                or not threshold <= score <= 1
                or not np.isfinite([x1, y1, x2, y2]).all()
            ):
                continue
            if x2 > x1 and y2 > y1:
                out.append(
                    dict(
                        class_id=0,
                        class_name="speed_bump",
                        confidence=float(score),
                        bbox=tuple(map(float, (x1, y1, x2, y2))),
                    )
                )
        return out

    def _observe(self, frame):
        dets = self.candidates(frame)
        thumb = cv2.resize(frame, (48, 27), interpolation=cv2.INTER_AREA)
        cut = self.previous is not None and (
            frame.shape != self.shape or cv2.absdiff(thumb, self.previous).mean() > 45
        )
        if cut:
            self.reset()
        self.previous, self.shape = thumb, frame.shape
        return dets, self.history.step(dets, frame.shape[0]), cut

    def detect(self, frame):
        if not self.temporal:
            return self.candidates(frame)
        dets, indices, _ = self._observe(frame)
        return [dets[i] for i in sorted(indices)]

    def stream(self, frames, lookahead=0):
        """按输入顺序返回 (帧号, 对应图像, 检测列表, 推理及关联毫秒数)。"""
        if (
            not isinstance(lookahead, int)
            or not 0 <= lookahead <= self.max_gap
            or (lookahead and not self.temporal)
        ):
            raise ValueError("前视需要开启多帧模式，前视帧数必须在 0 到 max_gap 之间")
        self.reset()
        pending = deque()

        def emit():
            start = perf_counter()
            index, image, dets, keep, elapsed = pending.popleft()
            if pending:
                backward = Association(self.conf, self.max_gap)
                for _, future, boxes, _, _ in reversed(pending):
                    backward.step(boxes, future.shape[0])
                # 只补充当前帧弱候选，不恢复正向时已拒绝的跨带强框。
                keep |= {
                    i
                    for i in backward.step(dets, image.shape[0])
                    if dets[i]["confidence"] < self.conf
                }
            return (
                index,
                image,
                [dets[i] for i in sorted(keep)],
                elapsed + (perf_counter() - start) * 1000,
            )

        for n, frame in enumerate(frames):
            start = perf_counter()
            if not self.temporal:
                dets = self.detect(frame)
                yield n, frame, dets, (perf_counter() - start) * 1000
                continue
            dets, keep, cut = self._observe(frame)
            elapsed = (perf_counter() - start) * 1000
            if cut:
                while pending:
                    yield emit()
            pending.append(
                (n, frame.copy() if lookahead else frame, dets, keep, elapsed)
            )
            if len(pending) > lookahead:
                yield emit()
        while pending:
            yield emit()


@lru_cache(maxsize=1)
def default_detector():
    config = yaml.safe_load(
        (ROOT / "configs/detection.yaml").read_text(encoding="utf-8")
    )
    config["weights"] = ROOT / config["weights"]
    return Detector(**config)


def detect(frame: np.ndarray) -> list[dict]:
    return default_detector().detect(frame)
