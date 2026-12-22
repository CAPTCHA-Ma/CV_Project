"""基于去畸变帧的实时稳像。每帧保留稳像画布到标定画布的逆采样场。"""

from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from functools import lru_cache

from calibration.undistortion import load_camera
from measurement.validity import is_measurable

import cv2
import numpy as np

from detection.contact_point import (
    TRUNCATION_MARGIN_PX,
    extract_contact_point,
    extract_front_edge_point,
)
from scripts.sensor_mesh import SensorMeshWarp


_camera = lru_cache(maxsize=1)(load_camera)


@dataclass(frozen=True)
class FrameMap:
    """offsets 为逆向位移，单位是输入像素。空场表示恒等映射。"""

    offsets: np.ndarray | None = None

    def warp(self, frame):
        if self.offsets is None:
            return frame
        h, w = frame.shape[:2]
        delta = cv2.resize(self.offsets, (w, h), interpolation=cv2.INTER_LINEAR)
        # 相对采样避免每帧生成全尺寸恒等网格。兼容不支持相对映射的 OpenCV。
        flags = cv2.INTER_LINEAR
        if hasattr(cv2, "WARP_RELATIVE_MAP"):
            flags |= cv2.WARP_RELATIVE_MAP
        else:
            delta[:, :, 0] += np.arange(w, dtype=np.float32)
            delta[:, :, 1] += np.arange(h, dtype=np.float32)[:, None]
        return cv2.remap(frame, delta, None, flags, borderMode=cv2.BORDER_CONSTANT)

    def calibrated(self, points, size):
        """复用 resize 的半像素中心和边界规则，在同一位移场上双线性插值。"""
        p = np.asarray(points, dtype=float)
        if self.offsets is None:
            return p
        g = self.offsets
        dims = np.array(g.shape[1::-1])
        uv = np.clip((p + 0.5) * dims / size - 0.5, 0, dims - 1)
        cell = np.minimum(uv.astype(int), dims - 2)
        i, j = cell.T
        x, y = (uv - cell).T
        a, b = x[..., None], y[..., None]
        return (
            p
            + (1 - b) * ((1 - a) * g[j, i] + a * g[j, i + 1])
            + b * ((1 - a) * g[j + 1, i] + a * g[j + 1, i + 1])
        )

    def contacts(self, rectified, bbox, method="p0"):
        """返回 (显示点, 测距点)。前缘拟合必须在原标定画布中进行。"""
        if self.offsets is None:
            point = extract_contact_point(rectified, bbox, method=method)
            return point, point
        h, w = rectified.shape[:2]
        x, y, r, b = bbox
        if not (0 <= x < r <= w and 0 <= y < b <= h - 1 - TRUNCATION_MARGIN_PX):
            return None, None
        mid = ((x + r) / 2, b)
        xy = self.calibrated([(x, y), (r, y), (x, b), (r, b), mid], (w, h))
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        if not (
            lo[0] >= 0
            and lo[1] >= 0
            and hi[0] <= w
            and hi[1] <= h - 1 - TRUNCATION_MARGIN_PX
        ):
            return None, None
        if method == "center":
            center_display = ((x + r) / 2.0, (y + b) / 2.0)
            calibrated = self.calibrated([center_display], (w, h))[0]
            u, v = float(calibrated[0]), float(calibrated[1])
            if not is_measurable(_camera(), u, v):
                return None, None
            return center_display, (u, v)
        if method == "p1":
            refined = extract_front_edge_point(rectified, (*lo, *hi))
            if refined is not None:
                display = np.array(refined)
                for _ in range(6):
                    display += refined - self.calibrated(display, (w, h))
                if (
                    np.linalg.norm(self.calibrated(display, (w, h)) - refined) < 0.1
                    and 0 <= display[0] < w
                    and 0 <= display[1] < h
                ):
                    return tuple(map(float, display)), refined
        elif method != "p0":
            raise ValueError(method)
        # 局部变形后，外接框底边中点通常不等于原检测框底边中点的映射。
        u, v = xy[-1]
        if not is_measurable(_camera(), u, v):
            return None, None
        return mid, (float(u), float(v))


class RealtimeStabilizer:
    """因果网格补偿。只保留上一帧灰度图和小尺寸网格，不缓冲视频。"""

    def __init__(self):
        self.mesh = None
        self.offsets = None

    def apply(self, frame):
        h, w = frame.shape[:2]
        if self.mesh is None or tuple(self.mesh.size) != (w, h):
            # 仅复用网格拟合和双向光流，不调用离线窗口或离线渲染。
            self.mesh = SensorMeshWarp((w, h), 30, None)
            tw = min(512, w)
            self.mesh.track_size = (tw, max(1, round(tw * h / w)))
            self.mesh.to_full = self.mesh.size / self.mesh.track_size
            self.offsets = None
        mesh = self.mesh
        small = cv2.resize(frame, mesh.track_size, interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        motion = None
        if mesh.previous is not None and cv2.absdiff(gray, mesh.previous).mean() < 45:
            points = mesh._matched_points(gray)
            if points is not None:
                # 去畸变黑边固定在画布上，排除上下边缘的伪静止角点。
                old, new = points
                keep = (old[:, 1] > 0.10 * h) & (old[:, 1] < 0.94 * h)
                motion = mesh.fit((old[keep], new[keep]))
        mesh.previous = gray
        if motion is None or not np.isfinite(motion).all():
            self.offsets = None
            return frame, FrameMap()
        # 平滑相机路径的高频分量。逆采样位置跟随当前画面的运动，
        # 每帧衰减，持续平移和前进时不会无限积累补偿量。
        previous = 0 if self.offsets is None else self.offsets
        displacement = 0.8 * (previous + motion)
        # 限制幅度及局部梯度，避免错误光流引起大黑边或网格折叠。
        spacing = mesh.size / [mesh.nx, mesh.ny]
        slope = sum(
            np.abs(np.diff(displacement, axis=k)).max(axis=(0, 1)) / spacing[1 - k]
            for k in (0, 1)
        )
        gain = max(
            1.0,
            float(slope.max()) / 0.35,
            float(np.max(np.abs(displacement) / (0.05 * mesh.size))),
        )
        self.offsets = (displacement / gain).astype(np.float32)
        mapping = FrameMap(self.offsets)
        return mapping.warp(frame), mapping


@dataclass
class PreparedFrame:
    rectified: np.ndarray
    image: np.ndarray
    mapping: FrameMap
    started: float
    stabilize_ms: float

    @classmethod
    def prepare(cls, frame, stabilizer, rectify=None):
        started = perf_counter()
        rectified = rectify(frame) if rectify else frame
        t = perf_counter()
        if stabilizer is None:
            return cls(rectified, rectified, FrameMap(), started, 0.0)
        image, mapping = stabilizer.apply(rectified)
        return cls(rectified, image, mapping, started, (perf_counter() - t) * 1000)


def prepare_frames(frames, stabilize, rectify=None):
    """单工作线程顺序准备下一帧，与当前帧推理重叠，不等待未来帧来稳像。"""
    if not stabilize:
        for frame in frames:
            yield PreparedFrame.prepare(frame, None, rectify)
        return
    stabilizer = RealtimeStabilizer()
    source = iter(frames)

    def prepare_one():
        frame = next(source, None)
        if frame is None:
            return None
        return PreparedFrame.prepare(frame, stabilizer, rectify)

    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(prepare_one)
        while (current := pending.result()) is not None:
            pending = executor.submit(prepare_one)
            yield current
