"""Offline mesh stabilization. Bidirectional tracking, mesh fitting, and temporal smoothing all run in raw sensor coordinates."""

from collections import deque

import cv2
import numpy as np


MAP_STEP = 8


class SensorMeshWarp:
    def __init__(self, size, fps, render):
        self.size = np.asarray(size)

        # Allow finer variation along the scan-line direction; use fewer horizontal nodes to preserve object shape.
        self.ny, self.nx = 33, 7
        self.count = self.ny * self.nx
        self.spacing = (self.size - 1) / [self.nx - 1, self.ny - 1]
        self.nodes = (
            np.stack(np.meshgrid(np.arange(self.nx), np.arange(self.ny)), axis=-1)
            * self.spacing
        )
        self.map_spacing = self.spacing.astype(np.float32)
        self.penalty = self._spatial_penalty()
        self.sigma = max(0.5, 0.21 * fps)
        self.radius = min(24, max(1, round(2.7 * self.sigma)))
        self.render = render
        w = min(960, size[0])
        self.track_size = (w, max(1, round(w * size[1] / size[0])))
        self.to_full = self.size / self.track_size
        self.previous = None
        self.untracked = 0
        self.frames = deque()
        self.future = deque()
        self.past = deque(maxlen=self.radius)

    def _spatial_penalty(self):
        eye = np.eye(self.count).reshape(self.ny, self.nx, self.count)
        penalty = 0.007 * np.eye(self.count)
        # First-order terms limit extrapolation in texture-poor areas; second-order and mixed terms constrain local stretch and shear.
        for axis, slope, bend in [(0, 0.04, 0.26), (1, 0.09, 1.25)]:
            for order, weight in [(1, slope), (2, bend)]:
                diff = np.diff(eye, n=order, axis=axis).reshape(-1, self.count)
                penalty += weight * (diff.T @ diff)
        mixed = np.diff(np.diff(eye, axis=1), axis=0).reshape(-1, self.count)
        return penalty + 0.30 * (mixed.T @ mixed)

    def _basis(self, points):
        uv = np.clip(points / self.spacing, 0, [self.nx - 1, self.ny - 1])
        cells = np.minimum(uv.astype(int), [self.nx - 2, self.ny - 2])
        x, y = (uv - cells).T
        indices = (cells[:, 1] * self.nx + cells[:, 0])[:, None] + [
            0,
            1,
            self.nx,
            self.nx + 1,
        ]
        weights = np.column_stack(((1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y))
        return indices, weights

    def fit(self, points):
        if points is None:
            return None
        old, new = points
        if len(old) < 24 or np.any(np.ptp(old, axis=0) < 0.35 * self.size):
            return None
        indices, basis = self._basis(old)
        # Cap the total weight per small cell so texture-dense areas such as road markings or branches do not dominate the fit.
        cells = np.floor(old / self.spacing * [3, 1]).astype(int)
        cells = np.clip(cells, 0, [3 * self.nx - 1, self.ny - 1])
        ids = cells[:, 1] * 3 * self.nx + cells[:, 0]
        base_weights = np.minimum(1.0, 3.0 / np.bincount(ids)[ids])
        delta = new - old
        translation = np.median(delta, axis=0)
        residual = delta - translation

        # Each corner touches four nodes, i.e. a 4x4 block in the normal equations.
        pairs = (indices[:, :, None] * self.count + indices[:, None, :]).ravel()
        products = basis[:, :, None] * basis[:, None, :]
        weights = base_weights
        for iteration in range(4):
            normal = np.bincount(
                pairs,
                (products * weights[:, None, None]).ravel(),
                minlength=self.count**2,
            ).reshape(self.count, self.count)
            weighted = basis * weights[:, None]
            rhs = np.column_stack(
                [
                    np.bincount(
                        indices.ravel(),
                        (weighted * component[:, None]).ravel(),
                        minlength=self.count,
                    )
                    for component in residual.T
                ]
            )
            ok, field = cv2.solve(normal + self.penalty, rhs, flags=cv2.DECOMP_CHOLESKY)
            if not ok:
                return None
            if iteration < 3:
                error = (basis[..., None] * field[indices]).sum(axis=1) - residual
                magnitude = np.maximum(np.linalg.norm(error, axis=1), 1e-6)
                weights = base_weights * np.minimum(
                    1.0, (self.size[0] / 960) / magnitude
                )
        return (field.reshape(self.ny, self.nx, 2) + translation).astype(np.float32)

    def _sample(self, flow, xy):
        indices, basis = self._basis(xy.reshape(-1, 2))
        return (
            (flow.reshape(-1, 2)[indices] * basis[..., None])
            .sum(axis=1)
            .reshape(xy.shape)
        )

    def _smoothed_displacement(self):
        # Track the same points along the motion field from the current frame instead of adding displacements from different times and positions.
        times = [0]
        positions = [np.zeros_like(self.nodes)]
        for direction, flows in [(-1, reversed(self.past)), (1, self.future)]:
            xy = self.nodes.copy()
            for distance, flow in enumerate(flows, 1):
                if flow is None:  # a gap in matching marks the window boundary
                    break
                if direction == 1:
                    xy += self._sample(flow, xy)
                else:
                    previous = xy - self._sample(flow, xy)
                    for _ in range(2):
                        previous = xy - self._sample(flow, previous)
                    xy = previous
                times.append(direction * distance)
                positions.append(xy - self.nodes)
        t = np.asarray(times)
        if len(t) == 1:
            return positions[0].astype(np.float32)
        paths = np.asarray(positions)
        w = np.exp(-0.5 * (t / self.sigma) ** 2)
        s0, s1, s2 = w.sum(), w @ t, w @ (t * t)
        weights = w * (s2 - s1 * t) / (s0 * s2 - s1 * s1)
        field = np.einsum("i,ijkl->jkl", weights, paths)
        # Bound the forward displacement gradient to avoid folding and make the inverse-map iteration converge.
        slopes = [
            np.max(abs(np.diff(field, axis=axis)), axis=(0, 1)) / spacing
            for axis, spacing in [(1, self.spacing[0]), (0, self.spacing[1])]
        ]
        gain = min(1.0, 0.55 / max(1e-6, np.max(slopes[0] + slopes[1])))
        return (field * gain).astype(np.float32)

    def _emit(self):
        result = self.render(self.frames.popleft(), self._smoothed_displacement())
        if self.future:
            self.past.append(self.future.popleft())
        return result

    def apply(self, frame):
        small = cv2.resize(frame, self.track_size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        motion = None
        if self.previous is not None:
            motion = self.fit(self._matched_points(gray))
            self.untracked += int(motion is None)
        self.previous = gray
        if self.frames:
            self.future.append(motion)
        self.frames.append(frame)
        if len(self.frames) > self.radius:
            return self._emit()
        return None

    def flush(self):
        while self.frames:
            yield self._emit()

    def _matched_points(self, gray):
        # Keep texture-rich trees and buildings from using up the corner budget; leave observations for the road and edges.
        h, w = self.previous.shape
        batches = []
        cols, rows, count, quality = (8, 6, 22, 0.008)
        for j in range(rows):
            for i in range(cols):
                x, y = i * w // cols, j * h // rows
                tile = self.previous[y : (j + 1) * h // rows, x : (i + 1) * w // cols]
                if min(tile.shape) < 3:
                    continue
                pts = cv2.goodFeaturesToTrack(tile, count, quality, 6)
                if pts is not None:
                    batches.append(pts + np.float32([x, y]))
        points = np.concatenate(batches) if batches else None
        if points is None or len(points) < 12:
            return None
        matched, status, error = cv2.calcOpticalFlowPyrLK(
            self.previous, gray, points, None, winSize=(21, 21), maxLevel=3
        )
        if matched is None:
            return None
        valid = (status.ravel() == 1) & (error.ravel() < 35)
        # Occlusion, glare, and fast deformation cause one-way mismatches; use backward tracking to check closure error.
        back, tracked, _ = cv2.calcOpticalFlowPyrLK(
            gray, self.previous, matched, None, winSize=(21, 21), maxLevel=3
        )
        if back is None:
            return None
        valid &= (tracked.ravel() == 1) & (
            np.linalg.norm(back - points, axis=2).ravel() < 1.2
        )
        if valid.sum() < max(24, 0.15 * len(points)):
            return None
        old = points[valid].reshape(-1, 2)
        new = matched[valid].reshape(-1, 2)
        if len(old) < 12:
            return None
        old = (old + 0.5) * self.to_full - 0.5
        new = (new + 0.5) * self.to_full - 0.5
        return old, new
