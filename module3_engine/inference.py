"""Pure ONNX Runtime CPU inference engine (zero PyTorch dependency)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

DEFAULT_INPUT_W = 320
DEFAULT_INPUT_H = 192
DEFAULT_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
DEFAULT_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class FramePrediction:
    valid_prob: float
    court_corners: Optional[np.ndarray]          # (4, 2) float32 in original frame px, or None
    corner_scores: List[float]                   # length 4
    far_foot: Optional[Tuple[float, float]]      # (x, y) in original frame px, or None
    near_foot: Optional[Tuple[float, float]]     # (x, y) in original frame px, or None
    far_score: float
    near_score: float


def decode_heatmaps_subpixel(
    heatmaps: np.ndarray,
    img_w: int,
    img_h: int,
    conf_thresh: float = 0.30,
) -> Tuple[List[Optional[Tuple[float, float]]], List[float]]:
    """Decode (6, H_hm, W_hm) sigmoid heatmaps into sub-pixel image coordinates."""
    num_kpts, hm_h, hm_w = heatmaps.shape
    scale_x = img_w / float(hm_w)
    scale_y = img_h / float(hm_h)

    points: List[Optional[Tuple[float, float]]] = []
    scores: List[float] = []

    for c in range(num_kpts):
        hm = heatmaps[c]
        flat_idx = int(np.argmax(hm))
        py, px = divmod(flat_idx, hm_w)
        score = float(hm[py, px])
        scores.append(score)

        if score < conf_thresh:
            points.append(None)
            continue

        x0, x1 = max(0, px - 1), min(hm_w, px + 2)
        y0, y1 = max(0, py - 1), min(hm_h, py + 2)
        patch = hm[y0:y1, x0:x1]
        total = float(patch.sum())
        if total > 1e-6:
            col_sums = patch.sum(axis=0)
            row_sums = patch.sum(axis=1)
            sub_x = float(np.dot(col_sums, np.arange(x0, x1, dtype=np.float32)) / total)
            sub_y = float(np.dot(row_sums, np.arange(y0, y1, dtype=np.float32)) / total)
        else:
            sub_x, sub_y = float(px), float(py)

        points.append(((sub_x + 0.5) * scale_x, (sub_y + 0.5) * scale_y))

    return points, scores


class BadmintonOnnxDetector:
    """Fast CPU inference wrapper using onnxruntime."""

    def __init__(
        self,
        onnx_path: str | Path,
        corner_conf_thresh: float = 0.35,
        foot_conf_thresh: float = 0.30,
        num_threads: Optional[int] = None,
    ):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "Can cai 'onnxruntime' de chay model tren CPU:\n    pip install onnxruntime"
            ) from exc

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"Khong tim thay file ONNX: {self.onnx_path}")

        self.corner_conf_thresh = corner_conf_thresh
        self.foot_conf_thresh = foot_conf_thresh

        # Load companion metadata if present
        self.input_w = DEFAULT_INPUT_W
        self.input_h = DEFAULT_INPUT_H
        self.mean = DEFAULT_MEAN
        self.std = DEFAULT_STD

        meta_path = self.onnx_path.with_suffix(".meta.json")
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            self.input_w = int(meta.get("input_w", DEFAULT_INPUT_W))
            self.input_h = int(meta.get("input_h", DEFAULT_INPUT_H))
            self.mean = np.array(meta.get("mean", DEFAULT_MEAN), dtype=np.float32)
            self.std = np.array(meta.get("std", DEFAULT_STD), dtype=np.float32)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.inter_op_num_threads = 1
        sess_opts.enable_mem_pattern = True
        sess_opts.enable_cpu_mem_arena = True
        if num_threads is not None and num_threads > 0:
            sess_opts.intra_op_num_threads = num_threads
        else:
            # Cap threads to avoid contention with FFmpeg video decode & Qt GUI
            sess_opts.intra_op_num_threads = min(4, max(2, (os.cpu_count() or 4) // 2))

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

        # Precompute 256-entry float32 LUTs per RGB channel & reusable NCHW input buffer
        vals = np.arange(256, dtype=np.float32) * (1.0 / 255.0)
        self._lut_r = ((vals - float(self.mean[0])) / float(self.std[0])).astype(np.float32)
        self._lut_g = ((vals - float(self.mean[1])) / float(self.std[1])).astype(np.float32)
        self._lut_b = ((vals - float(self.mean[2])) / float(self.std[2])).astype(np.float32)
        self._input_buf = np.empty((1, 3, self.input_h, self.input_w), dtype=np.float32)

        # Warm up ONNX arena/kernels once so frame 1 has no cold-start spike
        self._input_buf.fill(0.0)
        self.session.run(None, {self.input_name: self._input_buf})

    def preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(frame_bgr, (self.input_w, self.input_h), interpolation=cv2.INTER_LINEAR)
        buf = self._input_buf[0]
        np.take(self._lut_r, resized[:, :, 2], out=buf[0])
        np.take(self._lut_g, resized[:, :, 1], out=buf[1])
        np.take(self._lut_b, resized[:, :, 0], out=buf[2])
        return self._input_buf

    def predict(self, frame_bgr: np.ndarray) -> FramePrediction:
        orig_h, orig_w = frame_bgr.shape[:2]
        inp = self.preprocess(frame_bgr)
        heatmaps_batch, valid_batch = self.session.run(None, {self.input_name: inp})

        heatmaps = heatmaps_batch[0]  # (6, H_hm, W_hm)
        valid_prob = float(valid_batch[0, 0])

        # Decode all 6 keypoints with low threshold, then apply per-group thresholds
        pts, scores = decode_heatmaps_subpixel(heatmaps, orig_w, orig_h, conf_thresh=0.0)

        corner_scores = scores[:4]
        if all(s >= self.corner_conf_thresh and pts[i] is not None for i, s in enumerate(corner_scores)):
            corners = np.array(pts[:4], dtype=np.float32)
        else:
            corners = None

        far_score = scores[4]
        near_score = scores[5]
        far_foot = pts[4] if far_score >= self.foot_conf_thresh else None
        near_foot = pts[5] if near_score >= self.foot_conf_thresh else None

        return FramePrediction(
            valid_prob=valid_prob,
            court_corners=corners,
            corner_scores=corner_scores,
            far_foot=far_foot,
            near_foot=near_foot,
            far_score=far_score,
            near_score=near_score,
        )
