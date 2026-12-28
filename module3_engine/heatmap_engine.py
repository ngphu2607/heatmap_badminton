"""3-Layer Auto-Pause, EMA-stabilized Homography, and 10-Minute Singles Court Heatmap Engine."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from module1_dataset.geometry_utils import (
    NET_Y_M,
    SINGLES_COURT_LENGTH_M,
    SINGLES_COURT_WIDTH_M,
    compute_court_homography,
    project_points,
    validate_court_trapezoid,
)
from module3_engine.inference import FramePrediction

# Heatmap 2D canvas parameters (50 px per meter -> 2 cm/px resolution)
PX_PER_M = 50.0
PAD_X_M = 1.0   # 1.0 m margin on left and right of singles court
PAD_Y_M = 1.0   # 1.0 m margin behind baselines
CANVAS_W = int(round((SINGLES_COURT_WIDTH_M + 2.0 * PAD_X_M) * PX_PER_M))   # 359 px
CANVAS_H = int(round((SINGLES_COURT_LENGTH_M + 2.0 * PAD_Y_M) * PX_PER_M))  # 770 px


@dataclass
class EngineStepResult:
    is_recording: bool
    pause_reason: str
    active_seconds: float
    target_seconds: float
    reached_target: bool
    smoothed_corners: Optional[np.ndarray]
    far_court_m: Optional[Tuple[float, float]]
    near_court_m: Optional[Tuple[float, float]]


def _meters_to_canvas(x_m: float, y_m: float) -> Tuple[int, int]:
    cx = int(round((x_m + PAD_X_M) * PX_PER_M))
    cy = int(round((y_m + PAD_Y_M) * PX_PER_M))
    return cx, cy


def draw_bwf_court_canvas() -> np.ndarray:
    """Draw a clean top-down 2D BWF badminton court diagram (BGR)."""
    canvas = np.full((CANVAS_H, CANVAS_W, 3), (45, 58, 42), dtype=np.uint8)

    # Outer doubles court background (slightly wider: 6.10 m vs 5.18 m singles)
    doubles_extra = (6.10 - SINGLES_COURT_WIDTH_M) / 2.0  # 0.46 m per side
    tl_d = _meters_to_canvas(-doubles_extra, 0.0)
    br_d = _meters_to_canvas(SINGLES_COURT_WIDTH_M + doubles_extra, SINGLES_COURT_LENGTH_M)
    cv2.rectangle(canvas, tl_d, br_d, (62, 130, 58), -1)

    # Singles court interior (slightly brighter green)
    tl_s = _meters_to_canvas(0.0, 0.0)
    br_s = _meters_to_canvas(SINGLES_COURT_WIDTH_M, SINGLES_COURT_LENGTH_M)
    cv2.rectangle(canvas, tl_s, br_s, (72, 148, 66), -1)

    line_col = (240, 245, 240)
    dim_line = (180, 210, 180)

    # Doubles outer lines (subtle)
    cv2.rectangle(canvas, tl_d, br_d, dim_line, 1, cv2.LINE_AA)
    # Doubles long service lines (0.76 m inside baselines)
    for y_l in (0.76, SINGLES_COURT_LENGTH_M - 0.76):
        cv2.line(
            canvas,
            _meters_to_canvas(-doubles_extra, y_l),
            _meters_to_canvas(SINGLES_COURT_WIDTH_M + doubles_extra, y_l),
            dim_line,
            1,
            cv2.LINE_AA,
        )

    # Singles boundary (bold)
    cv2.rectangle(canvas, tl_s, br_s, line_col, 2, cv2.LINE_AA)

    # Short service lines (1.98 m from net on each side)
    y_short_far = NET_Y_M - 1.98
    y_short_near = NET_Y_M + 1.98
    cv2.line(canvas, _meters_to_canvas(0.0, y_short_far), _meters_to_canvas(SINGLES_COURT_WIDTH_M, y_short_far), line_col, 1, cv2.LINE_AA)
    cv2.line(canvas, _meters_to_canvas(0.0, y_short_near), _meters_to_canvas(SINGLES_COURT_WIDTH_M, y_short_near), line_col, 1, cv2.LINE_AA)

    # Center service lines
    mid_x = SINGLES_COURT_WIDTH_M / 2.0
    cv2.line(canvas, _meters_to_canvas(mid_x, 0.0), _meters_to_canvas(mid_x, y_short_far), line_col, 1, cv2.LINE_AA)
    cv2.line(canvas, _meters_to_canvas(mid_x, y_short_near), _meters_to_canvas(mid_x, SINGLES_COURT_LENGTH_M), line_col, 1, cv2.LINE_AA)

    # Net line (highlighted yellow/white)
    cv2.line(
        canvas,
        _meters_to_canvas(-doubles_extra - 0.15, NET_Y_M),
        _meters_to_canvas(SINGLES_COURT_WIDTH_M + doubles_extra + 0.15, NET_Y_M),
        (0, 220, 255),
        3,
        cv2.LINE_AA,
    )

    # Zone labels
    cv2.putText(canvas, "FAR COURT", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 240, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "NEAR COURT", (12, CANVAS_H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 210, 255), 1, cv2.LINE_AA)
    return canvas


class BadmintonHeatmapEngine:
    """Tracks court validity (Auto-Pause), transforms feet to meters, and accumulates 10-min heatmap."""

    def __init__(
        self,
        target_minutes: float = 10.0,
        valid_prob_thresh: float = 0.55,
        resume_frames: int = 4,
        pause_frames: int = 3,
        ema_alpha: float = 0.15,
        require_player_in_court: bool = True,
    ):
        self.target_seconds = float(target_minutes) * 60.0
        self.valid_prob_thresh = valid_prob_thresh
        self.resume_frames = max(1, resume_frames)
        self.pause_frames = max(1, pause_frames)
        self.ema_alpha = ema_alpha
        self.require_player_in_court = require_player_in_court

        self.court_base = draw_bwf_court_canvas()
        self.reset()

    def reset(self) -> None:
        self.is_recording = False
        self.pause_reason = "waiting_for_court"
        self.consec_valid = 0
        self.consec_invalid = 0
        self.active_seconds = 0.0
        self.total_video_seconds = 0.0
        self.paused_seconds = 0.0
        self.recorded_frames = 0
        self.paused_frames = 0

        self.smoothed_corners: Optional[np.ndarray] = None
        self.far_grid = np.zeros((CANVAS_H, CANVAS_W), dtype=np.float32)
        self.near_grid = np.zeros((CANVAS_H, CANVAS_W), dtype=np.float32)
        self.trajectory_log: List[Dict] = []

    def _is_point_in_court_bounds(self, pt_m: Tuple[float, float]) -> bool:
        x_m, y_m = pt_m
        return (-1.2 <= x_m <= SINGLES_COURT_WIDTH_M + 1.2) and (-1.5 <= y_m <= SINGLES_COURT_LENGTH_M + 1.5)

    def update(
        self,
        pred: FramePrediction,
        frame_w: int,
        frame_h: int,
        dt_seconds: float,
        timestamp_sec: float = 0.0,
    ) -> EngineStepResult:
        """Process one frame's prediction and update 10-minute heatmap if court is active."""
        self.total_video_seconds += dt_seconds

        # --- Layer 1: Model court-valid probability + 4 corner detections ---
        # Allow strong geometric 4-corner detections to override a mildly low global
        # valid_prob on unseen arena colors, while still rejecting true replays/close-ups.
        raw_valid = True
        reason = "ok"
        mean_corner = float(np.mean(pred.corner_scores)) if pred.corner_scores else 0.0
        strong_corners = pred.court_corners is not None and mean_corner >= 0.45

        if pred.court_corners is None:
            raw_valid = False
            reason = f"missing_court_corners (p={pred.valid_prob:.2f})"
        elif pred.valid_prob < self.valid_prob_thresh:
            if not (strong_corners and pred.valid_prob >= 0.15):
                raw_valid = False
                reason = f"replay_or_break (p={pred.valid_prob:.2f})"

        # --- Layer 2: Geometric sanity check (convex trapezoid) ---
        if raw_valid and pred.court_corners is not None:
            ok_geo, geo_reason = validate_court_trapezoid(pred.court_corners, frame_w, frame_h)
            if not ok_geo:
                raw_valid = False
                reason = f"invalid_geometry ({geo_reason})"

        # Smooth corners with EMA when valid (reset EMA if camera shifted abruptly)
        far_m: Optional[Tuple[float, float]] = None
        near_m: Optional[Tuple[float, float]] = None

        if raw_valid and pred.court_corners is not None:
            if self.smoothed_corners is None:
                self.smoothed_corners = pred.court_corners.copy()
            else:
                shift = float(np.mean(np.linalg.norm(pred.court_corners - self.smoothed_corners, axis=1)))
                if shift > max(frame_w, frame_h) * 0.05:
                    # Scene cut or camera zoom changed -> snap immediately
                    self.smoothed_corners = pred.court_corners.copy()
                else:
                    self.smoothed_corners = (
                        (1.0 - self.ema_alpha) * self.smoothed_corners
                        + self.ema_alpha * pred.court_corners
                    )

            # Project detected feet to real court meters
            H_img_to_court, _ = compute_court_homography(self.smoothed_corners)
            if pred.far_foot is not None:
                pt = project_points(np.array([pred.far_foot], dtype=np.float32), H_img_to_court)[0]
                cand = (float(pt[0]), float(pt[1]))
                if self._is_point_in_court_bounds(cand) and cand[1] <= NET_Y_M + 1.0:
                    far_m = cand

            if pred.near_foot is not None:
                pt = project_points(np.array([pred.near_foot], dtype=np.float32), H_img_to_court)[0]
                cand = (float(pt[0]), float(pt[1]))
                if self._is_point_in_court_bounds(cand) and cand[1] >= NET_Y_M - 1.0:
                    near_m = cand

            # --- Layer 3: Player presence check (skip empty court during timeouts/breaks) ---
            if self.require_player_in_court and far_m is None and near_m is None:
                raw_valid = False
                reason = "empty_court_break"

        # --- Temporal Hysteresis ---
        if raw_valid:
            self.consec_valid += 1
            self.consec_invalid = 0
            if not self.is_recording and self.consec_valid >= self.resume_frames:
                self.is_recording = True
                self.pause_reason = "ok"
            elif self.is_recording:
                self.pause_reason = "ok"
        else:
            self.consec_invalid += 1
            self.consec_valid = 0
            if self.is_recording and self.consec_invalid >= self.pause_frames:
                self.is_recording = False
                self.pause_reason = reason
                self.smoothed_corners = None
            elif not self.is_recording:
                self.pause_reason = reason

        # --- Accumulate Heatmap (only while RECORDING and within target duration) ---
        reached = self.active_seconds >= self.target_seconds
        if self.is_recording and not reached:
            self.active_seconds += dt_seconds
            self.recorded_frames += 1

            if far_m is not None:
                cx, cy = _meters_to_canvas(far_m[0], far_m[1])
                if 0 <= cx < CANVAS_W and 0 <= cy < CANVAS_H:
                    self.far_grid[cy, cx] += dt_seconds

            if near_m is not None:
                cx, cy = _meters_to_canvas(near_m[0], near_m[1])
                if 0 <= cx < CANVAS_W and 0 <= cy < CANVAS_H:
                    self.near_grid[cy, cx] += dt_seconds

            self.trajectory_log.append(
                {
                    "video_sec": round(timestamp_sec, 3),
                    "active_sec": round(self.active_seconds, 3),
                    "far_x_m": round(far_m[0], 3) if far_m else None,
                    "far_y_m": round(far_m[1], 3) if far_m else None,
                    "near_x_m": round(near_m[0], 3) if near_m else None,
                    "near_y_m": round(near_m[1], 3) if near_m else None,
                }
            )
            reached = self.active_seconds >= self.target_seconds
        else:
            self.paused_seconds += dt_seconds
            self.paused_frames += 1

        return EngineStepResult(
            is_recording=self.is_recording,
            pause_reason=self.pause_reason,
            active_seconds=self.active_seconds,
            target_seconds=self.target_seconds,
            reached_target=reached,
            smoothed_corners=self.smoothed_corners,
            far_court_m=far_m,
            near_court_m=near_m,
        )

    def render_heatmap(
        self,
        mode: str = "both",
        blur_sigma: float = 18.0,
        alpha: float = 0.68,
        cur_far_m: Optional[Tuple[float, float]] = None,
        cur_near_m: Optional[Tuple[float, float]] = None,
    ) -> np.ndarray:
        """Render top-down court heatmap image (BGR). mode in {'both', 'far', 'near'}."""
        if mode == "far":
            grid = self.far_grid
        elif mode == "near":
            grid = self.near_grid
        else:
            grid = self.far_grid + self.near_grid

        vis = self.court_base.copy()

        if float(grid.max()) > 1e-6:
            # Fast Gaussian KDE at 1/4 resolution (~12x faster on CPU, visually identical for smooth KDE)
            q_w, q_h = max(16, CANVAS_W // 4), max(16, CANVAS_H // 4)
            small_grid = cv2.resize(grid, (q_w, q_h), interpolation=cv2.INTER_AREA)
            q_sigma = max(1.0, blur_sigma * 0.25)
            ksize = int(q_sigma * 6) | 1
            density_small = cv2.GaussianBlur(
                small_grid, (ksize, ksize), sigmaX=q_sigma, sigmaY=q_sigma
            )
            # Gamma compression at 1/4 res (16x faster than full res)
            norm_small = density_small / (float(density_small.max()) + 1e-8)
            norm_small = np.power(norm_small, 0.72)
            norm = cv2.resize(norm_small, (CANVAS_W, CANVAS_H), interpolation=cv2.INTER_LINEAR)

            heat_u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
            colormap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
            colored = cv2.applyColorMap(heat_u8, colormap)

            # Blend smoothly using intensity-weighted mask (transparent where density ~ 0)
            mask = np.clip((norm - 0.04) / 0.96, 0.0, 1.0) * alpha
            mask_3 = mask[:, :, None]
            vis = np.clip(vis.astype(np.float32) * (1.0 - mask_3) + colored.astype(np.float32) * mask_3, 0, 255).astype(
                np.uint8
            )

        # Overlay live player dots on the 2D court diagram
        if cur_far_m is not None and mode in ("both", "far"):
            cx, cy = _meters_to_canvas(cur_far_m[0], cur_far_m[1])
            if 0 <= cx < CANVAS_W and 0 <= cy < CANVAS_H:
                cv2.circle(vis, (cx, cy), 7, (255, 230, 0), -1, cv2.LINE_AA)
                cv2.circle(vis, (cx, cy), 9, (0, 0, 0), 2, cv2.LINE_AA)

        if cur_near_m is not None and mode in ("both", "near"):
            cx, cy = _meters_to_canvas(cur_near_m[0], cur_near_m[1])
            if 0 <= cx < CANVAS_W and 0 <= cy < CANVAS_H:
                cv2.circle(vis, (cx, cy), 7, (255, 90, 255), -1, cv2.LINE_AA)
                cv2.circle(vis, (cx, cy), 9, (0, 0, 0), 2, cv2.LINE_AA)

        return vis

    def compute_zone_stats(self) -> Dict[str, Dict[str, float]]:
        """Compute % of time spent in Front / Mid / Back and Left / Center / Right zones."""
        def _stats_for(is_far: bool) -> Dict[str, float]:
            pts = []
            for row in self.trajectory_log:
                x = row["far_x_m"] if is_far else row["near_x_m"]
                y = row["far_y_m"] if is_far else row["near_y_m"]
                if x is not None and y is not None:
                    pts.append((x, y))
            if not pts:
                return {"samples": 0, "front_pct": 0.0, "mid_pct": 0.0, "back_pct": 0.0, "left_pct": 0.0, "center_pct": 0.0, "right_pct": 0.0}

            n = float(len(pts))
            front = mid = back = left = center = right = 0
            for x, y in pts:
                # Distance from net (0m at net, 6.7m at baseline)
                d_net = (NET_Y_M - y) if is_far else (y - NET_Y_M)
                if d_net < 2.2:
                    front += 1
                elif d_net < 4.5:
                    mid += 1
                else:
                    back += 1

                if x < SINGLES_COURT_WIDTH_M / 3.0:
                    left += 1
                elif x < 2.0 * SINGLES_COURT_WIDTH_M / 3.0:
                    center += 1
                else:
                    right += 1

            return {
                "samples": int(n),
                "front_pct": round(100.0 * front / n, 1),
                "mid_pct": round(100.0 * mid / n, 1),
                "back_pct": round(100.0 * back / n, 1),
                "left_pct": round(100.0 * left / n, 1),
                "center_pct": round(100.0 * center / n, 1),
                "right_pct": round(100.0 * right / n, 1),
            }

        return {
            "summary": {
                "active_seconds": round(self.active_seconds, 2),
                "paused_seconds": round(self.paused_seconds, 2),
                "recorded_frames": self.recorded_frames,
                "paused_frames": self.paused_frames,
            },
            "far_player": _stats_for(is_far=True),
            "near_player": _stats_for(is_far=False),
        }

    def export_report(self, out_dir: str | Path, prefix: str = "heatmap_report") -> Dict[str, Path]:
        """Export heatmap PNGs (both/far/near), trajectory CSV, and zone stats JSON."""
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        paths: Dict[str, Path] = {}
        for mode in ("both", "far", "near"):
            img = self.render_heatmap(mode=mode)
            p = out_path / f"{prefix}_{mode}.png"
            cv2.imwrite(str(p), img)
            paths[f"png_{mode}"] = p

        csv_path = out_path / f"{prefix}_trajectory.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["video_sec", "active_sec", "far_x_m", "far_y_m", "near_x_m", "near_y_m"],
            )
            writer.writeheader()
            writer.writerows(self.trajectory_log)
        paths["csv"] = csv_path

        stats_path = out_path / f"{prefix}_stats.json"
        with stats_path.open("w", encoding="utf-8") as f:
            json.dump(self.compute_zone_stats(), f, indent=2, ensure_ascii=False)
        paths["stats"] = stats_path
        return paths
