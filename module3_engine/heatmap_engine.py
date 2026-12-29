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
    FULL_COURT_WIDTH_M,
    NET_Y_M,
    SIDE_TRAM_M,
    SINGLES_COURT_LENGTH_M,
    SINGLES_COURT_WIDTH_M,
    compute_court_homography,
    project_points,
    validate_court_trapezoid,
)
from module3_engine.inference import FramePrediction

# Heatmap 2D canvas parameters (50 px per meter -> 2 cm/px resolution)
# Coordinates [0, FULL_COURT_WIDTH_M] x [0, SINGLES_COURT_LENGTH_M] match the outer white boundary
PX_PER_M = 50.0
PAD_X_M = 1.0   # 1.0 m margin on left and right of outer white sidelines
PAD_Y_M = 1.0   # 1.0 m margin behind baselines
CANVAS_W = int(round((FULL_COURT_WIDTH_M + 2.0 * PAD_X_M) * PX_PER_M))      # 405 px
CANVAS_H = int(round((SINGLES_COURT_LENGTH_M + 2.0 * PAD_Y_M) * PX_PER_M))  # 770 px
GRID_SCALE = 0.25
GRID_W = max(16, int(CANVAS_W * GRID_SCALE))   # 89 px (~8 cm/px, 16x fewer cells)
GRID_H = max(16, int(CANVAS_H * GRID_SCALE))   # 192 px
GRID_SX = GRID_W / float(CANVAS_W)
GRID_SY = GRID_H / float(CANVAS_H)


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
    H_court_to_img: Optional[np.ndarray] = None


def _meters_to_canvas(x_m: float, y_m: float) -> Tuple[int, int]:
    cx = int(round((x_m + PAD_X_M) * PX_PER_M))
    cy = int(round((y_m + PAD_Y_M) * PX_PER_M))
    return cx, cy


def _build_lut_from_stops(stops_bgr: List[Tuple[int, Tuple[int, int, int]]]) -> np.ndarray:
    """Build a smooth 256x1x3 uint8 BGR lookup table from (index, (B, G, R)) color stops."""
    lut = np.zeros((256, 1, 3), dtype=np.uint8)
    for i in range(len(stops_bgr) - 1):
        idx0, c0 = stops_bgr[i]
        idx1, c1 = stops_bgr[i + 1]
        span = max(1, idx1 - idx0)
        for v in range(idx0, idx1 + 1):
            t = (v - idx0) / float(span)
            lut[v, 0, 0] = int(round(c0[0] * (1.0 - t) + c1[0] * t))
            lut[v, 0, 1] = int(round(c0[1] * (1.0 - t) + c1[1] * t))
            lut[v, 0, 2] = int(round(c0[2] * (1.0 - t) + c1[2] * t))
    return lut


# Green-free high-contrast broadcast sports heatmap LUTs (BGR order)
# 1. Fire (Default): Deep Magenta/Violet -> Crimson Red -> Hot Orange -> Bright Yellow (ZERO green!)
HEATMAP_LUT_FIRE = _build_lut_from_stops(
    [
        (0, (120, 20, 90)),     # Deep violet-magenta
        (65, (85, 25, 195)),    # Magenta-crimson
        (135, (35, 55, 240)),   # Vivid red
        (200, (18, 135, 255)),  # Hot orange
        (255, (145, 245, 255)), # Bright warm yellow
    ]
)

# 2. Plasma: Indigo -> Purple -> Hot Pink -> Orange -> Yellow (ZERO green!)
HEATMAP_LUT_PLASMA = _build_lut_from_stops(
    [
        (0, (135, 15, 45)),     # Deep indigo
        (75, (175, 25, 145)),   # Electric purple
        (150, (115, 55, 235)),  # Hot pink-coral
        (210, (45, 145, 255)),  # Warm amber
        (255, (90, 245, 255)),  # Bright yellow
    ]
)

# 3. Cool-Hot: Cobalt Blue -> Violet -> Magenta -> Bright Red (ZERO green!)
HEATMAP_LUT_COBALT = _build_lut_from_stops(
    [
        (0, (190, 80, 20)),     # Cobalt blue
        (85, (235, 130, 55)),   # Bright blue
        (165, (200, 45, 190)),  # Vivid magenta
        (225, (60, 45, 245)),   # Vivid red
        (255, (180, 225, 255)), # Hot white-gold peak
    ]
)


def _apply_green_free_colormap(heat_u8: np.ndarray, palette: str = "fire") -> np.ndarray:
    lut_map = {
        "fire": HEATMAP_LUT_FIRE,
        "plasma": HEATMAP_LUT_PLASMA,
        "cobalt": HEATMAP_LUT_COBALT,
    }
    lut = lut_map.get(palette, HEATMAP_LUT_FIRE)
    bgr_3ch = cv2.cvtColor(heat_u8, cv2.COLOR_GRAY2BGR)
    return cv2.LUT(bgr_3ch, lut)


# Precomputed legend gradient bars per palette (avoids rebuilding every render)
_LEGEND_BAR_W, _LEGEND_BAR_H = 120, 8
_LEGEND_GRAD = np.repeat(np.linspace(0, 255, _LEGEND_BAR_W, dtype=np.uint8)[None, :], _LEGEND_BAR_H, axis=0)
_LEGEND_BARS = {
    pal: _apply_green_free_colormap(_LEGEND_GRAD, palette=pal)
    for pal in ("fire", "plasma", "cobalt")
}


def draw_bwf_court_canvas() -> np.ndarray:
    """Draw a clean top-down 2D BWF badminton court diagram (BGR) anchored to outer white lines (6.10m x 13.40m)."""
    canvas = np.full((CANVAS_H, CANVAS_W, 3), (36, 46, 36), dtype=np.uint8)

    # Full court background inside outer white boundary [0.0, 6.10] x [0.0, 13.40]
    tl_outer = _meters_to_canvas(0.0, 0.0)
    br_outer = _meters_to_canvas(FULL_COURT_WIDTH_M, SINGLES_COURT_LENGTH_M)
    cv2.rectangle(canvas, tl_outer, br_outer, (54, 108, 48), -1)

    # Inner singles court area [0.46, 5.64] x [0.0, 13.40] (slightly brighter matte BWF green)
    tl_s = _meters_to_canvas(SIDE_TRAM_M, 0.0)
    br_s = _meters_to_canvas(FULL_COURT_WIDTH_M - SIDE_TRAM_M, SINGLES_COURT_LENGTH_M)
    cv2.rectangle(canvas, tl_s, br_s, (64, 124, 56), -1)

    line_col = (245, 248, 245)
    inner_line = (195, 218, 195)

    # Inner singles sidelines (0.46 m inside outer white sidelines)
    cv2.line(canvas, tl_s, _meters_to_canvas(SIDE_TRAM_M, SINGLES_COURT_LENGTH_M), inner_line, 1, cv2.LINE_AA)
    cv2.line(canvas, _meters_to_canvas(FULL_COURT_WIDTH_M - SIDE_TRAM_M, 0.0), br_s, inner_line, 1, cv2.LINE_AA)

    # Doubles long service lines (0.76 m inside baselines, spanning full outer width)
    for y_l in (0.76, SINGLES_COURT_LENGTH_M - 0.76):
        cv2.line(
            canvas,
            _meters_to_canvas(0.0, y_l),
            _meters_to_canvas(FULL_COURT_WIDTH_M, y_l),
            inner_line,
            1,
            cv2.LINE_AA,
        )

    # Short service lines (1.98 m from net on each side, spanning full outer width)
    y_short_far = NET_Y_M - 1.98
    y_short_near = NET_Y_M + 1.98
    cv2.line(canvas, _meters_to_canvas(0.0, y_short_far), _meters_to_canvas(FULL_COURT_WIDTH_M, y_short_far), line_col, 1, cv2.LINE_AA)
    cv2.line(canvas, _meters_to_canvas(0.0, y_short_near), _meters_to_canvas(FULL_COURT_WIDTH_M, y_short_near), line_col, 1, cv2.LINE_AA)

    # Center service lines
    mid_x = FULL_COURT_WIDTH_M / 2.0
    cv2.line(canvas, _meters_to_canvas(mid_x, 0.0), _meters_to_canvas(mid_x, y_short_far), line_col, 1, cv2.LINE_AA)
    cv2.line(canvas, _meters_to_canvas(mid_x, y_short_near), _meters_to_canvas(mid_x, SINGLES_COURT_LENGTH_M), line_col, 1, cv2.LINE_AA)

    # Outer white boundary covering the entire court (bold — matches 4 trained corners)
    cv2.rectangle(canvas, tl_outer, br_outer, line_col, 2, cv2.LINE_AA)

    # Net line (crisp white-silver with subtle posts outside outer sidelines)
    cv2.line(
        canvas,
        _meters_to_canvas(-0.18, NET_Y_M),
        _meters_to_canvas(FULL_COURT_WIDTH_M + 0.18, NET_Y_M),
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )

    # Subtle zone labels
    cv2.putText(canvas, "SAN TREN (FAR)", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (205, 225, 240), 1, cv2.LINE_AA)
    cv2.putText(canvas, "SAN DUOI (NEAR)", (12, CANVAS_H - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 205, 240), 1, cv2.LINE_AA)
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
        pause_if_player_out: bool = True,
        court_margin_m: float = 0.65,
    ):
        self.target_seconds = float(target_minutes) * 60.0
        self.valid_prob_thresh = valid_prob_thresh
        self.resume_frames = max(1, resume_frames)
        self.pause_frames = max(1, pause_frames)
        self.ema_alpha = ema_alpha
        self.require_player_in_court = require_player_in_court
        self.pause_if_player_out = pause_if_player_out
        self.court_margin_m = float(court_margin_m)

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
        self.far_grid = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        self.near_grid = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        self.trajectory_log: List[Dict] = []
        # O(1) incremental zone counters: [samples, front, mid, back, left, center, right]
        self._far_zone_counts = [0, 0, 0, 0, 0, 0, 0]
        self._near_zone_counts = [0, 0, 0, 0, 0, 0, 0]

    def _accumulate_zone_counter(self, counts: List[int], x: float, y: float, is_far: bool) -> None:
        counts[0] += 1
        d_net = (NET_Y_M - y) if is_far else (y - NET_Y_M)
        if d_net < 2.2:
            counts[1] += 1
        elif d_net < 4.5:
            counts[2] += 1
        else:
            counts[3] += 1

        if x < FULL_COURT_WIDTH_M / 3.0:
            counts[4] += 1
        elif x < 2.0 * FULL_COURT_WIDTH_M / 3.0:
            counts[5] += 1
        else:
            counts[6] += 1

    def _is_point_in_court_bounds(self, pt_m: Tuple[float, float]) -> bool:
        x_m, y_m = pt_m
        mx = self.court_margin_m
        my = self.court_margin_m + 0.15
        return (-mx <= x_m <= FULL_COURT_WIDTH_M + mx) and (-my <= y_m <= SINGLES_COURT_LENGTH_M + my)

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
            reason = "Không nhận diện được sân"
        elif pred.valid_prob < self.valid_prob_thresh:
            if not (strong_corners and pred.valid_prob >= 0.15):
                raw_valid = False
                reason = f"Replay / Chuyển góc máy (p={pred.valid_prob:.2f})"

        # --- Layer 2: Geometric sanity check (convex trapezoid) ---
        if raw_valid and pred.court_corners is not None:
            ok_geo, geo_reason = validate_court_trapezoid(pred.court_corners, frame_w, frame_h)
            if not ok_geo:
                raw_valid = False
                reason = f"Góc sân không hợp lệ ({geo_reason})"

        # Smooth corners with EMA when valid (reset EMA if camera shifted abruptly)
        far_m: Optional[Tuple[float, float]] = None
        near_m: Optional[Tuple[float, float]] = None
        H_court_to_img: Optional[np.ndarray] = None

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
            H_img_to_court, H_court_to_img = compute_court_homography(self.smoothed_corners)
            if pred.far_foot is not None:
                pt = project_points(np.array([pred.far_foot], dtype=np.float32), H_img_to_court)[0]
                cand = (float(pt[0]), float(pt[1]))
                if self._is_point_in_court_bounds(cand) and cand[1] <= NET_Y_M + 0.6:
                    far_m = cand

            if pred.near_foot is not None:
                pt = project_points(np.array([pred.near_foot], dtype=np.float32), H_img_to_court)[0]
                cand = (float(pt[0]), float(pt[1]))
                if self._is_point_in_court_bounds(cand) and cand[1] >= NET_Y_M - 0.6:
                    near_m = cand

            # --- Layer 3: Player-in-court check (auto-pause when player steps off court or break) ---
            if self.pause_if_player_out:
                if far_m is None and near_m is None:
                    raw_valid = False
                    reason = "VĐV rời sân / Giải lao"
                elif far_m is None:
                    raw_valid = False
                    reason = "VĐV sân trên ra ngoài sân"
                elif near_m is None:
                    raw_valid = False
                    reason = "VĐV sân dưới ra ngoài sân"
            elif self.require_player_in_court and far_m is None and near_m is None:
                raw_valid = False
                reason = "Sân trống / Giải lao"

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
                gx, gy = int(cx * GRID_SX), int(cy * GRID_SY)
                if 0 <= gx < GRID_W and 0 <= gy < GRID_H:
                    self.far_grid[gy, gx] += dt_seconds
                self._accumulate_zone_counter(self._far_zone_counts, far_m[0], far_m[1], is_far=True)

            if near_m is not None:
                cx, cy = _meters_to_canvas(near_m[0], near_m[1])
                gx, gy = int(cx * GRID_SX), int(cy * GRID_SY)
                if 0 <= gx < GRID_W and 0 <= gy < GRID_H:
                    self.near_grid[gy, gx] += dt_seconds
                self._accumulate_zone_counter(self._near_zone_counts, near_m[0], near_m[1], is_far=False)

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
            H_court_to_img=H_court_to_img if self.is_recording else None,
        )

    def render_heatmap(
        self,
        mode: str = "both",
        blur_sigma: float = 18.0,
        alpha: float = 0.78,
        cur_far_m: Optional[Tuple[float, float]] = None,
        cur_near_m: Optional[Tuple[float, float]] = None,
        palette: str = "fire",
    ) -> np.ndarray:
        """Render top-down court heatmap image (BGR) using green-free high-contrast palette."""
        if mode == "far":
            grid = self.far_grid
        elif mode == "near":
            grid = self.near_grid
        else:
            grid = self.far_grid + self.near_grid

        vis = self.court_base.copy()

        if float(grid.max()) > 1e-6:
            # Fast Gaussian KDE directly on 1/4-res grid (zero downsampling cost)
            q_sigma = max(1.0, blur_sigma * GRID_SCALE)
            ksize = int(q_sigma * 6) | 1
            density_small = cv2.GaussianBlur(
                grid, (ksize, ksize), sigmaX=q_sigma, sigmaY=q_sigma
            )
            # Gamma compression + colormap at 1/4 res, then upscale once
            norm_small = density_small * (1.0 / (float(density_small.max()) + 1e-8))
            np.power(norm_small, 0.70, out=norm_small)

            heat_u8_small = np.clip(norm_small * 255.0, 0, 255).astype(np.uint8)
            colored_small = _apply_green_free_colormap(heat_u8_small, palette=palette)
            colored = cv2.resize(colored_small, (CANVAS_W, CANVAS_H), interpolation=cv2.INTER_LINEAR)

            # Smooth opacity ramp blended in C++ via cv2.blendLinear (SIMD-accelerated)
            mask_small = (np.clip((norm_small - 0.05) * (1.0 / 0.95), 0.0, 1.0) * alpha).astype(np.float32)
            mask_f = cv2.resize(mask_small, (CANVAS_W, CANVAS_H), interpolation=cv2.INTER_LINEAR)
            vis = cv2.blendLinear(colored, self.court_base, mask_f, 1.0 - mask_f)

        # Overlay live player dots (compact, borderless, anti-aliased)
        if cur_far_m is not None and mode in ("both", "far"):
            cx, cy = _meters_to_canvas(cur_far_m[0], cur_far_m[1])
            if 0 <= cx < CANVAS_W and 0 <= cy < CANVAS_H:
                cv2.circle(vis, (cx, cy), 4, (248, 189, 56), -1, cv2.LINE_AA)  # Electric sky cyan

        if cur_near_m is not None and mode in ("both", "near"):
            cx, cy = _meters_to_canvas(cur_near_m[0], cur_near_m[1])
            if 0 <= cx < CANVAS_W and 0 <= cy < CANVAS_H:
                cv2.circle(vis, (cx, cy), 4, (215, 110, 250), -1, cv2.LINE_AA)  # Vivid magenta

        # Draw compact intensity legend bar at bottom right (precomputed LUT bar)
        bx0 = CANVAS_W - _LEGEND_BAR_W - 14
        by0 = CANVAS_H - 16
        vis[by0 : by0 + _LEGEND_BAR_H, bx0 : bx0 + _LEGEND_BAR_W] = _LEGEND_BARS.get(palette, _LEGEND_BARS["fire"])
        cv2.rectangle(vis, (bx0 - 1, by0 - 1), (bx0 + _LEGEND_BAR_W, by0 + _LEGEND_BAR_H), (210, 220, 230), 1)
        cv2.putText(vis, "Thap", (bx0 - 34, by0 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (200, 210, 220), 1, cv2.LINE_AA)
        cv2.putText(vis, "Cao", (bx0 + _LEGEND_BAR_W - 20, by0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (245, 245, 245), 1, cv2.LINE_AA)

        return vis

    def compute_zone_stats(self) -> Dict[str, Dict[str, float]]:
        """Compute % of time spent in Front / Mid / Back and Left / Center / Right zones in O(1)."""
        def _stats_from_counts(counts: List[int]) -> Dict[str, float]:
            n = counts[0]
            if n == 0:
                return {"samples": 0, "front_pct": 0.0, "mid_pct": 0.0, "back_pct": 0.0, "left_pct": 0.0, "center_pct": 0.0, "right_pct": 0.0}
            inv = 100.0 / float(n)
            return {
                "samples": n,
                "front_pct": round(counts[1] * inv, 1),
                "mid_pct": round(counts[2] * inv, 1),
                "back_pct": round(counts[3] * inv, 1),
                "left_pct": round(counts[4] * inv, 1),
                "center_pct": round(counts[5] * inv, 1),
                "right_pct": round(counts[6] * inv, 1),
            }

        return {
            "summary": {
                "active_seconds": round(self.active_seconds, 2),
                "paused_seconds": round(self.paused_seconds, 2),
                "recorded_frames": self.recorded_frames,
                "paused_frames": self.paused_frames,
            },
            "far_player": _stats_from_counts(self._far_zone_counts),
            "near_player": _stats_from_counts(self._near_zone_counts),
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
