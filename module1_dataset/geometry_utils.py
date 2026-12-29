"""Court geometry, homography, background modeling, and shadow-free foot estimation."""

from __future__ import annotations

from typing import Optional, Tuple
import cv2
import numpy as np

# Standard BWF badminton court dimensions in meters
# Model 4 corners [TL, TR, BR, BL] are trained on the outer white boundary (full court: 6.10 m x 13.40 m)
FULL_COURT_WIDTH_M = 6.10
SINGLES_COURT_WIDTH_M = 5.18
SINGLES_COURT_LENGTH_M = 13.40
SIDE_TRAM_M = (FULL_COURT_WIDTH_M - SINGLES_COURT_WIDTH_M) / 2.0  # 0.46 m per side
NET_Y_M = SINGLES_COURT_LENGTH_M / 2.0  # 6.70 m

# Canonical outer white court corners in meters: [TL, TR, BR, BL] (6.10 m x 13.40 m)
CANONICAL_COURT_CORNERS = np.array(
    [
        [0.0, 0.0],
        [FULL_COURT_WIDTH_M, 0.0],
        [FULL_COURT_WIDTH_M, SINGLES_COURT_LENGTH_M],
        [0.0, SINGLES_COURT_LENGTH_M],
    ],
    dtype=np.float32,
)
# Backward-compatible alias
CANONICAL_SINGLES_CORNERS = CANONICAL_COURT_CORNERS


def compute_court_homography(
    image_corners: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (H_img_to_court, H_court_to_img) from 4 image corners [TL, TR, BR, BL]."""
    pts_img = np.asarray(image_corners, dtype=np.float32).reshape(4, 2)
    H_img_to_court = cv2.getPerspectiveTransform(pts_img, CANONICAL_SINGLES_CORNERS)
    H_court_to_img = cv2.getPerspectiveTransform(CANONICAL_SINGLES_CORNERS, pts_img)
    return H_img_to_court, H_court_to_img


def project_points(points: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Project (N, 2) points using 3x3 homography matrix H."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(pts, H)
    return projected.reshape(-1, 2)


def validate_court_trapezoid(
    corners: np.ndarray, img_w: int, img_h: int
) -> Tuple[bool, str]:
    """Geometric sanity check that 4 corners form a valid broadcast badminton court."""
    pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    if not cv2.isContourConvex(pts):
        return False, "non_convex"

    tl, tr, br, bl = pts
    top_w = float(np.linalg.norm(tr - tl))
    bot_w = float(np.linalg.norm(br - bl))
    if top_w < 20.0 or bot_w < 30.0:
        return False, "too_small"
    if bot_w <= top_w * 0.95:
        return False, "inverted_perspective"

    area = float(cv2.contourArea(pts))
    if area < 0.03 * img_w * img_h:
        return False, "area_too_small"

    return True, "ok"


def build_half_court_masks(
    image_corners: np.ndarray, img_h: int, img_w: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build binary masks for (far_player_zone, near_player_zone, court_roi_mask).

    Uses court homography so the net split is perspective-accurate, and extends
    upward in image space to capture players' upper bodies while standing near
    the backlines.
    """
    _, H_court_to_img = compute_court_homography(image_corners)

    # Slightly expand outside singles lines so players lunging/behind baseline are caught
    far_court_m = np.array(
        [
            [-1.1, -1.6],
            [SINGLES_COURT_WIDTH_M + 1.1, -1.6],
            [SINGLES_COURT_WIDTH_M + 1.1, NET_Y_M + 0.15],
            [-1.1, NET_Y_M + 0.15],
        ],
        dtype=np.float32,
    )
    near_court_m = np.array(
        [
            [-1.1, NET_Y_M - 0.15],
            [SINGLES_COURT_WIDTH_M + 1.1, NET_Y_M - 0.15],
            [SINGLES_COURT_WIDTH_M + 1.1, SINGLES_COURT_LENGTH_M + 1.6],
            [-1.1, SINGLES_COURT_LENGTH_M + 1.6],
        ],
        dtype=np.float32,
    )
    court_roi_m = np.array(
        [
            [-0.4, -0.4],
            [SINGLES_COURT_WIDTH_M + 0.4, -0.4],
            [SINGLES_COURT_WIDTH_M + 0.4, SINGLES_COURT_LENGTH_M + 0.4],
            [-0.4, SINGLES_COURT_LENGTH_M + 0.4],
        ],
        dtype=np.float32,
    )

    far_poly = project_points(far_court_m, H_court_to_img)
    near_poly = project_points(near_court_m, H_court_to_img)
    court_poly = project_points(court_roi_m, H_court_to_img)

    # Extend top edge upward in pixels to include standing players' heads/torsos
    far_poly_ext = far_poly.copy()
    far_poly_ext[0, 1] -= img_h * 0.14
    far_poly_ext[1, 1] -= img_h * 0.14

    near_poly_ext = near_poly.copy()
    near_poly_ext[0, 1] -= img_h * 0.12
    near_poly_ext[1, 1] -= img_h * 0.12

    far_mask = np.zeros((img_h, img_w), dtype=np.uint8)
    near_mask = np.zeros((img_h, img_w), dtype=np.uint8)
    court_roi_mask = np.zeros((img_h, img_w), dtype=np.uint8)

    cv2.fillPoly(far_mask, [np.round(far_poly_ext).astype(np.int32)], 255)
    cv2.fillPoly(near_mask, [np.round(near_poly_ext).astype(np.int32)], 255)
    cv2.fillPoly(court_roi_mask, [np.round(court_poly).astype(np.int32)], 255)

    return far_mask, near_mask, court_roi_mask


def frame_similarity_to_bg(
    frame_bgr: np.ndarray,
    bg_bgr_small: np.ndarray,
    roi_mask_small: np.ndarray,
    small_size: Tuple[int, int] = (160, 90),
) -> float:
    """Robust static-camera similarity in [0, 1] using 65th-percentile pixel diff.

    Two moving players occupy <15% of pixels, so the 65th-percentile absolute BGR
    difference against the static reference/background ignores players completely,
    while replays, close-ups, and scene cuts cause >50% of pixels to change.
    """
    small = cv2.resize(frame_bgr, small_size, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (3, 3), 0).astype(np.float32)

    # Mean absolute difference across B, G, R channels per pixel (0..255)
    diff = np.mean(np.abs(small - bg_bgr_small), axis=2)

    # Exclude top 16% scoreboard strip so score updates don't lower similarity
    h_s = small_size[1]
    valid = np.ones_like(diff, dtype=bool)
    valid[: int(h_s * 0.16), :] = False

    # Weight court + surrounding arena equally (full static scene)
    p65_diff = float(np.percentile(diff[valid], 65))

    # Map p65_diff to [0, 1]: diff=0 -> 1.0, diff>=50 -> 0.0
    # Same static camera typically has p65_diff in [2, 12] -> similarity [0.76, 0.96]
    # Replay / close-up / different match typically has p65_diff > 28 -> similarity < 0.44
    sim = max(0.0, min(1.0, 1.0 - (p65_diff / 50.0)))
    return sim


def compute_shadow_free_foreground(
    frame_bgr: np.ndarray,
    bg_lab: np.ndarray,
    chroma_thresh: float = 16.0,
    luma_thresh: float = 28.0,
) -> np.ndarray:
    """Compute foreground mask in CIELAB space while suppressing floor shadows.

    Shadows darken the L channel without significantly shifting (a, b) chromaticity.
    """
    frame_lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    dL = frame_lab[:, :, 0] - bg_lab[:, :, 0]
    da = frame_lab[:, :, 1] - bg_lab[:, :, 1]
    db = frame_lab[:, :, 2] - bg_lab[:, :, 2]

    chroma_diff = np.sqrt(da * da + db * db)
    abs_dL = np.abs(dL)

    # Strong color difference (jerseys, skin, colorful shoes) -> foreground
    fg_chroma = chroma_diff > chroma_thresh

    # Strong brightness difference (white/black shirts & shoes), excluding soft shadows
    # Shadow signature: darker than bg (dL < 0), low chroma shift, moderate darkening ratio
    l_ratio = (frame_lab[:, :, 0] + 1.0) / (bg_lab[:, :, 0] + 1.0)
    is_shadow = (dL < 0) & (chroma_diff < chroma_thresh * 0.9) & (l_ratio > 0.52)
    fg_luma = (abs_dL > luma_thresh) & (~is_shadow)

    fg = np.where(fg_chroma | fg_luma, 255, 0).astype(np.uint8)

    # Morphological cleanup: remove salt noise, then bridge net/limb gaps vertically
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel_open)

    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 21))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel_close)
    return fg


def _extract_foot_from_masked_fg(
    fg_mask: np.ndarray,
    zone_mask: np.ndarray,
    min_area: float,
    max_area: float,
) -> Optional[Tuple[float, float]]:
    """Find largest player silhouette in zone_mask and estimate foot contact point."""
    masked = cv2.bitwise_and(fg_mask, zone_mask)
    contours, _ = cv2.findContours(masked, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # Filter plausible human-sized contours
    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area <= area <= max_area:
            x, y, w, h = cv2.boundingRect(cnt)
            # Reject very wide flat strips (e.g., net flicker or LED ad boards)
            if h >= w * 0.45:
                candidates.append((area, cnt))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)
    main_cnt = candidates[0][1]
    mx, my, mw, mh = cv2.boundingRect(main_cnt)

    # Merge any secondary contour directly below/above the main body (e.g., legs split by net)
    merged_mask = np.zeros_like(masked)
    cv2.drawContours(merged_mask, [main_cnt], -1, 255, thickness=cv2.FILLED)
    for area, cnt in candidates[1:4]:
        cx, cy, cw, ch = cv2.boundingRect(cnt)
        # Check horizontal alignment and reasonable vertical proximity
        horiz_overlap = min(mx + mw, cx + cw) - max(mx, cx)
        vert_gap = max(0, max(cy - (my + mh), my - (cy + ch)))
        if horiz_overlap > -mw * 0.25 and vert_gap < mh * 0.6:
            cv2.drawContours(merged_mask, [cnt], -1, 255, thickness=cv2.FILLED)

    ys, xs = np.where(merged_mask > 0)
    if len(ys) == 0:
        return None

    y_min = int(ys.min())
    y_max = int(ys.max())
    height = max(1, y_max - y_min)

    # Take bottom 10% slice of the silhouette for stable foot center estimation
    slice_top = y_max - max(3, int(height * 0.10))
    bottom_idx = ys >= slice_top
    foot_x = float(np.median(xs[bottom_idx]))
    foot_y = float(np.percentile(ys[bottom_idx], 92))
    return (foot_x, foot_y)


def detect_singles_feet(
    frame_bgr: np.ndarray,
    bg_lab: np.ndarray,
    far_mask: np.ndarray,
    near_mask: np.ndarray,
    chroma_thresh: float = 16.0,
    luma_thresh: float = 28.0,
) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
    """Auto-estimate (far_player_foot, near_player_foot) using shadow-free bg subtraction."""
    img_h, img_w = frame_bgr.shape[:2]
    fg = compute_shadow_free_foreground(
        frame_bgr, bg_lab, chroma_thresh=chroma_thresh, luma_thresh=luma_thresh
    )

    frame_area = float(img_h * img_w)
    # Far player is smaller due to perspective; near player is larger
    far_foot = _extract_foot_from_masked_fg(
        fg, far_mask, min_area=frame_area * 0.0005, max_area=frame_area * 0.08
    )
    near_foot = _extract_foot_from_masked_fg(
        fg, near_mask, min_area=frame_area * 0.0012, max_area=frame_area * 0.16
    )
    return far_foot, near_foot


def draw_court_overlay(
    image: np.ndarray,
    corners: Optional[np.ndarray],
    far_foot: Optional[Tuple[float, float]] = None,
    near_foot: Optional[Tuple[float, float]] = None,
    scale: float = 1.0,
    H_court_to_img: Optional[np.ndarray] = None,
    in_place: bool = False,
) -> np.ndarray:
    """Draw court polygon, net line, 4 corners, and 2 player foot markers on an image."""
    vis = image if in_place else image.copy()

    if corners is not None and len(corners) == 4:
        pts = np.asarray(corners, dtype=np.float32) * scale
        pts_int = np.round(pts).astype(np.int32)
        cv2.polylines(vis, [pts_int], isClosed=True, color=(56, 230, 120), thickness=1, lineType=cv2.LINE_AA)

        # Draw perspective-accurate net line
        try:
            H_c2i = H_court_to_img
            if H_c2i is None:
                _, H_c2i = compute_court_homography(np.asarray(corners, dtype=np.float32))
            net_pts_m = np.array(
                [[0.0, NET_Y_M], [FULL_COURT_WIDTH_M, NET_Y_M]], dtype=np.float32
            )
            net_pts_px = project_points(net_pts_m, H_c2i) * scale
            p1 = tuple(np.round(net_pts_px[0]).astype(int))
            p2 = tuple(np.round(net_pts_px[1]).astype(int))
            cv2.line(vis, p1, p2, (255, 220, 80), 1, cv2.LINE_AA)
        except cv2.error:
            pass

        labels = ["1:TL", "2:TR", "3:BR", "4:BL"]
        for pt, label in zip(pts_int, labels):
            cv2.circle(vis, tuple(pt), 4, (56, 230, 120), -1, cv2.LINE_AA)
            cv2.putText(
                vis,
                label,
                (int(pt[0]) + 6, int(pt[1]) - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (56, 230, 120),
                1,
                cv2.LINE_AA,
            )

    if far_foot is not None:
        fx, fy = int(round(far_foot[0] * scale)), int(round(far_foot[1] * scale))
        cv2.circle(vis, (fx, fy), 5, (248, 189, 56), -1, cv2.LINE_AA)
        cv2.putText(
            vis,
            "FAR",
            (fx + 7, fy - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (248, 189, 56),
            1,
            cv2.LINE_AA,
        )

    if near_foot is not None:
        nx, ny = int(round(near_foot[0] * scale)), int(round(near_foot[1] * scale))
        cv2.circle(vis, (nx, ny), 5, (215, 110, 250), -1, cv2.LINE_AA)
        cv2.putText(
            vis,
            "NEAR",
            (nx + 7, ny - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (215, 110, 250),
            1,
            cv2.LINE_AA,
        )

    return vis
