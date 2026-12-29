"""Teacher AI auto-labeler (Module 1 ONLY — NOT used in training or final app).

Uses a strong pre-trained pose model (e.g., YOLO11-Pose via `ultralytics`) to
extract pixel-accurate ankle/foot coordinates of the Far and Near singles players,
strictly filtered by court Homography so spectators/umpires are ignored.
"""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np

from module1_dataset.geometry_utils import (
    NET_Y_M,
    SINGLES_COURT_LENGTH_M,
    SINGLES_COURT_WIDTH_M,
    compute_court_homography,
    project_points,
)

# COCO 17-keypoint indices
LEFT_ANKLE_IDX = 15
RIGHT_ANKLE_IDX = 16


class YoloPoseTeacherLabeler:
    """High-accuracy teacher labeler using Ultralytics YOLO-Pose."""

    def __init__(
        self,
        model_name: str = "yolo11m-pose.pt",
        conf_thresh: float = 0.25,
        kpt_conf_thresh: float = 0.30,
        device: Optional[str] = None,
    ):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Can cai dat 'ultralytics' de dung Teacher AI tu dong gan nhan:\n"
                "    pip install ultralytics\n"
                "Hoac chay voi --detector bgsub de dung OpenCV thuan."
            ) from exc

        self.model = YOLO(model_name)
        self.conf_thresh = conf_thresh
        self.kpt_conf_thresh = kpt_conf_thresh
        self.device = device

    def detect_singles_feet(
        self,
        frame_bgr: np.ndarray,
        court_corners: np.ndarray,
    ) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
        """Return (far_player_foot, near_player_foot) in image pixels."""
        H_img_to_court, _ = compute_court_homography(court_corners)

        predict_kwargs = {
            "source": frame_bgr,
            "conf": self.conf_thresh,
            "verbose": False,
        }
        if self.device is not None:
            predict_kwargs["device"] = self.device

        results = self.model.predict(**predict_kwargs)
        if not results:
            return None, None

        res = results[0]
        if res.boxes is None or len(res.boxes) == 0:
            return None, None

        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        boxes_conf = res.boxes.conf.cpu().numpy()
        kpts_data = (
            res.keypoints.data.cpu().numpy()
            if (res.keypoints is not None and res.keypoints.data is not None)
            else None
        )

        # Court bounds in meters (with generous margin for lunges & behind-baseline shots)
        x_min_m, x_max_m = -1.25, SINGLES_COURT_WIDTH_M + 1.25
        y_min_m, y_max_m = -1.80, SINGLES_COURT_LENGTH_M + 1.80

        far_candidates = []   # (dist_to_half_center, -conf, (fx, fy))
        near_candidates = []  # (dist_to_half_center, -conf, (fx, fy))

        far_center = np.array([SINGLES_COURT_WIDTH_M / 2.0, NET_Y_M / 2.0], dtype=np.float32)
        near_center = np.array(
            [SINGLES_COURT_WIDTH_M / 2.0, NET_Y_M + (SINGLES_COURT_LENGTH_M - NET_Y_M) / 2.0],
            dtype=np.float32,
        )

        for i in range(len(boxes_xyxy)):
            x1, y1, x2, y2 = boxes_xyxy[i]
            det_conf = float(boxes_conf[i])
            foot_px = self._extract_foot_from_person(
                (x1, y1, x2, y2),
                kpts_data[i] if kpts_data is not None and i < len(kpts_data) else None,
            )

            # Project foot into real court meters
            court_pt = project_points(np.array([foot_px], dtype=np.float32), H_img_to_court)[0]
            cx, cy = float(court_pt[0]), float(court_pt[1])

            # Reject spectators, umpires, coaches outside the court zone
            if not (x_min_m <= cx <= x_max_m and y_min_m <= cy <= y_max_m):
                continue

            if cy < NET_Y_M:
                dist = float(np.linalg.norm(court_pt - far_center))
                far_candidates.append((dist, -det_conf, foot_px))
            else:
                dist = float(np.linalg.norm(court_pt - near_center))
                near_candidates.append((dist, -det_conf, foot_px))

        far_foot = min(far_candidates, key=lambda t: (t[0], t[1]))[2] if far_candidates else None
        near_foot = min(near_candidates, key=lambda t: (t[0], t[1]))[2] if near_candidates else None
        return far_foot, near_foot

    def _extract_foot_from_person(
        self,
        box_xyxy: Tuple[float, float, float, float],
        person_kpts: Optional[np.ndarray],
    ) -> Tuple[float, float]:
        """Use midpoint of visible ankles; fallback to single ankle or bbox bottom-center."""
        if person_kpts is not None and person_kpts.shape[0] > RIGHT_ANKLE_IDX:
            la = person_kpts[LEFT_ANKLE_IDX]   # [x, y, conf]
            ra = person_kpts[RIGHT_ANKLE_IDX]  # [x, y, conf]
            la_ok = float(la[2]) >= self.kpt_conf_thresh and la[0] > 0 and la[1] > 0
            ra_ok = float(ra[2]) >= self.kpt_conf_thresh and ra[0] > 0 and ra[1] > 0

            if la_ok and ra_ok:
                # Slight downward offset (half shoe height ~ 2% of bbox height) to hit floor contact
                bh = max(1.0, float(box_xyxy[3] - box_xyxy[1]))
                fx = float((la[0] + ra[0]) * 0.5)
                fy = float((la[1] + ra[1]) * 0.5 + bh * 0.025)
                return (fx, fy)
            if la_ok:
                bh = max(1.0, float(box_xyxy[3] - box_xyxy[1]))
                return (float(la[0]), float(la[1] + bh * 0.025))
            if ra_ok:
                bh = max(1.0, float(box_xyxy[3] - box_xyxy[1]))
                return (float(ra[0]), float(ra[1] + bh * 0.025))

        # Fallback: bottom-center of bounding box (e.g. ankles hidden behind net)
        x1, y1, x2, y2 = box_xyxy
        return (float((x1 + x2) * 0.5), float(y2))
