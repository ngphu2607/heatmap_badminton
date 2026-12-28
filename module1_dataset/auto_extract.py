"""Auto-extract frames from a badminton singles video and pre-label court + player feet.

Usage:
    python module1_dataset/auto_extract.py --video data/raw_videos/match1.mp4 --out data/dataset --num-frames 400
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Allow running as `python module1_dataset/auto_extract.py` from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from module1_dataset.geometry_utils import (
    build_half_court_masks,
    detect_singles_feet,
    draw_court_overlay,
    frame_similarity_to_bg,
    validate_court_trapezoid,
)

KEYPOINTS_SCHEMA = [
    "court_tl",
    "court_tr",
    "court_br",
    "court_bl",
    "player_far_foot",
    "player_near_foot",
]


def resize_keep_aspect(frame: np.ndarray, max_width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / float(w)
    new_w = max_width
    new_h = int(round(h * scale))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def compute_display_scale(w: int, h: int, max_w: int = 1280, max_h: int = 720) -> float:
    return min(1.0, max_w / float(w), max_h / float(h))


def select_court_corners_interactive(
    cap: cv2.VideoCapture,
    max_width: int,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Let user scrub to a clear live-play frame and click 4 singles court corners.

    Returns (corners_4x2, reference_frame_resized, ref_frame_idx).
    """
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    min_frame = max(0, start_frame)
    max_frame = min(total_frames - 1, end_frame if end_frame is not None else total_frames - 1)
    frame_idx = min(min_frame + int(fps * 2), max_frame)

    corners: List[Tuple[float, float]] = []
    cur_frame: Optional[np.ndarray] = None
    disp_scale = 1.0
    status_msg = "Click 4 goc san DON: 1:TL -> 2:TR -> 3:BR -> 4:BL"

    def load_frame(idx: int) -> np.ndarray:
        idx = max(0, min(total_frames - 1, idx))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frm = cap.read()
        if not ok or frm is None:
            raise RuntimeError(f"Cannot read frame {idx} from video.")
        return resize_keep_aspect(frm, max_width)

    cur_frame = load_frame(frame_idx)
    h, w = cur_frame.shape[:2]
    disp_scale = compute_display_scale(w, h)

    win_name = "Step 1: Chon 4 goc san DON (TL->TR->BR->BL)"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    def on_mouse(event, x, y, flags, param):
        nonlocal status_msg
        if event == cv2.EVENT_LBUTTONDOWN and len(corners) < 4:
            orig_x = x / disp_scale
            orig_y = y / disp_scale
            corners.append((orig_x, orig_y))
            if len(corners) == 4:
                ok_geo, reason = validate_court_trapezoid(
                    np.array(corners, dtype=np.float32), w, h
                )
                if ok_geo:
                    status_msg = "4 goc hop le! Bam ENTER / SPACE de bat dau trich xuat."
                else:
                    status_msg = f"Canh bao hinh hoc ({reason})! Kiem tra thu tu TL->TR->BR->BL (R: lam lai)."
        elif event == cv2.EVENT_RBUTTONDOWN and corners:
            corners.pop()
            status_msg = f"Da hoan tac. Con {4 - len(corners)} goc can chon."

    cv2.setMouseCallback(win_name, on_mouse)

    while True:
        disp = cv2.resize(
            cur_frame,
            (int(round(w * disp_scale)), int(round(h * disp_scale))),
            interpolation=cv2.INTER_AREA,
        )

        if len(corners) == 4:
            disp = draw_court_overlay(disp, np.array(corners, dtype=np.float32), scale=disp_scale)
        else:
            labels = ["1:TL", "2:TR", "3:BR", "4:BL"]
            for i, (cx, cy) in enumerate(corners):
                px, py = int(round(cx * disp_scale)), int(round(cy * disp_scale))
                cv2.circle(disp, (px, py), 6, (0, 255, 100), -1, cv2.LINE_AA)
                cv2.putText(
                    disp,
                    labels[i],
                    (px + 8, py - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 100),
                    2,
                    cv2.LINE_AA,
                )

        # HUD bar
        cv2.rectangle(disp, (0, 0), (disp.shape[1], 56), (20, 20, 20), -1)
        sec = frame_idx / fps
        cv2.putText(
            disp,
            f"Frame {frame_idx}/{total_frames} ({sec:.1f}s) | {status_msg}",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            disp,
            "A/D: -/+1s | J/L: -/+10s | Chuot phai: Undo | R: Reset | ENTER/SPACE: Xac nhan | Q: Thoat",
            (10, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (180, 220, 255),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow(win_name, disp)
        key = cv2.waitKey(20) & 0xFF

        if key in (ord("q"), 27):
            cv2.destroyWindow(win_name)
            raise SystemExit("Da huy thao tac.")
        elif key == ord("r"):
            corners.clear()
            status_msg = "Da reset. Click 4 goc san DON: 1:TL -> 2:TR -> 3:BR -> 4:BL"
        elif key == ord("a"):
            frame_idx = max(0, frame_idx - int(fps))
            cur_frame = load_frame(frame_idx)
        elif key == ord("d"):
            frame_idx = min(total_frames - 1, frame_idx + int(fps))
            cur_frame = load_frame(frame_idx)
        elif key == ord("j"):
            frame_idx = max(0, frame_idx - int(fps * 10))
            cur_frame = load_frame(frame_idx)
        elif key == ord("l"):
            frame_idx = min(total_frames - 1, frame_idx + int(fps * 10))
            cur_frame = load_frame(frame_idx)
        elif key in (13, 32):  # Enter or Space
            if len(corners) == 4:
                cv2.destroyWindow(win_name)
                return np.array(corners, dtype=np.float32), cur_frame, frame_idx
            status_msg = f"Can chon du 4 goc san (hien co {len(corners)}/4)!"


def build_median_background(
    cap: cv2.VideoCapture,
    ref_frame: np.ndarray,
    court_roi_mask: np.ndarray,
    max_width: int,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    num_samples: int = 80,
) -> np.ndarray:
    """Estimate clean empty-court background via median of frames matching ref_frame."""
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    min_f = max(0, start_frame)
    max_f = min(total_frames - 1, end_frame if end_frame is not None else total_frames - 1)
    span = max(1, max_f - min_f + 1)
    sample_indices = np.linspace(min_f, max_f, num=min(num_samples, span), dtype=int)

    small_size = (160, 90)
    ref_bgr_small = cv2.GaussianBlur(
        cv2.resize(ref_frame, small_size, interpolation=cv2.INTER_AREA),
        (3, 3),
        0,
    ).astype(np.float32)
    roi_small = cv2.resize(court_roi_mask, small_size, interpolation=cv2.INTER_NEAREST)

    matched_frames: List[np.ndarray] = []

    print(f"[1/3] Dang tao anh nen san trong tu {len(sample_indices)} frame mau...")
    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frm = cap.read()
        if not ok or frm is None:
            continue
        frm = resize_keep_aspect(frm, max_width)
        sim = frame_similarity_to_bg(frm, ref_bgr_small, roi_small, small_size=small_size)
        # Strict match (>= 0.65) ensures we NEVER mix different arenas/matches into median_bg
        if sim >= 0.65:
            matched_frames.append(frm)

    if len(matched_frames) < 3:
        print("      [Canh bao] It frame cung goc may trong doan nay; dung ref_frame lam nen.")
        return ref_frame.copy()

    print(f"      Su dung {len(matched_frames)} frame cung goc may de tinh median background.")
    stack = np.stack(matched_frames, axis=0)
    median_bg = np.median(stack, axis=0).astype(np.uint8)
    return median_bg


def parse_corners_arg(corners_str: str) -> np.ndarray:
    """Parse 'x1,y1,x2,y2,x3,y3,x4,y4' (TL,TR,BR,BL) into (4, 2) float32 array."""
    parts = [p.strip() for p in corners_str.replace(";", ",").split(",") if p.strip()]
    if len(parts) != 8:
        raise ValueError(
            f"--corners can dung 8 so (x1,y1,x2,y2,x3,y3,x4,y4), nhan duoc {len(parts)} so."
        )
    vals = [float(p) for p in parts]
    return np.array(vals, dtype=np.float32).reshape(4, 2)


def load_or_init_annotations(ann_path: Path) -> Dict:
    if ann_path.exists():
        with ann_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if "samples" in data:
            return data
    return {
        "version": "1.0",
        "keypoints_schema": KEYPOINTS_SCHEMA,
        "samples": [],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Auto-extract frames and pre-label badminton singles court + player feet."
    )
    parser.add_argument("--video", required=True, help="Path to input badminton video")
    parser.add_argument("--out", default="data/dataset", help="Output dataset directory")
    parser.add_argument("--num-frames", type=int, default=400, help="Number of frames to extract")
    parser.add_argument("--max-width", type=int, default=1280, help="Max width of saved frames")
    parser.add_argument("--bg-samples", type=int, default=80, help="Frames sampled for median background")
    parser.add_argument(
        "--replay-thresh",
        type=float,
        default=0.65,
        help="Static-scene similarity threshold below which a frame is flagged as replay/negative (default: 0.65)",
    )
    parser.add_argument("--start-sec", type=float, default=0.0, help="Optional start time in seconds")
    parser.add_argument("--end-sec", type=float, default=None, help="Optional end time in seconds")
    parser.add_argument(
        "--corners",
        default=None,
        help="Headless 4 singles court corners 'x1,y1,x2,y2,x3,y3,x4,y4' (TL,TR,BR,BL) for Docker/CLI without GUI",
    )
    parser.add_argument(
        "--max-neg-ratio",
        type=float,
        default=0.30,
        help="Maximum fraction of negative (replay/camera switch) frames to keep",
    )
    parser.add_argument(
        "--video-id",
        default=None,
        help="Prefix for sample IDs (defaults to video filename stem)",
    )
    parser.add_argument(
        "--detector",
        choices=["yolo", "bgsub"],
        default="yolo",
        help="Foot auto-labeler: 'yolo' (strong Teacher AI, recommended) or 'bgsub' (pure OpenCV)",
    )
    parser.add_argument(
        "--teacher-model",
        default="yolo11m-pose.pt",
        help="Ultralytics pose model used as Teacher in Module 1 (e.g. yolo11m-pose.pt, yolo11l-pose.pt)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device for Teacher model ('cpu', '0', etc.). Defaults to auto.",
    )
    parser.add_argument("--chroma-thresh", type=float, default=16.0, help="LAB chroma foreground threshold (bgsub)")
    parser.add_argument("--luma-thresh", type=float, default=28.0, help="LAB luma foreground threshold (bgsub)")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Khong tim thay video: {video_path}")

    out_dir = Path(args.out)
    img_dir = out_dir / "images"
    debug_dir = out_dir / "debug"
    img_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    video_id = args.video_id or video_path.stem.replace(" ", "_")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Khong mo duoc video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if total_frames <= 0:
        raise RuntimeError("Video khong co frame hop le.")

    start_frame = max(0, int(round(args.start_sec * fps)))
    end_frame = (
        min(total_frames - 1, int(round(args.end_sec * fps)))
        if args.end_sec is not None
        else total_frames - 1
    )
    if start_frame >= end_frame:
        raise ValueError(f"Khoang thoi gian khong hop le: start_sec={args.start_sec}, end_sec={args.end_sec}")

    # Step 1: Get 4 court corners (headless --corners for Docker, or interactive click on desktop)
    if args.corners:
        corners = parse_corners_arg(args.corners)
        ref_idx = min(start_frame + int(fps * 2), end_frame)
        cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
        ok, raw_ref = cap.read()
        if not ok or raw_ref is None:
            raise RuntimeError(f"Khong doc duoc reference frame {ref_idx}.")
        ref_frame = resize_keep_aspect(raw_ref, args.max_width)
        h, w = ref_frame.shape[:2]
        ok_geo, reason = validate_court_trapezoid(corners, w, h)
        if not ok_geo:
            print(f"[Canh bao] 4 goc --corners co hinh hoc bat thuong ({reason}).")
    else:
        corners, ref_frame, _ = select_court_corners_interactive(
            cap, args.max_width, start_frame=start_frame, end_frame=end_frame
        )
        h, w = ref_frame.shape[:2]

    far_mask, near_mask, court_roi_mask = build_half_court_masks(corners, h, w)

    # Optional: Initialize strong Teacher AI labeler (Module 1 ONLY)
    teacher = None
    if args.detector == "yolo":
        from module1_dataset.teacher_labeler import YoloPoseTeacherLabeler

        print(f"[Teacher] Dang tai model {args.teacher_model} de tu dong gan nhan chan VDV...")
        teacher = YoloPoseTeacherLabeler(model_name=args.teacher_model, device=args.device)

    # Step 2: Build clean empty-court median background
    median_bg = build_median_background(
        cap,
        ref_frame,
        court_roi_mask,
        args.max_width,
        start_frame=start_frame,
        end_frame=end_frame,
        num_samples=args.bg_samples,
    )
    bg_preview_path = debug_dir / f"median_bg_{video_id}.jpg"
    cv2.imwrite(str(bg_preview_path), median_bg)
    print(f"      Da luu anh nen san trong kiem tra tai: {bg_preview_path}")

    bg_lab = cv2.cvtColor(median_bg, cv2.COLOR_BGR2LAB).astype(np.float32)
    small_size = (160, 90)
    bg_bgr_small = cv2.GaussianBlur(
        cv2.resize(median_bg, small_size, interpolation=cv2.INTER_AREA),
        (3, 3),
        0,
    ).astype(np.float32)
    roi_small = cv2.resize(court_roi_mask, small_size, interpolation=cv2.INTER_NEAREST)

    # Step 3: Extract frames & auto pre-label
    ann_path = out_dir / "annotations.json"
    dataset = load_or_init_annotations(ann_path)
    existing_ids = {s["id"] for s in dataset["samples"]}

    # Oversample slightly to allow capping excessive replay frames
    span_frames = max(1, end_frame - start_frame + 1)
    candidate_count = min(span_frames, int(args.num_frames * 1.4))
    candidate_indices = np.linspace(start_frame, end_frame, num=candidate_count, dtype=int)

    max_neg_frames = int(round(args.num_frames * args.max_neg_ratio))
    max_pos_frames = args.num_frames - max_neg_frames

    pos_added = 0
    neg_added = 0
    empty_court_count = 0

    print(f"[2/3] Dang trich xuat va tu dong gan nhan toi da {args.num_frames} frame...")
    for idx in candidate_indices:
        if pos_added + neg_added >= args.num_frames:
            break

        sample_id = f"{video_id}_{int(idx):06d}"
        if sample_id in existing_ids:
            continue

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frm = cap.read()
        if not ok or frm is None:
            continue
        frm = resize_keep_aspect(frm, args.max_width)

        sim = frame_similarity_to_bg(frm, bg_bgr_small, roi_small, small_size=small_size)
        is_valid = sim >= args.replay_thresh

        if not is_valid:
            if neg_added >= max_neg_frames:
                continue
            sample = {
                "id": sample_id,
                "image": f"images/{sample_id}.jpg",
                "video_source": video_path.name,
                "frame_idx": int(idx),
                "width": w,
                "height": h,
                "is_court_valid": False,
                "reviewed": False,
                "auto_reason": f"replay_sim_{sim:.2f}",
                "court_corners": None,
                "player_far_foot": None,
                "player_near_foot": None,
            }
            neg_added += 1
        else:
            if pos_added >= max_pos_frames and neg_added < max_neg_frames:
                # Still keep positive if we're near the end of candidates
                pass
            if teacher is not None:
                far_foot, near_foot = teacher.detect_singles_feet(frm, corners)
            else:
                far_foot, near_foot = detect_singles_feet(
                    frm,
                    bg_lab,
                    far_mask,
                    near_mask,
                    chroma_thresh=args.chroma_thresh,
                    luma_thresh=args.luma_thresh,
                )
            if far_foot is None and near_foot is None:
                auto_reason = "empty_court_or_break"
                empty_court_count += 1
            elif far_foot is None or near_foot is None:
                auto_reason = "partial_player_detected"
            else:
                auto_reason = "ok"

            sample = {
                "id": sample_id,
                "image": f"images/{sample_id}.jpg",
                "video_source": video_path.name,
                "frame_idx": int(idx),
                "width": w,
                "height": h,
                "is_court_valid": True,
                "reviewed": False,
                "auto_reason": auto_reason,
                "court_corners": [[round(float(c[0]), 2), round(float(c[1]), 2)] for c in corners],
                "player_far_foot": [round(far_foot[0], 2), round(far_foot[1], 2)] if far_foot else None,
                "player_near_foot": [round(near_foot[0], 2), round(near_foot[1], 2)] if near_foot else None,
            }
            pos_added += 1

        cv2.imwrite(str(img_dir / f"{sample_id}.jpg"), frm, [cv2.IMWRITE_JPEG_QUALITY, 92])
        dataset["samples"].append(sample)
        existing_ids.add(sample_id)

        done = pos_added + neg_added
        if done % 50 == 0 or done == args.num_frames:
            print(f"      Tien do: {done}/{args.num_frames} (San hop le: {pos_added} | Replay/Am: {neg_added})")

    cap.release()

    with ann_path.open("w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print("[3/3] Hoan tat!")
    print(f"      - Tong mau moi them: {pos_added + neg_added} (San hop le: {pos_added}, trong do san trong/nghi: {empty_court_count}; Replay/Am: {neg_added})")
    print(f"      - File nhan da luu: {ann_path}")
    print(f"      - Buoc tiep theo: python module1_dataset/review_tool.py --dataset {out_dir} --unreviewed-only")


if __name__ == "__main__":
    main()
