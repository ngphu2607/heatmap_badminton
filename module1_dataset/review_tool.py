"""Fast keyboard + mouse review tool for badminton singles dataset.

Usage:
    python module1_dataset/review_tool.py --dataset data/dataset --unreviewed-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from module1_dataset.geometry_utils import draw_court_overlay

CORNER_NAMES = ["1:TL (Tren-Trai)", "2:TR (Tren-Phai)", "3:BR (Duoi-Phai)", "4:BL (Duoi-Trai)"]


def compute_display_scale(w: int, h: int, max_w: int = 1280, max_h: int = 720) -> float:
    return min(1.0, max_w / float(w), max_h / float(h))


def save_dataset(ann_path: Path, dataset: Dict) -> None:
    tmp_path = ann_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
    tmp_path.replace(ann_path)


def main():
    parser = argparse.ArgumentParser(description="Fast review & correction tool for pre-labeled dataset.")
    parser.add_argument("--dataset", default="data/dataset", help="Dataset directory containing annotations.json")
    parser.add_argument("--unreviewed-only", action="store_true", help="Only show samples not yet reviewed")
    parser.add_argument("--start", type=int, default=0, help="Start index in the filtered sample list")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    ann_path = dataset_dir / "annotations.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"Khong tim thay {ann_path}. Hay chay auto_extract.py truoc.")

    with ann_path.open("r", encoding="utf-8") as f:
        dataset = json.load(f)

    all_samples: List[Dict] = dataset.get("samples", [])
    if not all_samples:
        print("Dataset trong, khong co anh de duyet.")
        return

    # Maintain list of indices into `all_samples`
    view_indices = [
        i for i, s in enumerate(all_samples)
        if (not args.unreviewed_only) or (not s.get("reviewed", False))
    ]
    if not view_indices:
        print("Tat ca cac anh trong dataset da duoc duyet!")
        return

    pos = max(0, min(len(view_indices) - 1, args.start))
    corner_edit_idx: Optional[int] = None  # None = normal foot mode; 0..3 = editing corner idx
    saved_corners_backup: Dict[str, Optional[List[List[float]]]] = {}

    win_name = "Module 1 - Duyet & Chinh Nhan Nhanh"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    state = {"scale": 1.0, "sample": all_samples[view_indices[pos]]}

    def get_last_known_corners() -> Optional[List[List[float]]]:
        for s in all_samples:
            if s.get("court_corners"):
                return [list(pt) for pt in s["court_corners"]]
        return None

    def on_mouse(event, x, y, flags, param):
        nonlocal corner_edit_idx
        sample = state["sample"]
        scale = state["scale"]
        ox = round(x / scale, 2)
        oy = round(y / scale, 2)

        if event == cv2.EVENT_LBUTTONDOWN:
            if not sample.get("is_court_valid", False):
                return
            if corner_edit_idx is not None:
                if sample.get("court_corners") is None:
                    sample["court_corners"] = get_last_known_corners() or [[0, 0]] * 4
                sample["court_corners"][corner_edit_idx] = [ox, oy]
                corner_edit_idx = None
            else:
                sample["player_far_foot"] = [ox, oy]
        elif event == cv2.EVENT_RBUTTONDOWN:
            if not sample.get("is_court_valid", False):
                return
            sample["player_near_foot"] = [ox, oy]

    cv2.setMouseCallback(win_name, on_mouse)

    while 0 <= pos < len(view_indices):
        sample_idx = view_indices[pos]
        sample = all_samples[sample_idx]
        state["sample"] = sample

        img_path = dataset_dir / sample["image"]
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[Canh bao] Khong doc duoc anh: {img_path}, bo qua.")
            pos += 1
            continue

        h, w = img.shape[:2]
        scale = compute_display_scale(w, h)
        state["scale"] = scale

        while True:
            disp = cv2.resize(
                img,
                (int(round(w * scale)), int(round(h * scale))),
                interpolation=cv2.INTER_AREA,
            )

            is_valid = sample.get("is_court_valid", False)
            if is_valid:
                corners = sample.get("court_corners")
                far_foot = sample.get("player_far_foot")
                near_foot = sample.get("player_near_foot")
                disp = draw_court_overlay(
                    disp,
                    np.array(corners, dtype=np.float32) if corners else None,
                    tuple(far_foot) if far_foot else None,
                    tuple(near_foot) if near_foot else None,
                    scale=scale,
                )
            else:
                # Tint border red for Negative / Replay frame
                cv2.rectangle(disp, (4, 62), (disp.shape[1] - 4, disp.shape[0] - 4), (0, 0, 230), 4)
                cv2.putText(
                    disp,
                    "NEGATIVE / REPLAY (KHONG CO SAN)",
                    (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            # Top HUD bar
            cv2.rectangle(disp, (0, 0), (disp.shape[1], 60), (20, 20, 20), -1)
            status_tag = "VALID COURT" if is_valid else "NEGATIVE (REPLAY)"
            rev_tag = "REVIEWED" if sample.get("reviewed") else "UNREVIEWED"
            mode_tag = (
                f"EDIT CORNER {CORNER_NAMES[corner_edit_idx]}"
                if corner_edit_idx is not None
                else "Trai: Chan FAR (tren) | Phai: Chan NEAR (duoi)"
            )
            line1 = (
                f"[{pos + 1}/{len(view_indices)}] {sample['id']} | {status_tag} | "
                f"{rev_tag} | auto: {sample.get('auto_reason', '')}"
            )
            line2 = f"{mode_tag} || SPACE: Duyet+Tiep | N: Replay | X: Xoa chan | 1-4: Sua goc | D: Xoa anh | B: Lui | Q: Thoat"

            color1 = (80, 255, 120) if sample.get("reviewed") else (255, 255, 255)
            cv2.putText(disp, line1, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color1, 1, cv2.LINE_AA)
            cv2.putText(disp, line2, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 220, 255), 1, cv2.LINE_AA)

            cv2.imshow(win_name, disp)
            key = cv2.waitKey(20) & 0xFF

            if key in (ord("q"), 27):  # Q or Esc
                save_dataset(ann_path, dataset)
                cv2.destroyAllWindows()
                _print_summary(all_samples)
                return

            elif key in (32, 13):  # Space or Enter -> Approve & Next
                sample["reviewed"] = True
                corner_edit_idx = None
                save_dataset(ann_path, dataset)
                pos += 1
                break

            elif key == ord("n"):  # Toggle Replay / Negative
                corner_edit_idx = None
                if sample.get("is_court_valid", False):
                    saved_corners_backup[sample["id"]] = sample.get("court_corners")
                    sample["is_court_valid"] = False
                    sample["court_corners"] = None
                    sample["player_far_foot"] = None
                    sample["player_near_foot"] = None
                    sample["auto_reason"] = "manual_negative"
                else:
                    sample["is_court_valid"] = True
                    sample["court_corners"] = (
                        saved_corners_backup.get(sample["id"]) or get_last_known_corners()
                    )
                    sample["auto_reason"] = "manual_valid"
                save_dataset(ann_path, dataset)

            elif key == ord("x"):  # Clear player feet (empty court / break)
                sample["player_far_foot"] = None
                sample["player_near_foot"] = None
                sample["auto_reason"] = "manual_empty_court"
                save_dataset(ann_path, dataset)

            elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
                if sample.get("is_court_valid", False):
                    corner_edit_idx = key - ord("1")

            elif key == ord("d"):  # Delete sample completely
                corner_edit_idx = None
                removed = all_samples.pop(sample_idx)
                rem_img = dataset_dir / removed["image"]
                if rem_img.exists():
                    rem_img.unlink()
                save_dataset(ann_path, dataset)
                # Rebuild view_indices safely after pop
                view_indices = [
                    (vi - 1 if vi > sample_idx else vi)
                    for vi in view_indices
                    if vi != sample_idx
                ]
                if pos >= len(view_indices):
                    pos = max(0, len(view_indices) - 1)
                break

            elif key in (ord("b"), 81):  # Back
                corner_edit_idx = None
                pos = max(0, pos - 1)
                break

            elif key in (ord("f"), 83):  # Forward without approving
                corner_edit_idx = None
                pos = min(len(view_indices) - 1, pos + 1)
                break

    save_dataset(ann_path, dataset)
    cv2.destroyAllWindows()
    _print_summary(all_samples)


def _print_summary(samples: List[Dict]) -> None:
    total = len(samples)
    reviewed = sum(1 for s in samples if s.get("reviewed"))
    valid = sum(1 for s in samples if s.get("is_court_valid"))
    neg = total - valid
    print("\n=== TONG KET DATASET ===")
    print(f"  Tong so anh : {total}")
    print(f"  Da duyet    : {reviewed}/{total}")
    print(f"  San hop le  : {valid}")
    print(f"  Replay / Am : {neg}")


if __name__ == "__main__":
    main()
