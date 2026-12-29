"""Merge multiple teammate datasets (images/ + annotations.json) safely without ID collisions.

Usage:
    python module1_dataset/merge_datasets.py --inputs data/dataset data/dataset_tv1 data/dataset_tv2 --out data/dataset_all
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List

KEYPOINTS_SCHEMA = [
    "court_tl",
    "court_tr",
    "court_br",
    "court_bl",
    "player_far_foot",
    "player_near_foot",
]


def merge_datasets(input_dirs: List[Path], out_dir: Path, reviewed_only: bool = False) -> None:
    out_img_dir = out_dir / "images"
    out_img_dir.mkdir(parents=True, exist_ok=True)

    merged_samples: List[Dict] = []
    used_ids = set()
    skipped_missing = 0
    per_source_counts = Counter()

    for idx, src_dir in enumerate(input_dirs):
        ann_path = src_dir / "annotations.json"
        if not ann_path.exists():
            print(f"[Bo qua] Khong tim thay annotations.json trong: {src_dir}")
            continue

        with ann_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        samples = data.get("samples", [])
        prefix = src_dir.name.replace(" ", "_")

        added_here = 0
        for s in samples:
            if reviewed_only and not s.get("reviewed", False):
                continue

            src_img = src_dir / s["image"]
            if not src_img.exists():
                skipped_missing += 1
                continue

            sample_id = str(s["id"])
            # Prevent filename/ID collision across teammates
            if sample_id in used_ids:
                sample_id = f"{prefix}_{sample_id}"
                suffix = 1
                while sample_id in used_ids:
                    sample_id = f"{prefix}_{s['id']}_{suffix}"
                    suffix += 1

            used_ids.add(sample_id)
            ext = src_img.suffix or ".jpg"
            dst_rel_img = f"images/{sample_id}{ext}"
            dst_img = out_dir / dst_rel_img

            if src_img.resolve() != dst_img.resolve():
                shutil.copy2(src_img, dst_img)

            new_sample = dict(s)
            new_sample["id"] = sample_id
            new_sample["image"] = dst_rel_img
            new_sample["contributor"] = prefix
            merged_samples.append(new_sample)
            added_here += 1

        per_source_counts[prefix] = added_here
        print(f"  + {src_dir} -> da gop {added_here} anh")

    out_ann = out_dir / "annotations.json"
    out_data = {
        "version": "1.0",
        "keypoints_schema": KEYPOINTS_SCHEMA,
        "samples": merged_samples,
    }
    with out_ann.open("w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2, ensure_ascii=False)

    valid_cnt = sum(1 for s in merged_samples if s.get("is_court_valid"))
    neg_cnt = len(merged_samples) - valid_cnt
    print("\n=== TONG KET GOP DATASET ===")
    print(f"  Thu muc dich : {out_dir}")
    print(f"  Tong so anh  : {len(merged_samples)} (San hop le: {valid_cnt} | Replay/Am: {neg_cnt})")
    if skipped_missing:
        print(f"  Bo qua (thieu anh): {skipped_missing}")
    print(f"  Buoc tiep theo: python module2_model/train.py --dataset \"{out_dir}\" --epochs 60 --batch-size 32")


def main():
    parser = argparse.ArgumentParser(description="Merge multiple teammate badminton datasets safely.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="List of dataset directories containing annotations.json and images/",
    )
    parser.add_argument(
        "--out",
        default="data/dataset_merged",
        help="Output merged dataset directory",
    )
    parser.add_argument(
        "--reviewed-only",
        action="store_true",
        help="Only include samples marked reviewed=True",
    )
    args = parser.parse_args()
    merge_datasets([Path(p) for p in args.inputs], Path(args.out), reviewed_only=args.reviewed_only)


if __name__ == "__main__":
    main()
