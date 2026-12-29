"""PyTorch Dataset and badminton-specific augmentations for BadmintonMultiKeypointNet."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from module2_model.model import (
    HEATMAP_H,
    HEATMAP_W,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_H,
    INPUT_W,
    NUM_KEYPOINTS,
)


def _extract_6_points(sample: Dict) -> List[Optional[Tuple[float, float]]]:
    """Extract [TL, TR, BR, BL, far_foot, near_foot] from an annotation sample."""
    if not sample.get("is_court_valid", False):
        return [None] * NUM_KEYPOINTS

    corners = sample.get("court_corners")
    pts: List[Optional[Tuple[float, float]]] = []
    if corners and len(corners) == 4:
        for c in corners:
            pts.append((float(c[0]), float(c[1])) if c is not None else None)
    else:
        pts.extend([None, None, None, None])

    far_f = sample.get("player_far_foot")
    near_f = sample.get("player_near_foot")
    pts.append((float(far_f[0]), float(far_f[1])) if far_f is not None else None)
    pts.append((float(near_f[0]), float(near_f[1])) if near_f is not None else None)
    return pts


def _draw_gaussian_heatmap(
    hm_h: int, hm_w: int, cx: float, cy: float, sigma: float = 2.0
) -> np.ndarray:
    """Create a 2D Gaussian heatmap with exact peak = 1.0."""
    xs = np.arange(hm_w, dtype=np.float32)[None, :]
    ys = np.arange(hm_h, dtype=np.float32)[:, None]
    g = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * sigma * sigma))
    peak = float(g.max())
    if peak > 1e-6:
        g /= peak
    return g


def preprocess_bgr_for_model(img_bgr: np.ndarray) -> np.ndarray:
    """Resize BGR image to (INPUT_W, INPUT_H), convert to RGB, ImageNet-normalize -> CHW float32."""
    resized = cv2.resize(img_bgr, (INPUT_W, INPUT_H), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    norm = (rgb - mean) / std
    return np.transpose(norm, (2, 0, 1)).astype(np.float32)


def load_and_split_annotations(
    dataset_dir: Path,
    val_ratio: float = 0.15,
    reviewed_only: bool = False,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    """Load annotations.json and create a stratified train/val split (valid vs negative)."""
    ann_path = dataset_dir / "annotations.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"Khong tim thay file nhan: {ann_path}")

    with ann_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    samples = data.get("samples", [])
    if reviewed_only:
        samples = [s for s in samples if s.get("reviewed", False)]

    # Verify image files exist
    valid_samples = []
    neg_samples = []
    for s in samples:
        if (dataset_dir / s["image"]).exists():
            if s.get("is_court_valid", False):
                valid_samples.append(s)
            else:
                neg_samples.append(s)

    rng = random.Random(seed)
    rng.shuffle(valid_samples)
    rng.shuffle(neg_samples)

    def split_list(items: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        if len(items) <= 1:
            return items, []
        n_val = max(1, int(round(len(items) * val_ratio)))
        return items[n_val:], items[:n_val]

    tr_pos, va_pos = split_list(valid_samples)
    tr_neg, va_neg = split_list(neg_samples)

    train_list = tr_pos + tr_neg
    val_list = va_pos + va_neg
    rng.shuffle(train_list)
    rng.shuffle(val_list)
    return train_list, val_list


class BadmintonKeypointDataset(Dataset):
    """Dataset returning (image_tensor, target_heatmaps, valid_flag, raw_points_input_space)."""

    def __init__(
        self,
        dataset_dir: Path,
        samples: List[Dict],
        augment: bool = True,
        sigma: float = 2.0,
        cache_in_ram: bool = True,
    ):
        self.dataset_dir = Path(dataset_dir)
        self.samples = samples
        self.augment = augment
        self.sigma = sigma
        self.cache_in_ram = cache_in_ram
        self._cache: List[Tuple[np.ndarray, List[Optional[Tuple[float, float]]], bool]] = []

        if self.cache_in_ram:
            for sample in self.samples:
                self._cache.append(self._load_resized_sample(sample))

    def _load_resized_sample(
        self, sample: Dict
    ) -> Tuple[np.ndarray, List[Optional[Tuple[float, float]]], bool]:
        img_path = self.dataset_dir / sample["image"]
        img = cv2.imread(str(img_path))
        if img is None:
            raise RuntimeError(f"Khong doc duoc anh: {img_path}")

        orig_h, orig_w = img.shape[:2]
        pts = _extract_6_points(sample)
        is_valid = bool(sample.get("is_court_valid", False))

        img = cv2.resize(img, (INPUT_W, INPUT_H), interpolation=cv2.INTER_LINEAR)
        sx = INPUT_W / float(orig_w)
        sy = INPUT_H / float(orig_h)
        pts_scaled: List[Optional[Tuple[float, float]]] = [
            (p[0] * sx, p[1] * sy) if p is not None else None for p in pts
        ]
        return img, pts_scaled, is_valid

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        if self.cache_in_ram:
            img_base, pts_base, is_valid = self._cache[idx]
            img = img_base.copy()
            pts_scaled = list(pts_base)
        else:
            img, pts_scaled, is_valid = self._load_resized_sample(self.samples[idx])

        if self.augment:
            img, pts_scaled = self._apply_augmentations(img, pts_scaled)

        # Build 6 target heatmaps at stride 4 (48 x 80)
        heatmaps = np.zeros((NUM_KEYPOINTS, HEATMAP_H, HEATMAP_W), dtype=np.float32)
        gt_coords = np.full((NUM_KEYPOINTS, 2), -1.0, dtype=np.float32)

        if is_valid:
            for c, pt in enumerate(pts_scaled):
                if pt is None:
                    continue
                x_in, y_in = pt
                if 0.0 <= x_in < INPUT_W and 0.0 <= y_in < INPUT_H:
                    gt_coords[c, 0] = x_in
                    gt_coords[c, 1] = y_in
                    hm_x = (x_in / float(INPUT_W)) * HEATMAP_W - 0.5
                    hm_y = (y_in / float(INPUT_H)) * HEATMAP_H - 0.5
                    heatmaps[c] = _draw_gaussian_heatmap(HEATMAP_H, HEATMAP_W, hm_x, hm_y, sigma=self.sigma)

        # Normalize to RGB CHW tensor
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        std = np.array(IMAGENET_STD, dtype=np.float32)
        norm = np.transpose((rgb - mean) / std, (2, 0, 1)).astype(np.float32)

        return (
            torch.from_numpy(norm),
            torch.from_numpy(heatmaps),
            torch.tensor([1.0 if is_valid else 0.0], dtype=torch.float32),
            torch.from_numpy(gt_coords),
        )

    def _apply_augmentations(
        self,
        img: np.ndarray,
        pts: List[Optional[Tuple[float, float]]],
    ) -> Tuple[np.ndarray, List[Optional[Tuple[float, float]]]]:
        # 1. Horizontal flip (p = 0.5) — swap TL<->TR (0<->1) and BL<->BR (3<->2)
        if random.random() < 0.5:
            img = cv2.flip(img, 1)
            flipped = [
                (INPUT_W - 1.0 - p[0], p[1]) if p is not None else None for p in pts
            ]
            flipped[0], flipped[1] = flipped[1], flipped[0]
            flipped[2], flipped[3] = flipped[3], flipped[2]
            pts = flipped

        # 2. Random affine: slight scale, shift, rotation (p = 0.75)
        if random.random() < 0.75:
            angle = random.uniform(-4.0, 4.0)
            scale = random.uniform(0.86, 1.14)
            tx = random.uniform(-0.07, 0.07) * INPUT_W
            ty = random.uniform(-0.07, 0.07) * INPUT_H

            M = cv2.getRotationMatrix2D((INPUT_W * 0.5, INPUT_H * 0.5), angle, scale)
            M[0, 2] += tx
            M[1, 2] += ty

            img = cv2.warpAffine(
                img,
                M,
                (INPUT_W, INPUT_H),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
            new_pts: List[Optional[Tuple[float, float]]] = []
            for p in pts:
                if p is None:
                    new_pts.append(None)
                else:
                    nx = float(M[0, 0] * p[0] + M[0, 1] * p[1] + M[0, 2])
                    ny = float(M[1, 0] * p[0] + M[1, 1] * p[1] + M[1, 2])
                    if 0.0 <= nx < INPUT_W and 0.0 <= ny < INPUT_H:
                        new_pts.append((nx, ny))
                    else:
                        new_pts.append(None)
            pts = new_pts

        # 3. Strong color & lighting domain randomization (generalize across any arena/floor color)
        if random.random() < 0.85:
            alpha = random.uniform(0.75, 1.25)
            beta = random.uniform(-25.0, 25.0)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-35.0, 35.0)) % 180.0
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.60, 1.40), 0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        # 3b. Occasional grayscale (forces model to rely on white court lines & player shapes, not wall color)
        if random.random() < 0.15:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        # 3c. Random small rectangular occlusion (simulates TV logos, scoreboards like VTVgo / BWF)
        if random.random() < 0.35:
            for _ in range(random.randint(1, 2)):
                rw = random.randint(20, 70)
                rh = random.randint(12, 36)
                rx = random.randint(0, INPUT_W - rw)
                ry = random.randint(0, INPUT_H - rh)
                color = tuple(random.randint(0, 255) for _ in range(3))
                cv2.rectangle(img, (rx, ry), (rx + rw, ry + rh), color, -1)

        # 4. Occasional slight blur (motion blur / low-bitrate video)
        if random.random() < 0.2:
            img = cv2.GaussianBlur(img, (3, 3), 0)

        return img, pts
