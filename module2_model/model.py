"""BadmintonMultiKeypointNet: Ultra-lightweight custom CNN for >=24 FPS CPU inference.

Outputs (single forward pass):
    - heatmaps: (B, 6, H/4, W/4)
        0: court_tl (Top-Left singles corner)
        1: court_tr (Top-Right singles corner)
        2: court_br (Bottom-Right singles corner)
        3: court_bl (Bottom-Left singles corner)
        4: player_far_foot (Far-court singles player foot)
        5: player_near_foot (Near-court singles player foot)
    - valid_logit: (B, 1) global court-present vs replay/close-up logit
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

INPUT_W = 320
INPUT_H = 192
OUTPUT_STRIDE = 4
HEATMAP_W = INPUT_W // OUTPUT_STRIDE  # 80
HEATMAP_H = INPUT_H // OUTPUT_STRIDE  # 48
NUM_KEYPOINTS = 6

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DepthwiseSeparableConv(nn.Module):
    """Fast CPU-friendly Depthwise Separable Conv + BN + Hardswish."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=kernel_size, padding=padding, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.Hardswish(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.Hardswish(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BadmintonMultiKeypointNet(nn.Module):
    """MobileNetV3-Small encoder + lightweight FPN decoder for 6 keypoint heatmaps + court-valid head."""

    def __init__(
        self,
        num_keypoints: int = NUM_KEYPOINTS,
        fpn_dim: int = 64,
        pretrained_backbone: bool = True,
    ):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained_backbone else None
        backbone = mobilenet_v3_small(weights=weights)
        self.features = backbone.features

        # MobileNetV3-Small stage output indices and channel counts:
        # idx 1 -> stride 4  (16 ch)   [wait: verify exact channels dynamically below]
        # Let's probe channel counts cleanly so it works across all torchvision versions
        self._stage_indices, chs = self._probe_backbone_stages()
        c2_ch, c3_ch, c4_ch, c5_ch = chs

        # Lateral 1x1 projections into shared fpn_dim
        self.lat5 = nn.Conv2d(c5_ch, fpn_dim, kernel_size=1, bias=False)
        self.lat4 = nn.Conv2d(c4_ch, fpn_dim, kernel_size=1, bias=False)
        self.lat3 = nn.Conv2d(c3_ch, fpn_dim, kernel_size=1, bias=False)
        self.lat2 = nn.Conv2d(c2_ch, fpn_dim, kernel_size=1, bias=False)

        # Lightweight fusion blocks
        self.fuse4 = DepthwiseSeparableConv(fpn_dim, fpn_dim)
        self.fuse3 = DepthwiseSeparableConv(fpn_dim, fpn_dim)
        self.fuse2 = DepthwiseSeparableConv(fpn_dim, fpn_dim)

        # Heatmap prediction head (stride 4: 48x80 for 192x320 input)
        self.hm_head = nn.Sequential(
            DepthwiseSeparableConv(fpn_dim, fpn_dim),
            nn.Conv2d(fpn_dim, num_keypoints, kernel_size=1, bias=True),
        )
        # Initialize final bias for focal loss stability (prior prob ~ 0.01)
        nn.init.constant_(self.hm_head[-1].bias, -4.59)

        # Auxiliary global court-valid classification head (replay/break detector)
        self.valid_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(p=0.2),
            nn.Linear(c5_ch, 1),
        )

    @torch.no_grad()
    def _probe_backbone_stages(self) -> Tuple[List[int], List[int]]:
        """Find layer indices in MobileNetV3-Small producing strides 4, 8, 16, 32."""
        was_training = self.features.training
        self.features.eval()
        x = torch.zeros(1, 3, INPUT_H, INPUT_W)
        last_for_stride = {}
        for idx, layer in enumerate(self.features):
            x = layer(x)
            stride = INPUT_H // x.shape[2]
            if stride in (4, 8, 16, 32):
                last_for_stride[stride] = (idx, int(x.shape[1]))
        if was_training:
            self.features.train()

        indices = [last_for_stride[s][0] for s in (4, 8, 16, 32)]
        channels = [last_for_stride[s][1] for s in (4, 8, 16, 32)]
        return indices, channels

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (heatmap_logits [B, 6, 48, 80], valid_logit [B, 1])."""
        s2_idx, s3_idx, s4_idx, s5_idx = self._stage_indices
        c2 = c3 = c4 = c5 = None
        for idx, layer in enumerate(self.features):
            x = layer(x)
            if idx == s2_idx:
                c2 = x
            elif idx == s3_idx:
                c3 = x
            elif idx == s4_idx:
                c4 = x
            elif idx == s5_idx:
                c5 = x

        p5 = self.lat5(c5)
        p4 = self.fuse4(self.lat4(c4) + F.interpolate(p5, size=c4.shape[2:], mode="bilinear", align_corners=False))
        p3 = self.fuse3(self.lat3(c3) + F.interpolate(p4, size=c3.shape[2:], mode="bilinear", align_corners=False))
        p2 = self.fuse2(self.lat2(c2) + F.interpolate(p3, size=c2.shape[2:], mode="bilinear", align_corners=False))

        heatmap_logits = self.hm_head(p2)
        valid_logit = self.valid_head(c5)
        return heatmap_logits, valid_logit


class BadmintonInferenceWrapper(nn.Module):
    """Wrapper for ONNX export that bakes sigmoid into outputs."""

    def __init__(self, core_model: BadmintonMultiKeypointNet):
        super().__init__()
        self.core = core_model

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hm_logits, valid_logit = self.core(x)
        return torch.sigmoid(hm_logits), torch.sigmoid(valid_logit)


def decode_heatmaps_subpixel(
    heatmaps: np.ndarray,
    img_w: int,
    img_h: int,
    conf_thresh: float = 0.35,
) -> Tuple[List[Optional[Tuple[float, float]]], List[float]]:
    """Decode (6, H_hm, W_hm) sigmoid heatmaps into sub-pixel image coordinates.

    Uses 3x3 local weighted average around each peak for sub-pixel precision.
    """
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

        # Local 3x3 center-of-mass refinement around peak
        x0, x1 = max(0, px - 1), min(hm_w, px + 2)
        y0, y1 = max(0, py - 1), min(hm_h, py + 2)
        patch = hm[y0:y1, x0:x1]
        total = float(patch.sum())
        if total > 1e-6:
            yy, xx = np.mgrid[y0:y1, x0:x1]
            sub_x = float((patch * xx).sum() / total)
            sub_y = float((patch * yy).sum() / total)
        else:
            sub_x, sub_y = float(px), float(py)

        # Map grid cell center (+0.5) to image pixel coordinates
        img_x = (sub_x + 0.5) * scale_x
        img_y = (sub_y + 0.5) * scale_y
        points.append((img_x, img_y))

    return points, scores
