"""Train custom BadmintonMultiKeypointNet from Module 1 dataset.

Usage:
    python module2_model/train.py --dataset data/dataset --epochs 60 --batch-size 16
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from module1_dataset.geometry_utils import draw_court_overlay
from module2_model.dataset import BadmintonKeypointDataset, load_and_split_annotations
from module2_model.model import (
    BadmintonMultiKeypointNet,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_H,
    INPUT_W,
    decode_heatmaps_subpixel,
)


def centernet_focal_loss(pred_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Penalty-reduced pixel-wise logistic regression (CenterNet focal loss)."""
    pred = torch.sigmoid(pred_logits).clamp(1e-6, 1.0 - 1e-6)
    pos_mask = target.ge(0.99).float()
    neg_mask = 1.0 - pos_mask
    neg_weights = torch.pow(1.0 - target, 4.0)

    pos_loss = -torch.log(pred) * torch.pow(1.0 - pred, 2.0) * pos_mask
    neg_loss = -torch.log(1.0 - pred) * torch.pow(pred, 2.0) * neg_weights * neg_mask

    num_pos = pos_mask.sum().clamp(min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / num_pos


@torch.no_grad()
def evaluate(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    bce_loss: nn.Module,
    preview_dir: Path | None = None,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    n_batches = 0

    court_errors = []
    foot_errors = []
    valid_correct = 0
    valid_total = 0
    previews_saved = 0

    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)

    for imgs, target_hms, valid_flags, gt_coords in val_loader:
        imgs = imgs.to(device)
        target_hms = target_hms.to(device)
        valid_flags = valid_flags.to(device)

        hm_logits, valid_logits = model(imgs)
        loss_hm = centernet_focal_loss(hm_logits, target_hms)
        loss_valid = bce_loss(valid_logits, valid_flags)
        loss = loss_hm + 0.25 * loss_valid

        total_loss += float(loss.item())
        n_batches += 1

        pred_hms = torch.sigmoid(hm_logits).cpu().numpy()
        pred_valid = (torch.sigmoid(valid_logits).cpu().numpy() >= 0.5).astype(np.float32)
        gt_valid = valid_flags.cpu().numpy()
        gt_np = gt_coords.numpy()

        valid_correct += int((pred_valid == gt_valid).sum())
        valid_total += int(gt_valid.size)

        for b in range(imgs.shape[0]):
            pts, _ = decode_heatmaps_subpixel(pred_hms[b], INPUT_W, INPUT_H, conf_thresh=0.30)

            if gt_valid[b, 0] > 0.5:
                for c in range(4):
                    if gt_np[b, c, 0] >= 0 and pts[c] is not None:
                        err = float(np.hypot(pts[c][0] - gt_np[b, c, 0], pts[c][1] - gt_np[b, c, 1]))
                        court_errors.append(err)
                for c in (4, 5):
                    if gt_np[b, c, 0] >= 0 and pts[c] is not None:
                        err = float(np.hypot(pts[c][0] - gt_np[b, c, 0], pts[c][1] - gt_np[b, c, 1]))
                        foot_errors.append(err)

            if preview_dir is not None and previews_saved < 8:
                _save_preview_image(
                    imgs[b].cpu().numpy(),
                    pts,
                    bool(pred_valid[b, 0] > 0.5),
                    preview_dir / f"val_{previews_saved:02d}.jpg",
                )
                previews_saved += 1

    return {
        "val_loss": total_loss / max(1, n_batches),
        "court_err_px": float(np.mean(court_errors)) if court_errors else 999.0,
        "foot_err_px": float(np.mean(foot_errors)) if foot_errors else 999.0,
        "valid_acc": 100.0 * valid_correct / max(1, valid_total),
    }


def _save_preview_image(
    img_chw: np.ndarray,
    pts,
    pred_valid: bool,
    out_path: Path,
) -> None:
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]
    rgb = np.clip((img_chw * std + mean) * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(np.transpose(rgb, (1, 2, 0)), cv2.COLOR_RGB2BGR)
    # Upscale 2x for clearer visual inspection
    vis = cv2.resize(bgr, (INPUT_W * 2, INPUT_H * 2), interpolation=cv2.INTER_LINEAR)
    if pred_valid and all(p is not None for p in pts[:4]):
        corners = np.array(pts[:4], dtype=np.float32)
        vis = draw_court_overlay(vis, corners, pts[4], pts[5], scale=2.0)
    else:
        cv2.putText(vis, "PRED: NO COURT / REPLAY", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imwrite(str(out_path), vis)


def main():
    parser = argparse.ArgumentParser(description="Train custom BadmintonMultiKeypointNet.")
    parser.add_argument("--dataset", default="data/dataset", help="Path to dataset directory")
    parser.add_argument("--out", default="checkpoints", help="Directory to save model checkpoints")
    parser.add_argument("--epochs", type=int, default=40, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (32 is faster on CPU/GPU)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--resume", default=None, help="Path to existing .pt checkpoint to fine-tune from")
    parser.add_argument("--no-cache-ram", action="store_true", help="Disable pre-loading resized images into RAM")
    parser.add_argument("--fpn-dim", type=int, default=64, help="FPN decoder channel width (48 or 64)")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split fraction")
    parser.add_argument("--reviewed-only", action="store_true", help="Train only on reviewed samples")
    parser.add_argument("--no-pretrained", action="store_true", help="Train MobileNetV3-Small from random init")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (0 is safest on Windows)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    dataset_dir = Path(args.dataset)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_samples, val_samples = load_and_split_annotations(
        dataset_dir,
        val_ratio=args.val_ratio,
        reviewed_only=args.reviewed_only,
        seed=args.seed,
    )
    if not train_samples:
        raise RuntimeError("Khong co mau nao de train! Kiem tra lai data/dataset/annotations.json.")

    print(f"Dataset: {len(train_samples)} train | {len(val_samples)} val (cache_ram={not args.no_cache_ram})")

    train_ds = BadmintonKeypointDataset(
        dataset_dir, train_samples, augment=True, cache_in_ram=not args.no_cache_ram
    )
    val_ds = BadmintonKeypointDataset(
        dataset_dir, val_samples or train_samples[:8], augment=False, cache_in_ram=not args.no_cache_ram
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiet bi train: {device}")

    model = BadmintonMultiKeypointNet(
        fpn_dim=args.fpn_dim,
        pretrained_backbone=(not args.no_pretrained) and (args.resume is None),
    ).to(device)

    if args.resume:
        res_path = Path(args.resume)
        if not res_path.exists():
            raise FileNotFoundError(f"Khong tim thay checkpoint resume: {res_path}")
        res_ckpt = torch.load(res_path, map_location=device, weights_only=False)
        model.load_state_dict(res_ckpt["model_state_dict"])
        print(f"Da nap trong so tu {res_path} de fine-tune nhanh!")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"BadmintonMultiKeypointNet: {n_params / 1e6:.2f}M tham so (fpn_dim={args.fpn_dim})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    bce_loss = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    best_path = out_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        train_loss_sum = 0.0
        n_steps = 0

        for imgs, target_hms, valid_flags, _ in train_loader:
            imgs = imgs.to(device)
            target_hms = target_hms.to(device)
            valid_flags = valid_flags.to(device)

            optimizer.zero_grad(set_to_none=True)
            hm_logits, valid_logits = model(imgs)
            loss_hm = centernet_focal_loss(hm_logits, target_hms)
            loss_valid = bce_loss(valid_logits, valid_flags)
            loss = loss_hm + 0.25 * loss_valid
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            train_loss_sum += float(loss.item())
            n_steps += 1

        scheduler.step()
        train_loss = train_loss_sum / max(1, n_steps)

        save_previews = out_dir / "val_preview" if (epoch == args.epochs or epoch % 10 == 0) else None
        metrics = evaluate(model, val_loader, device, bce_loss, preview_dir=save_previews)
        dt = time.time() - t0

        improved = ""
        if metrics["val_loss"] < best_val_loss:
            best_val_loss = metrics["val_loss"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "fpn_dim": args.fpn_dim,
                    "input_w": INPUT_W,
                    "input_h": INPUT_H,
                    "epoch": epoch,
                    "metrics": metrics,
                },
                best_path,
            )
            improved = " *"

        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} ({dt:.1f}s) | "
            f"train={train_loss:.4f} | val={metrics['val_loss']:.4f} | "
            f"court_err={metrics['court_err_px']:.2f}px | foot_err={metrics['foot_err_px']:.2f}px | "
            f"valid_acc={metrics['valid_acc']:.1f}%{improved}"
        )

    print(f"\nHoan tat train! Best checkpoint: {best_path} (val_loss={best_val_loss:.4f})")
    print(f"Anh du doan kiem tra luu tai: {out_dir / 'val_preview'}")
    print(f"Buoc tiep theo: python module2_model/export_onnx.py --checkpoint {best_path}")


if __name__ == "__main__":
    main()
