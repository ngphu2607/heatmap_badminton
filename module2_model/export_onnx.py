"""Export trained BadmintonMultiKeypointNet to ONNX (+ optional INT8) and benchmark CPU FPS.

Usage:
    python module2_model/export_onnx.py --checkpoint checkpoints/best_model.pt --out weights/badminton_net.onnx
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from module2_model.model import (
    BadmintonInferenceWrapper,
    BadmintonMultiKeypointNet,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_H,
    INPUT_W,
)


def benchmark_onnx_cpu(onnx_path: Path, warmup: int = 30, runs: int = 150) -> None:
    try:
        import onnxruntime as ort
    except ImportError:
        print("[Bo qua benchmark] Chua cai 'onnxruntime'. Cai bang: pip install onnxruntime")
        return

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    input_name = sess.get_inputs()[0].name
    dummy = np.random.randn(1, 3, INPUT_H, INPUT_W).astype(np.float32)

    for _ in range(warmup):
        sess.run(None, {input_name: dummy})

    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, {input_name: dummy})
    elapsed = time.perf_counter() - t0

    ms_per_frame = (elapsed / runs) * 1000.0
    fps = runs / elapsed
    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"[CPU Benchmark] {onnx_path.name} ({size_mb:.2f} MB): {ms_per_frame:.2f} ms/frame -> {fps:.1f} FPS")


def main():
    parser = argparse.ArgumentParser(description="Export BadmintonMultiKeypointNet to ONNX.")
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pt", help="Trained .pt checkpoint")
    parser.add_argument("--out", default="weights/badminton_net.onnx", help="Output FP32 ONNX path")
    parser.add_argument("--int8", action="store_true", help="Also export dynamically quantized INT8 ONNX")
    parser.add_argument("--no-benchmark", action="store_true", help="Skip CPU FPS benchmark")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Khong tim thay checkpoint: {ckpt_path}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    fpn_dim = int(ckpt.get("fpn_dim", 64))

    core_model = BadmintonMultiKeypointNet(fpn_dim=fpn_dim, pretrained_backbone=False)
    core_model.load_state_dict(ckpt["model_state_dict"])
    core_model.eval()

    wrapper = BadmintonInferenceWrapper(core_model)
    wrapper.eval()

    dummy_input = torch.randn(1, 3, INPUT_H, INPUT_W, dtype=torch.float32)

    print(f"Dang export ONNX -> {out_path} ...")
    export_kwargs = dict(
        input_names=["image"],
        output_names=["heatmaps", "valid_prob"],
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(wrapper, dummy_input, str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, dummy_input, str(out_path), **export_kwargs)

    # Save companion metadata for Module 3 & 4
    meta_path = out_path.with_suffix(".meta.json")
    meta = {
        "input_w": INPUT_W,
        "input_h": INPUT_H,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "keypoints": ["court_tl", "court_tr", "court_br", "court_bl", "player_far_foot", "player_near_foot"],
        "fpn_dim": fpn_dim,
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Export thanh cong: {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MB)")

    if args.int8:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            int8_path = out_path.with_name(out_path.stem + "_int8.onnx")
            quantize_dynamic(
                model_input=str(out_path),
                model_output=str(int8_path),
                weight_type=QuantType.QUInt8,
            )
            print(f"Export INT8 thanh cong: {int8_path} ({int8_path.stat().st_size / (1024 * 1024):.2f} MB)")
            if not args.no_benchmark:
                benchmark_onnx_cpu(int8_path)
        except ImportError:
            print("[Bo qua INT8] Can cai 'onnxruntime' de luong tu hoa INT8.")

    if not args.no_benchmark:
        benchmark_onnx_cpu(out_path)


if __name__ == "__main__":
    main()
