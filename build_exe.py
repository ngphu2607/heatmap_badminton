"""Package Module 4 Desktop App into a standalone portable folder/exe (zero PyTorch!).

Usage:
    pip install pyinstaller PySide6 onnxruntime
    python build_exe.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    weights_dir = ROOT / "weights"
    add_data_args = []
    for fname in ("badminton_net.onnx", "badminton_net.meta.json"):
        fpath = weights_dir / fname
        if fpath.exists():
            add_data_args.extend(["--add-data", f"{fpath};weights"])

    # Use a fresh dist subfolder if previous release folder is locked by Windows Explorer/Defender
    dist_base = ROOT / "release"
    target_dir = dist_base / "BadmintonHeatmap"
    if target_dir.exists():
        try:
            shutil.rmtree(target_dir)
        except OSError:
            dist_base = ROOT / "release" / f"build_{time.strftime('%Y%m%d_%H%M%S')}"

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--workpath",
        str(ROOT / "build_pyi"),
        "--distpath",
        str(dist_base),
        "--windowed",
        "--name",
        "BadmintonHeatmap",
        "--collect-binaries",
        "onnxruntime",
        "--hidden-import",
        "module1_dataset.geometry_utils",
        "--hidden-import",
        "module3_engine.inference",
        "--hidden-import",
        "module3_engine.heatmap_engine",
        *add_data_args,
        # Exclude heavy training libraries so the app stays small & runs on any laptop
        "--exclude-module",
        "torch",
        "--exclude-module",
        "torchvision",
        "--exclude-module",
        "ultralytics",
        "--exclude-module",
        "matplotlib",
        "--exclude-module",
        "scipy",
        str(ROOT / "module4_app" / "app.py"),
    ]
    print("Dang dong goi ung dung:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print("\nHoan tat! Copy thu muc 'dist/BadmintonHeatmap/' cung file 'weights/*.onnx' sang bat ky laptop nao de chay.")


if __name__ == "__main__":
    main()
