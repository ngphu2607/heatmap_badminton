# Badminton Singles Activity Heatmap (Custom AI, ≥ 24 FPS CPU)

Hệ thống mã nguồn đầy đủ để tự xây dựng dataset, tự huấn luyện model AI nhẹ (`BadmintonMultiKeypointNet`, ~1M tham số, không dùng MediaPipe) và chạy giao diện Desktop tạo bản đồ nhiệt (Heatmap) vùng hoạt động của vận động viên cầu lông đánh đơn trên CPU của mọi laptop.

> **Sẵn sàng sử dụng ngay:** Repo đã tích hợp sẵn model mặc định `weights/badminton_net.onnx` (4 MB) để mở app dùng ngay. Nếu muốn tự tạo dataset và huấn luyện lại model cho riêng mình, toàn bộ mã nguồn Module 1 & Module 2 đều có sẵn.

---

## Cấu trúc dự án

- `module1_dataset/`: Tự động trích xuất frame, gán nhãn vị trí 4 góc sân + chân 2 VĐV (`auto_extract.py`, `teacher_labeler.py`), duyệt nhanh (`review_tool.py`) và gộp dataset (`merge_datasets.py`).
- `module2_model/`: Kiến trúc PyTorch tự xây `BadmintonMultiKeypointNet` (`model.py`), tăng cường dữ liệu (`dataset.py`), huấn luyện (`train.py`) và export sang ONNX/INT8 (`export_onnx.py`).
- `module3_engine/`: Engine suy luận thuần `onnxruntime` CPU (`inference.py`), Homography sân đơn BWF, cơ chế **tự động tắt ghi 3 lớp** (Replay / Giải lao / VĐV rời sân) và vẽ Heatmap 2D không trùng màu sân (`heatmap_engine.py`).
- `module4_app/`: Giao diện Desktop PySide6 (`app.py`) chạy ≥ 24 FPS trên CPU + xuất báo cáo `PNG + CSV + JSON`.
- `build_exe.py`: Đóng gói ứng dụng thành file `.exe` độc lập.

---

## Cách sử dụng nhanh (Windows — 2 click dùng ngay)

1. **Cài đặt môi trường (1 lần duy nhất):** Nhấp đúp **`setup_env.bat`** (chọn `2` CPU nếu chỉ dùng app, hoặc `1` NVIDIA GPU nếu muốn tự train lại).
2. **Chạy App Heatmap ngay:** Nhấp đúp **`run_app.bat`** → bấm **Chọn Video** → chọn tốc độ (`24 FPS` / `25 FPS` / `30 FPS`) → bấm **Bắt đầu** → bấm **Xuất Báo Cáo** khi đủ 10 phút.

---

## Tự tạo data & Train lại model thủ công (tùy chọn)

Nhấp đúp **`train_model.bat`** và thực hiện theo menu:
- **`1`** — Kéo thả các video trận đấu đánh đơn (khuyên dùng 4–6 trận khác màu sân, mỗi trận ~70–80 frame), click 4 góc sân đơn 1 lần để tự động trích xuất & gán nhãn.
- **`2`** — Duyệt nhanh lại nhãn (`Space` duyệt, Click trái/phải chỉnh chân FAR/NEAR, `N` đánh dấu Replay).
- **`3`** — Train model mới và tự động xuất ra `weights/badminton_net.onnx`.
- **`4`** — Fine-tune nhanh khi vừa thêm video mới.
- **`5`** — Đóng gói thành `release/BadmintonHeatmap/BadmintonHeatmap.exe`.

---

## Gộp dataset nhiều thành viên (tùy chọn)
```bash
python module1_dataset/merge_datasets.py --inputs data/dataset data/dataset_tv1 data/dataset_tv2 --out data/dataset_all
python module2_model/train.py --dataset data/dataset_all --epochs 60 --batch-size 32
python module2_model/export_onnx.py --checkpoint checkpoints/best_model.pt --out weights/badminton_net.onnx --int8
```
