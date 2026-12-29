# Badminton Singles Activity Heatmap (Custom AI, ≥ 24 FPS CPU)

Hệ thống mã nguồn đầy đủ để tự xây dựng dataset, tự huấn luyện model AI nhẹ (`BadmintonMultiKeypointNet`, ~1M tham số, không dùng MediaPipe) và chạy giao diện Desktop tạo bản đồ nhiệt (Heatmap) vùng hoạt động của vận động viên cầu lông đánh đơn trên CPU của mọi laptop.

> **Lưu ý:** Repo chỉ chứa **mã nguồn đầy đủ** (không đính kèm sẵn video, dataset hay file trọng số `.onnx`). Người dùng tự tạo dataset từ video của mình và huấn luyện theo hướng dẫn bên dưới.

---

## Cấu trúc dự án

- `module1_dataset/`: Tự động trích xuất frame, gán nhãn vị trí 4 góc sân + chân 2 VĐV (`auto_extract.py`, `teacher_labeler.py`), duyệt nhanh (`review_tool.py`) và gộp dataset (`merge_datasets.py`).
- `module2_model/`: Kiến trúc PyTorch tự xây `BadmintonMultiKeypointNet` (`model.py`), tăng cường dữ liệu (`dataset.py`), huấn luyện (`train.py`) và export sang ONNX/INT8 (`export_onnx.py`).
- `module3_engine/`: Engine suy luận thuần `onnxruntime` CPU (`inference.py`), Homography sân đơn BWF, cơ chế **tự động tắt ghi 3 lớp** (Replay / Giải lao / VĐV rời sân) và vẽ Heatmap 2D không trùng màu sân (`heatmap_engine.py`).
- `module4_app/`: Giao diện Desktop PySide6 (`app.py`) chạy ≥ 24 FPS trên CPU + xuất báo cáo `PNG + CSV + JSON`.
- `build_exe.py`: Đóng gói ứng dụng thành file `.exe` độc lập.

---

## Quy trình tự thực hiện (Windows — 1-click `.bat`)

### Bước 1: Cài đặt môi trường
Nhấp đúp **`setup_env.bat`** → chọn **`1`** (NVIDIA GPU CUDA) hoặc **`2`** (CPU).

### Bước 2: Tự tạo dataset, Train & Export model ONNX
Nhấp đúp **`train_model.bat`** và thực hiện lần lượt:
- **`1`** — Kéo thả các video trận đấu đánh đơn (khuyên dùng 4–6 trận khác màu sân, mỗi trận ~70–80 frame), click 4 góc sân đơn 1 lần để tự động trích xuất & gán nhãn.
- **`2`** — Duyệt nhanh lại nhãn (`Space` duyệt, Click trái/phải chỉnh chân FAR/NEAR, `N` đánh dấu Replay).
- **`3`** — Train model AI của riêng bạn và tự động xuất ra `weights/badminton_net.onnx`.
- **`5`** — *(Tùy chọn)* Đóng gói thành `release/BadmintonHeatmap/BadmintonHeatmap.exe`.

### Bước 3: Chạy giao diện Heatmap
Nhấp đúp **`run_app.bat`** → bấm **Chọn Video** → chọn tốc độ (`24 FPS` / `25 FPS` / `30 FPS`) → bấm **Bắt đầu** → bấm **Xuất Báo Cáo** khi hoàn tất 10 phút.

---

## Gộp dataset nhiều thành viên (tùy chọn)
```bash
python module1_dataset/merge_datasets.py --inputs data/dataset data/dataset_tv1 data/dataset_tv2 --out data/dataset_all
python module2_model/train.py --dataset data/dataset_all --epochs 60 --batch-size 32
python module2_model/export_onnx.py --checkpoint checkpoints/best_model.pt --out weights/badminton_net.onnx --int8
```
