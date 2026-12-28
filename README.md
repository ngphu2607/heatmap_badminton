# Badminton Singles Heatmap (Custom AI, >=24 FPS CPU)

Hệ thống tự động tạo heatmap vùng hoạt động cho vận động viên cầu lông đánh đơn:
- Tự nhận diện 4 góc sân đơn & vị trí bàn chân 2 VĐV bằng 1 model AI tự xây (không dùng MediaPipe/pose có sẵn).
- Tự động tạm dừng ghi dữ liệu khi phát lại (replay), đổi góc quay, hoặc giải lao.
- Chạy ≥ 24 FPS trên CPU laptop thường qua ONNX Runtime + giao diện PySide6.

## Cấu trúc dự án

- `module1_dataset/`: Trích xuất frame từ video, tự động gán nhãn trước bằng OpenCV thuần (trừ nền khử bóng đổ) và tool duyệt nhanh.
- `data/raw_videos/`: Đặt các video trận đấu cầu lông của bạn vào đây.
- `data/dataset/`: Ảnh và file `annotations.json` sau khi trích xuất & duyệt.

## Hướng dẫn nhanh Module 1

### Bước 1: Tự động trích xuất frame & gán nhãn trước bằng Teacher AI (`YOLO11-Pose`)
```bash
# Dùng Teacher AI mạnh để tự bắt cổ chân/bàn chân (khuyên dùng, độ chính xác ~97-99%)
python module1_dataset/auto_extract.py --video data/raw_videos/match1.mp4 --out data/dataset --num-frames 400 --detector yolo --teacher-model yolo11m-pose.pt

# Hoặc dùng OpenCV thuần (không cần ultralytics):
python module1_dataset/auto_extract.py --video data/raw_videos/match1.mp4 --out data/dataset --num-frames 400 --detector bgsub
```
- Dùng phím `A`/`D` (±1s), `J`/`L` (±10s) để chọn 1 frame thấy rõ toàn bộ sân thi đấu.
- Click 4 góc sân **đánh đơn** theo thứ tự: **1. Trên-Trái (TL) → 2. Trên-Phải (TR) → 3. Dưới-Phải (BR) → 4. Dưới-Trái (BL)**.
- Bấm `Enter` hoặc `Space` để bắt đầu tự động tạo nền sân trống, lọc replay và tự bắt vị trí chân 2 VĐV.

### Bước 2: Duyệt nhanh & chỉnh sửa nhẹ
```bash
python module1_dataset/review_tool.py --dataset data/dataset --unreviewed-only
```
- `Space` / `Enter`: Duyệt frame hiện tại và sang frame tiếp theo.
- **Click chuột trái**: Đặt lại vị trí chân **VĐV sân trên (Far)**.
- **Click chuột phải**: Đặt lại vị trí chân **VĐV sân dưới (Near)**.
- `N`: Đánh dấu frame là **Replay / Không có sân (Negative)**.
- `X`: Xóa điểm chân VĐV (dùng cho frame sân trống lúc giải lao).
- `1`, `2`, `3`, `4` + Click trái: Chỉnh riêng từng góc sân nếu cần.
- `D`: Xóa bỏ frame khỏi dataset.
- `B` / `←`: Quay lại frame trước.
- `Q` / `Esc`: Lưu và thoát.

## Hướng dẫn nhanh Module 2 (Train Model AI tự xây & Export ONNX)

### Bước 1: Train model `BadmintonMultiKeypointNet`
```bash
python module2_model/train.py --dataset data/dataset --epochs 60 --batch-size 16
```
- Model lưu checkpoint tốt nhất tại `checkpoints/best_model.pt` và ảnh kiểm tra tại `checkpoints/val_preview/`.
- Thêm `--reviewed-only` nếu chỉ muốn train trên các ảnh bạn đã bấm `Space` duyệt.

### Bước 2: Export sang ONNX (+ INT8) & đo tốc độ FPS trên CPU
```bash
pip install onnx onnxruntime
python module2_model/export_onnx.py --checkpoint checkpoints/best_model.pt --out weights/badminton_net.onnx --int8
```

## Hướng dẫn nhanh Module 3 & 4 (Chạy giao diện Desktop & Đóng gói .exe)

### Chạy giao diện Desktop (PySide6 + ONNX Runtime CPU)
```bash
pip install PySide6 onnxruntime
python module4_app/app.py
```
- Chọn file video & file model `.onnx` (`weights/badminton_net.onnx` hoặc `badminton_net_int8.onnx`).
- Bấm **Bắt đầu**: hệ thống tự động nhận diện sân, tự động tạm dừng ghi khi phát lại (replay) / giải lao, và tích lũy đủ **10 phút thi đấu thực tế** để tạo heatmap 2D.
- Bấm **Xuất Báo Cáo (PNG + CSV)** để xuất 3 ảnh heatmap (`both / far / near`), file tọa độ `.csv` và thống kê tỉ lệ đứng vùng sân `.json`.

### Đóng gói chạy trên mọi laptop (không cần cài Python / PyTorch)
```bash
pip install pyinstaller
python build_exe.py
```
Thư mục `release/BadmintonHeatmap/` sẽ chứa file `BadmintonHeatmap.exe` gọn nhẹ (tích hợp sẵn model mặc định, đã loại bỏ hoàn toàn `torch`/`ultralytics`).

---

## Chạy Train & Tạo Data bằng Docker (GPU & CPU)

Phù hợp khi clone repo sang máy khác để train ngay mà không cần cài Python, CUDA hay xử lý xung đột thư viện.

### 1. Build Docker image
- **Máy có NVIDIA GPU (khuyên dùng):**
  ```bash
  docker compose build train-gpu
  ```
- **Laptop chỉ có CPU:**
  ```bash
  docker compose build train-cpu
  ```

### 2. (Tùy chọn) Tự động trích xuất dataset trong Docker (Headless)
Đặt video vào `data/raw_videos/` và truyền tọa độ 4 góc sân đơn `(TL, TR, BR, BL)` qua `--corners`:
```bash
docker compose run --rm train-gpu python module1_dataset/auto_extract.py \
  --video data/raw_videos/match1.mp4 \
  --out data/dataset \
  --num-frames 80 \
  --detector yolo \
  --corners "420,220,860,220,1040,650,240,650"
```

### 3. Train model & Export ONNX trong Docker
*(Đổi `train-gpu` thành `train-cpu` nếu chạy trên máy không có card rời.)*
```bash
# Train model (checkpoint tự lưu ra ./checkpoints/best_model.pt trên máy host)
docker compose run --rm train-gpu python module2_model/train.py --dataset data/dataset --epochs 50 --batch-size 32

# Export sang ONNX + INT8 (tự lưu ra ./weights/badminton_net.onnx trên máy host)
docker compose run --rm train-gpu python module2_model/export_onnx.py --checkpoint checkpoints/best_model.pt --out weights/badminton_net.onnx --int8
```
