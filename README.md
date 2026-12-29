# Badminton Singles Activity Heatmap (AI CPU ≥ 24 FPS)

Ứng dụng phân tích và tạo **bản đồ nhiệt (Heatmap)** vùng hoạt động của vận động viên cầu lông đánh đơn trên CPU của mọi laptop:
- Tự động nhận diện 4 góc sân đơn BWF (`5.18m × 13.40m`) và vị trí bàn chân 2 VĐV bằng model ONNX tự huấn luyện (`BadmintonMultiKeypointNet`, không dùng MediaPipe).
- **Tự động tạm dừng ghi heatmap** khi gặp cảnh phát lại (replay), đổi góc quay, giải lao hoặc khi VĐV bước ra khỏi khu vực sân.
- Tích lũy đủ **10 phút thi đấu thực tế**, hiển thị heatmap 2D độ tương phản cao (bảng màu không trùng màu sân) và xuất báo cáo `PNG + CSV + JSON`.

---

## Cách cài đặt & sử dụng (Windows — 2 click)

1. **Cài môi trường (chỉ chạy 1 lần):**
   Nhấp đúp **`setup_env.bat`** (tự tạo `.venv` và cài `opencv-python`, `onnxruntime`, `PySide6` — không cần PyTorch hay GPU rời).
2. **Mở ứng dụng:**
   Nhấp đúp **`run_app.bat`** → bấm **Chọn Video** → chọn tốc độ (`24 FPS` / `25 FPS` / `30 FPS`) → bấm **Bắt đầu**.
3. **Xuất kết quả:**
   Bấm **Xuất Báo Cáo** để lưu ảnh Heatmap 2D (`both / far / near`), bảng tọa độ `.csv` và thống kê vùng sân `.json`.

---

## Chạy bằng dòng lệnh (Windows / macOS / Linux)

```bash
pip install -r requirements.txt
python module4_app/app.py
```

## Đóng gói ra file `.exe` chạy độc lập (tùy chọn)

```bash
pip install pyinstaller
python build_exe.py
```
File thực thi sẽ nằm tại `release/BadmintonHeatmap/BadmintonHeatmap.exe` (tích hợp sẵn `weights/badminton_net.onnx`).
