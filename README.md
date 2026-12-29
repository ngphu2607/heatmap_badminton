# Badminton Singles Activity Heatmap (AI CPU ≥ 24 FPS)

Ứng dụng phân tích và tạo **bản đồ nhiệt (Heatmap)** vùng hoạt động của vận động viên cầu lông đánh đơn trên CPU của mọi laptop:
- Tự động nhận diện 4 góc sân đơn BWF (`5.18m × 13.40m`) và vị trí bàn chân 2 VĐV bằng model ONNX tự huấn luyện (`BadmintonMultiKeypointNet`, không dùng MediaPipe).
- **Tự động tắt ghi heatmap** khi gặp replay, chuyển góc máy, giải lao hoặc khi VĐV bước ra khỏi khu vực sân.
- Tích lũy đủ **10 phút thi đấu thực tế**, hiển thị heatmap 2D độ tương phản cao (bảng màu không trùng màu sân) và xuất báo cáo `PNG + CSV + JSON`.

---

## Cách sử dụng (1 click — không cần cài Python)

1. Tải và giải nén bản đóng gói **`BadmintonHeatmap_Windows.zip`** (trong mục **Releases** hoặc tự build bằng `python build_exe.py`).
2. Nhấp đúp **`BadmintonHeatmap.exe`** để mở giao diện.
3. Bấm **Chọn Video** → chọn tốc độ (`24 FPS` / `25 FPS` / `30 FPS`) → bấm **Bắt đầu** → bấm **Xuất Báo Cáo** khi hoàn tất.

---

## Tự tạo data & Train lại model thủ công (tùy chọn cho lập trình viên)

```bash
pip install -r requirements.txt

# 1. Trích xuất frame & tự gán nhãn từ video (Module 1)
python module1_dataset/auto_extract.py --video "data/raw_videos/match1.mp4" --out data/dataset --num-frames 80 --detector yolo
python module1_dataset/review_tool.py --dataset data/dataset --unreviewed-only

# 2. Train model AI & Export ONNX (Module 2)
python module2_model/train.py --dataset data/dataset --epochs 60 --batch-size 32
python module2_model/export_onnx.py --checkpoint checkpoints/best_model.pt --out weights/badminton_net.onnx --int8

# 3. Chạy trực tiếp từ mã nguồn hoặc đóng gói lại .exe (Module 4)
python module4_app/app.py
python build_exe.py
```
