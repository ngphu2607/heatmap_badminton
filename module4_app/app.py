"""Badminton Singles Activity Heatmap — Sports Analytics Dashboard (UI/UX Pro Max).

Features:
- App Shell + Data-Dense Dashboard layout (Cobalt Blue #2563EB + Amber #F59E0B + Dark Slate)
- Green-free high-contrast Heatmap palettes (Fire / Plasma / Cobalt) so density never blends into the green court
- Automatic court detection + 3-layer Auto-Pause (Replay / Break / Player out of court)
- Drift-free native-FPS playback pacing (24-60 FPS) with auto frame-skip on CPU
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

if getattr(sys, "frozen", False):
    ROOT_DIR = Path(sys.executable).resolve().parent
else:
    ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from module1_dataset.geometry_utils import draw_court_overlay
from module3_engine.heatmap_engine import BadmintonHeatmapEngine
from module3_engine.inference import BadmintonOnnxDetector


def bgr_to_qimage(bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()


class VideoInferenceWorker(QThread):
    """Background worker: reads video -> ONNX CPU inference -> Auto-Pause -> Heatmap."""

    frame_ready = Signal(QImage, object, dict)
    finished_run = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        video_path: str,
        onnx_path: str,
        engine: BadmintonHeatmapEngine,
        heatmap_mode: str = "both",
        palette: str = "fire",
        target_fps: float = -1.0,
        parent=None,
    ):
        super().__init__(parent)
        self.video_path = video_path
        self.onnx_path = onnx_path
        self.engine = engine
        self.heatmap_mode = heatmap_mode
        self.palette = palette
        self.target_fps = target_fps
        self._stop_flag = False
        self._paused = False
        self._ui_pending = 0
        self._ui_lock = threading.Lock()

    def ack_frame(self) -> None:
        with self._ui_lock:
            if self._ui_pending > 0:
                self._ui_pending -= 1

    def set_heatmap_mode(self, mode: str) -> None:
        self.heatmap_mode = mode

    def set_palette(self, palette: str) -> None:
        self.palette = palette

    def set_target_fps(self, fps: float) -> None:
        self.target_fps = fps

    def set_paused(self, paused: bool) -> None:
        self._paused = paused

    def stop(self) -> None:
        self._stop_flag = True

    def run(self) -> None:
        try:
            detector = BadmintonOnnxDetector(self.onnx_path)
        except Exception as exc:
            self.error_occurred.emit(f"Lỗi tải model ONNX:\n{exc}")
            return

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self.error_occurred.emit(f"Không mở được video:\n{self.video_path}")
            return

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(raw_fps) or raw_fps < 1.0 or raw_fps > 240.0:
            video_fps = 30.0
        else:
            video_fps = raw_fps
        base_dt = 1.0 / video_fps
        max_skip = max(1, int(round(video_fps * 0.25)))
        frame_idx = 0
        fps_ema = 0.0
        last_heatmap_render_t = 0.0

        # Dedicated background decode thread overlaps H.264/FFmpeg decode with ONNX inference
        frame_queue: queue.Queue = queue.Queue(maxsize=4)
        reader_stop = threading.Event()

        def _reader_loop() -> None:
            r_idx = 0
            while not reader_stop.is_set():
                ok_r, frm = cap.read()
                if not ok_r or frm is None:
                    while not reader_stop.is_set():
                        try:
                            frame_queue.put((None, None), timeout=0.05)
                            break
                        except queue.Full:
                            continue
                    return
                r_idx += 1
                while not reader_stop.is_set():
                    try:
                        frame_queue.put((r_idx, frm), timeout=0.05)
                        break
                    except queue.Full:
                        continue

        reader_thread = threading.Thread(target=_reader_loop, name="VideoDecodeReader", daemon=True)
        reader_thread.start()

        playback_start_t = time.perf_counter()
        playback_start_frame = 0
        next_frame_t = playback_start_t
        last_emit_t = playback_start_t
        prev_is_auto = self.target_fps < 0

        try:
            while not self._stop_flag:
                if self._paused:
                    self.msleep(20)
                    now_resume = time.perf_counter()
                    playback_start_t = now_resume
                    playback_start_frame = frame_idx
                    next_frame_t = now_resume
                    last_emit_t = now_resume
                    continue

                is_auto = self.target_fps < 0
                if is_auto != prev_is_auto:
                    prev_is_auto = is_auto
                    now_sw = time.perf_counter()
                    playback_start_t = now_sw
                    playback_start_frame = frame_idx
                    next_frame_t = now_sw

                # Pull next pre-decoded frame from async reader queue
                item = None
                while not self._stop_flag and not self._paused:
                    try:
                        item = frame_queue.get(timeout=0.05)
                        break
                    except queue.Empty:
                        continue
                if self._stop_flag or self._paused or item is None:
                    continue

                q_idx, frame = item
                if q_idx is None or frame is None:
                    self.finished_run.emit("Đã đọc hết video.")
                    break

                t0 = time.perf_counter()
                if is_auto:
                    expected_frame = playback_start_frame + int((t0 - playback_start_t) * video_fps)
                    dropped = 0
                    eof = False
                    while q_idx < expected_frame and dropped < max_skip:
                        try:
                            nxt_idx, nxt_frm = frame_queue.get_nowait()
                        except queue.Empty:
                            break
                        if nxt_idx is None or nxt_frm is None:
                            eof = True
                            break
                        q_idx, frame = nxt_idx, nxt_frm
                        dropped += 1
                    if eof:
                        self.finished_run.emit("Đã đọc hết video.")
                        break
                    if (expected_frame - q_idx) > max_skip:
                        # Re-anchor clock after a sudden OS/CPU stall instead of jumping far ahead
                        playback_start_t = t0
                        playback_start_frame = q_idx

                step_frames = max(1, q_idx - frame_idx)
                frame_idx = q_idx
                step_dt = step_frames * base_dt
                h, w = frame.shape[:2]
                pred = detector.predict(frame)
                step = self.engine.update(
                    pred,
                    frame_w=w,
                    frame_h=h,
                    dt_seconds=step_dt,
                    timestamp_sec=frame_idx * base_dt,
                )

                if w > 960:
                    scale = 960.0 / w
                    preview = cv2.resize(frame, (960, int(round(h * scale))), interpolation=cv2.INTER_LINEAR)
                    in_place = True
                else:
                    scale = 1.0
                    preview = frame
                    in_place = False

                if step.is_recording and step.smoothed_corners is not None:
                    preview = draw_court_overlay(
                        preview,
                        step.smoothed_corners,
                        pred.far_foot,
                        pred.near_foot,
                        scale=scale,
                        H_court_to_img=step.H_court_to_img,
                        in_place=in_place,
                    )
                else:
                    if not in_place:
                        preview = preview.copy()
                    cv2.rectangle(preview, (3, 3), (preview.shape[1] - 4, preview.shape[0] - 4), (11, 158, 245), 4)

                now = time.perf_counter()
                heatmap_qimg = None
                if now - last_heatmap_render_t >= 0.16 or frame_idx == 1 or step.reached_target:
                    hm_bgr = self.engine.render_heatmap(
                        mode=self.heatmap_mode,
                        cur_far_m=step.far_court_m if step.is_recording else None,
                        cur_near_m=step.near_court_m if step.is_recording else None,
                        palette=self.palette,
                    )
                    heatmap_qimg = bgr_to_qimage(hm_bgr)
                    last_heatmap_render_t = now

                infer_elapsed = max(1e-6, time.perf_counter() - t0)

                if is_auto:
                    target_t = playback_start_t + (frame_idx - playback_start_frame) * base_dt
                    rem = target_t - time.perf_counter()
                    if rem > 0.016:
                        self.msleep(int((rem - 0.012) * 1000.0))
                    while time.perf_counter() < target_t:
                        if self._stop_flag:
                            break
                        time.sleep(0)
                elif self.target_fps > 0:
                    target_dt = 1.0 / self.target_fps
                    next_frame_t += target_dt
                    now_p = time.perf_counter()
                    if now_p - next_frame_t > 0.15:
                        next_frame_t = now_p
                    else:
                        rem = next_frame_t - now_p
                        if rem > 0.016:
                            self.msleep(int((rem - 0.012) * 1000.0))
                        while time.perf_counter() < next_frame_t:
                            if self._stop_flag:
                                break
                            time.sleep(0)

                emit_now = time.perf_counter()
                frame_dt = max(1e-6, emit_now - last_emit_t)
                last_emit_t = emit_now
                inst_fps = 1.0 / frame_dt
                fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)

                should_emit = True
                with self._ui_lock:
                    if self._ui_pending >= 2 and not step.reached_target:
                        should_emit = False
                    else:
                        self._ui_pending += 1

                if should_emit:
                    info = {
                        "fps": fps_ema,
                        "video_fps": video_fps,
                        "infer_ms": infer_elapsed * 1000.0,
                        "is_recording": step.is_recording,
                        "pause_reason": step.pause_reason,
                        "active_sec": step.active_seconds,
                        "target_sec": step.target_seconds,
                        "paused_sec": self.engine.paused_seconds,
                        "valid_prob": pred.valid_prob,
                    }
                    self.frame_ready.emit(bgr_to_qimage(preview), heatmap_qimg, info)

                if step.reached_target:
                    self.finished_run.emit(
                        f"Đã thu thập đủ {step.target_seconds / 60.0:.1f} phút thi đấu thực tế!"
                    )
                    break
        finally:
            reader_stop.set()
            while True:
                try:
                    frame_queue.get_nowait()
                except queue.Empty:
                    break
            reader_thread.join(timeout=1.5)
            cap.release()


class PlayerZoneCard(QFrame):
    """Compact data-dense zone activity breakdown card (Front / Mid / Back)."""

    def __init__(self, title: str, accent_hex: str, parent=None):
        super().__init__(parent)
        self.setObjectName("zoneCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(5)

        hdr = QLabel(title)
        hdr.setStyleSheet(f"color: {accent_hex}; font-size: 11px; font-weight: 700; letter-spacing: 0.5px;")
        layout.addWidget(hdr)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        self._bars = {}
        self._vals = {}

        for row, (key, label) in enumerate((("front_pct", "Trước lưới"), ("mid_pct", "Giữa sân"), ("back_pct", "Cuối sân"))):
            lbl = QLabel(label)
            lbl.setObjectName("zoneLabel")
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setFixedHeight(6)
            bar.setStyleSheet(
                f"QProgressBar {{ background-color: #1E293B; border: none; border-radius: 3px; }}"
                f"QProgressBar::chunk {{ background-color: {accent_hex}; border-radius: 3px; }}"
            )
            val = QLabel("0.0%")
            val.setObjectName("monoSmall")
            val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            val.setFixedWidth(44)

            grid.addWidget(lbl, row, 0)
            grid.addWidget(bar, row, 1)
            grid.addWidget(val, row, 2)
            self._bars[key] = bar
            self._vals[key] = val

        layout.addLayout(grid)

    def update_stats(self, stats: dict) -> None:
        for key in ("front_pct", "mid_pct", "back_pct"):
            v = float(stats.get(key, 0.0))
            self._bars[key].setValue(int(round(v)))
            self._vals[key].setText(f"{v:.1f}%")

    def reset_stats(self) -> None:
        self.update_stats({"front_pct": 0.0, "mid_pct": 0.0, "back_pct": 0.0})


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Badminton Analytics — Bản Đồ Nhiệt Vùng Hoạt Động VĐV")
        self.resize(1400, 880)

        self.video_path: Optional[str] = None
        self.onnx_path: Optional[str] = self._find_default_onnx()
        self.engine = BadmintonHeatmapEngine(target_minutes=10.0, pause_if_player_out=True)
        self.worker: Optional[VideoInferenceWorker] = None
        self._is_paused = False

        self._build_ui()
        self._apply_design_system()
        self._update_action_buttons()
        self._refresh_empty_heatmap()

    def _find_default_onnx(self) -> Optional[str]:
        search_roots = [ROOT_DIR]
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            search_roots.insert(0, Path(meipass))

        for base in search_roots:
            for name in ("badminton_net.onnx", "badminton_net_int8.onnx"):
                p = base / "weights" / name
                if p.exists():
                    return str(p)
            w_dir = base / "weights"
            if w_dir.exists():
                found = sorted(w_dir.glob("*.onnx"))
                if found:
                    return str(found[0])
        return None

    def _make_clickable(self, widget: QWidget) -> None:
        widget.setCursor(Qt.CursorShape.PointingHandCursor)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 12, 14, 10)
        root.setSpacing(10)

        # === 1. TOP APP BAR + SETTINGS ===
        header_card = QFrame()
        header_card.setObjectName("surfaceCard")
        header_v = QVBoxLayout(header_card)
        header_v.setContentsMargins(14, 10, 14, 10)
        header_v.setSpacing(10)

        top_bar = QHBoxLayout()
        top_bar.setSpacing(10)

        # Brand block
        brand_accent = QFrame()
        brand_accent.setFixedSize(4, 30)
        brand_accent.setStyleSheet("background-color: #2563EB; border-radius: 2px;")
        top_bar.addWidget(brand_accent)

        title_col = QVBoxLayout()
        title_col.setSpacing(0)
        lbl_title = QLabel("BADMINTON ANALYTICS")
        lbl_title.setObjectName("brandTitle")
        lbl_sub = QLabel("Heatmap vùng hoạt động cầu lông đánh đơn  •  ONNX CPU Realtime")
        lbl_sub.setObjectName("brandSub")
        title_col.addWidget(lbl_title)
        title_col.addWidget(lbl_sub)
        top_bar.addLayout(title_col)

        top_bar.addStretch(1)

        self.btn_video = QPushButton("Chọn Video")
        self.btn_video.setObjectName("secondaryBtn")
        self._make_clickable(self.btn_video)
        self.btn_video.clicked.connect(self._choose_video)
        top_bar.addWidget(self.btn_video)

        self.btn_start = QPushButton("Bắt đầu")
        self.btn_start.setObjectName("primaryBtn")
        self.btn_start.setEnabled(False)
        self._make_clickable(self.btn_start)
        self.btn_start.clicked.connect(self._start_or_resume)
        top_bar.addWidget(self.btn_start)

        self.btn_pause = QPushButton("Tạm dừng")
        self.btn_pause.setObjectName("secondaryBtn")
        self.btn_pause.setEnabled(False)
        self._make_clickable(self.btn_pause)
        self.btn_pause.clicked.connect(self._toggle_pause)
        top_bar.addWidget(self.btn_pause)

        self.btn_reset = QPushButton("Đặt lại")
        self.btn_reset.setObjectName("secondaryBtn")
        self.btn_reset.setEnabled(False)
        self._make_clickable(self.btn_reset)
        self.btn_reset.clicked.connect(self._reset_all)
        top_bar.addWidget(self.btn_reset)

        self.btn_export = QPushButton("Xuất Báo Cáo")
        self.btn_export.setObjectName("accentBtn")
        self.btn_export.setEnabled(False)
        self._make_clickable(self.btn_export)
        self.btn_export.clicked.connect(self._export_report)
        top_bar.addWidget(self.btn_export)

        header_v.addLayout(top_bar)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setObjectName("divider")
        header_v.addWidget(sep)

        # Compact filter & control strip
        cfg_bar = QHBoxLayout()
        cfg_bar.setSpacing(12)

        cfg_bar.addWidget(QLabel("Thời lượng (phút):"))
        self.spin_minutes = QDoubleSpinBox()
        self.spin_minutes.setRange(0.5, 60.0)
        self.spin_minutes.setSingleStep(1.0)
        self.spin_minutes.setDecimals(1)
        self.spin_minutes.setValue(10.0)
        self.spin_minutes.setFixedWidth(74)
        cfg_bar.addWidget(self.spin_minutes)

        cfg_bar.addWidget(QLabel("Tốc độ:"))
        self.combo_fps = QComboBox()
        self.combo_fps.addItems(["Theo video", "24 FPS", "25 FPS", "30 FPS", "60 FPS", "Tối đa"])
        self.combo_fps.setFixedWidth(108)
        self._make_clickable(self.combo_fps)
        self.combo_fps.currentIndexChanged.connect(self._on_fps_changed)
        cfg_bar.addWidget(self.combo_fps)

        cfg_bar.addWidget(QLabel("Hiển thị:"))
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["Cả 2 VĐV", "VĐV sân trên", "VĐV sân dưới"])
        self.combo_mode.setFixedWidth(126)
        self._make_clickable(self.combo_mode)
        self.combo_mode.currentIndexChanged.connect(self._on_mode_changed)
        cfg_bar.addWidget(self.combo_mode)

        cfg_bar.addWidget(QLabel("Màu Heatmap:"))
        self.combo_palette = QComboBox()
        self.combo_palette.addItems(["Đỏ - Cam - Vàng", "Tím - Hồng - Vàng", "Lam - Tím - Đỏ"])
        self.combo_palette.setFixedWidth(148)
        self._make_clickable(self.combo_palette)
        self.combo_palette.currentIndexChanged.connect(self._on_palette_changed)
        cfg_bar.addWidget(self.combo_palette)

        self.chk_pause_out = QCheckBox("Tự tắt ghi khi VĐV rời sân")
        self.chk_pause_out.setChecked(True)
        self._make_clickable(self.chk_pause_out)
        self.chk_pause_out.toggled.connect(self._on_pause_out_toggled)
        cfg_bar.addWidget(self.chk_pause_out)

        cfg_bar.addStretch(1)

        self.btn_model = QPushButton("Đổi Model ONNX")
        self.btn_model.setObjectName("ghostBtn")
        self._make_clickable(self.btn_model)
        self.btn_model.clicked.connect(self._choose_model)
        cfg_bar.addWidget(self.btn_model)

        header_v.addLayout(cfg_bar)
        root.addWidget(header_card)

        # === 2. KPI / LIVE STATUS STRIP ===
        kpi_card = QFrame()
        kpi_card.setObjectName("surfaceCard")
        kpi_bar = QHBoxLayout(kpi_card)
        kpi_bar.setContentsMargins(14, 8, 14, 8)
        kpi_bar.setSpacing(14)

        init_status = (
            "SẴN SÀNG  —  Chọn video để bắt đầu phân tích"
            if self.onnx_path
            else "CHƯA CÓ MODEL  —  Chọn file .onnx để bắt đầu"
        )
        self.lbl_status = QLabel(init_status)
        self.lbl_status.setObjectName("pillIdle")
        kpi_bar.addWidget(self.lbl_status)

        kpi_bar.addStretch(1)

        self.lbl_fps = QLabel("FPS: --  (-- ms)")
        self.lbl_fps.setObjectName("kpiChip")
        self.lbl_fps.setMinimumWidth(168)
        self.lbl_fps.setAlignment(Qt.AlignmentFlag.AlignCenter)
        kpi_bar.addWidget(self.lbl_fps)

        self.lbl_active = QLabel("Đã ghi: 00:00 / 10:00")
        self.lbl_active.setObjectName("kpiChip")
        self.lbl_active.setMinimumWidth(165)
        self.lbl_active.setAlignment(Qt.AlignmentFlag.AlignCenter)
        kpi_bar.addWidget(self.lbl_active)

        self.lbl_skipped = QLabel("Bỏ qua: 00:00")
        self.lbl_skipped.setObjectName("kpiChipMuted")
        self.lbl_skipped.setMinimumWidth(112)
        self.lbl_skipped.setAlignment(Qt.AlignmentFlag.AlignCenter)
        kpi_bar.addWidget(self.lbl_skipped)

        self.progress = QProgressBar()
        self.progress.setObjectName("mainProgress")
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        self.progress.setFixedWidth(180)
        kpi_bar.addWidget(self.progress)

        root.addWidget(kpi_card)

        # === 3. MAIN WORKSPACE: VIDEO (LEFT) + 2D HEATMAP & ANALYTICS (RIGHT) ===
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(8)

        vid_card = QFrame()
        vid_card.setObjectName("surfaceCard")
        vid_v = QVBoxLayout(vid_card)
        vid_v.setContentsMargins(10, 10, 10, 10)
        vid_v.setSpacing(6)

        lbl_vid_title = QLabel("LUỒNG VIDEO TRỰC TIẾP")
        lbl_vid_title.setObjectName("sectionHdr")
        vid_v.addWidget(lbl_vid_title)

        self.lbl_video = QLabel("Chọn file video cầu lông đánh đơn để bắt đầu theo dõi")
        self.lbl_video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_video.setObjectName("viewportBox")
        self.lbl_video.setMinimumSize(640, 420)
        vid_v.addWidget(self.lbl_video, stretch=1)
        splitter.addWidget(vid_card)

        right_card = QFrame()
        right_card.setObjectName("surfaceCard")
        right_v = QVBoxLayout(right_card)
        right_v.setContentsMargins(10, 10, 10, 10)
        right_v.setSpacing(8)

        lbl_hm_title = QLabel("BẢN ĐỒ NHIỆT SÂN ĐƠN BWF (2D)")
        lbl_hm_title.setObjectName("sectionHdr")
        right_v.addWidget(lbl_hm_title)

        self.lbl_heatmap = QLabel("2D Court Heatmap")
        self.lbl_heatmap.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_heatmap.setObjectName("viewportBox")
        self.lbl_heatmap.setMinimumSize(300, 390)
        right_v.addWidget(self.lbl_heatmap, stretch=1)

        # Side-by-side zone breakdown cards
        cards_row = QHBoxLayout()
        cards_row.setSpacing(8)
        self.far_card = PlayerZoneCard("VĐV SÂN TRÊN (FAR)", "#38BDF8")
        self.near_card = PlayerZoneCard("VĐV SÂN DƯỚI (NEAR)", "#F472B6")
        cards_row.addWidget(self.far_card)
        cards_row.addWidget(self.near_card)
        right_v.addLayout(cards_row)

        splitter.addWidget(right_card)
        splitter.setSizes([910, 440])
        root.addWidget(splitter, stretch=1)

        # Footer
        self.lbl_files = QLabel(self._format_file_bar())
        self.lbl_files.setObjectName("footerLabel")
        root.addWidget(self.lbl_files)

    def _apply_design_system(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #0B1120;
                color: #F8FAFC;
                font-family: 'Segoe UI', sans-serif;
                font-size: 13px;
            }
            QFrame#surfaceCard {
                background-color: #111827;
                border: 1px solid #1E293B;
                border-radius: 10px;
            }
            QFrame#zoneCard {
                background-color: #0F172A;
                border: 1px solid #1E293B;
                border-radius: 8px;
            }
            QFrame#divider {
                background-color: #1E293B;
                max-height: 1px;
            }
            QLabel#brandTitle {
                font-size: 14px;
                font-weight: 800;
                letter-spacing: 0.9px;
                color: #F8FAFC;
            }
            QLabel#brandSub {
                font-size: 11px;
                color: #94A3B8;
            }
            QLabel#sectionHdr {
                font-size: 11px;
                font-weight: 700;
                letter-spacing: 0.8px;
                color: #94A3B8;
                padding-left: 2px;
            }
            QLabel#zoneLabel {
                font-size: 11px;
                color: #CBD5E1;
            }
            QLabel#monoSmall {
                font-family: 'Consolas', 'Fira Code', monospace;
                font-size: 11px;
                font-weight: 700;
                color: #F8FAFC;
            }
            QLabel#footerLabel {
                font-size: 12px;
                color: #64748B;
                padding-left: 2px;
            }
            QPushButton#primaryBtn {
                background-color: #2563EB;
                border: 1px solid #3B82F6;
                border-radius: 7px;
                padding: 7px 18px;
                font-weight: 700;
                color: #FFFFFF;
            }
            QPushButton#primaryBtn:hover { background-color: #1D4ED8; }
            QPushButton#primaryBtn:disabled { background-color: #1E293B; border-color: #334155; color: #64748B; }
            QPushButton#accentBtn {
                background-color: #D97706;
                border: 1px solid #F59E0B;
                border-radius: 7px;
                padding: 7px 14px;
                font-weight: 700;
                color: #FFFFFF;
            }
            QPushButton#accentBtn:hover { background-color: #B45309; }
            QPushButton#accentBtn:disabled { background-color: #1E293B; border-color: #334155; color: #64748B; }
            QPushButton#secondaryBtn {
                background-color: #1E293B;
                border: 1px solid #334155;
                border-radius: 7px;
                padding: 7px 14px;
                font-weight: 600;
                color: #E2E8F0;
            }
            QPushButton#secondaryBtn:hover { background-color: #273449; border-color: #475569; }
            QPushButton#secondaryBtn:disabled { background-color: #111827; border-color: #1E293B; color: #475569; }
            QPushButton#ghostBtn {
                background-color: transparent;
                border: 1px solid #334155;
                border-radius: 6px;
                padding: 5px 10px;
                font-size: 12px;
                font-weight: 600;
                color: #94A3B8;
            }
            QPushButton#ghostBtn:hover { background-color: #1E293B; color: #F8FAFC; }
            QComboBox, QDoubleSpinBox {
                background-color: #0B1120;
                border: 1px solid #334155;
                border-radius: 6px;
                padding: 4px 8px;
                color: #F8FAFC;
                font-weight: 500;
            }
            QComboBox:focus, QDoubleSpinBox:focus { border-color: #3B82F6; }
            QCheckBox {
                spacing: 7px;
                color: #E2E8F0;
                font-weight: 500;
            }
            QCheckBox::indicator {
                width: 16px;
                height: 16px;
                border-radius: 4px;
                border: 1px solid #475569;
                background-color: #0B1120;
            }
            QCheckBox::indicator:checked {
                background-color: #2563EB;
                border-color: #3B82F6;
            }
            QLabel#viewportBox {
                background-color: #060913;
                border: 1px solid #1E293B;
                border-radius: 8px;
                color: #64748B;
            }
            QLabel#kpiChip {
                background-color: #0F172A;
                border: 1px solid #1E293B;
                border-radius: 6px;
                padding: 4px 10px;
                font-family: 'Consolas', 'Fira Code', monospace;
                font-size: 12px;
                font-weight: 700;
                color: #E2E8F0;
            }
            QLabel#kpiChipMuted {
                background-color: #0F172A;
                border: 1px solid #1E293B;
                border-radius: 6px;
                padding: 4px 10px;
                font-family: 'Consolas', 'Fira Code', monospace;
                font-size: 12px;
                font-weight: 600;
                color: #94A3B8;
            }
            QLabel#pillIdle {
                background-color: #1E293B;
                color: #CBD5E1;
                border-radius: 12px;
                padding: 4px 12px;
                font-weight: 700;
                font-size: 12px;
            }
            QLabel#pillRec {
                background-color: rgba(37, 99, 235, 0.22);
                color: #60A5FA;
                border: 1px solid rgba(59, 130, 246, 0.55);
                border-radius: 12px;
                padding: 4px 12px;
                font-weight: 700;
                font-size: 12px;
            }
            QLabel#pillPaused {
                background-color: rgba(217, 119, 6, 0.22);
                color: #FBBF24;
                border: 1px solid rgba(245, 158, 11, 0.55);
                border-radius: 12px;
                padding: 4px 12px;
                font-weight: 700;
                font-size: 12px;
            }
            QProgressBar#mainProgress {
                background-color: #0B1120;
                border: 1px solid #334155;
                border-radius: 6px;
                text-align: center;
                height: 20px;
                font-family: 'Consolas', monospace;
                font-size: 11px;
                font-weight: 700;
                color: #F8FAFC;
            }
            QProgressBar#mainProgress::chunk {
                background-color: #2563EB;
                border-radius: 5px;
            }
            """
        )

    def _format_file_bar(self) -> str:
        v = Path(self.video_path).name if self.video_path else "(chưa chọn video)"
        m = Path(self.onnx_path).name if self.onnx_path else "(chưa có model)"
        return f"Video: {v}    |    Model mặc định: {m}"

    def _current_mode_key(self) -> str:
        return ("both", "far", "near")[self.combo_mode.currentIndex()]

    def _current_palette_key(self) -> str:
        return ("fire", "plasma", "cobalt")[self.combo_palette.currentIndex()]

    def _current_target_fps(self) -> float:
        return (-1.0, 24.0, 25.0, 30.0, 60.0, 0.0)[self.combo_fps.currentIndex()]

    def _on_fps_changed(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.set_target_fps(self._current_target_fps())

    def _on_pause_out_toggled(self, checked: bool) -> None:
        self.engine.pause_if_player_out = bool(checked)

    def _on_palette_changed(self) -> None:
        pal = self._current_palette_key()
        if self.worker is not None and self.worker.isRunning():
            self.worker.set_palette(pal)
        else:
            self._refresh_empty_heatmap()

    def _on_mode_changed(self) -> None:
        mode = self._current_mode_key()
        if self.worker is not None and self.worker.isRunning():
            self.worker.set_heatmap_mode(mode)
        else:
            self._refresh_empty_heatmap()

    def _update_action_buttons(self, running: Optional[bool] = None) -> None:
        if running is None:
            running = self.worker is not None and self.worker.isRunning()
        has_video = bool(self.video_path)
        has_data = self.engine.recorded_frames > 0
        self.btn_start.setEnabled(has_video and not running)
        self.btn_pause.setEnabled(running)
        self.btn_reset.setEnabled(running or has_data)
        self.btn_export.setEnabled(has_data and (not running or self._is_paused))
        self.spin_minutes.setEnabled(not running)

    def _choose_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Chọn Video Cầu Lông", str(ROOT_DIR / "data"), "Video (*.mp4 *.mkv *.avi *.mov)"
        )
        if path:
            self.video_path = path
            self.lbl_files.setText(self._format_file_bar())
            if self.worker is None or not self.worker.isRunning():
                self._set_status_pill("ĐÃ NẠP VIDEO  —  Nhấn Bắt đầu để phân tích", "pillIdle")
            self._update_action_buttons()

    def _choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Chọn Model ONNX", str(ROOT_DIR / "weights"), "ONNX Model (*.onnx)"
        )
        if path:
            self.onnx_path = path
            self.lbl_files.setText(self._format_file_bar())

    def _refresh_empty_heatmap(self) -> None:
        hm = self.engine.render_heatmap(
            mode=self._current_mode_key(),
            palette=self._current_palette_key(),
        )
        self._set_pixmap_fit(self.lbl_heatmap, bgr_to_qimage(hm))

    def _set_pixmap_fit(self, label: QLabel, img: QImage) -> None:
        pix = QPixmap.fromImage(img)
        scaled = pix.scaled(
            label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        label.setPixmap(scaled)

    def _set_status_pill(self, text: str, obj_name: str) -> None:
        self.lbl_status.setText(text)
        if self.lbl_status.objectName() != obj_name:
            self.lbl_status.setObjectName(obj_name)
            self.lbl_status.style().unpolish(self.lbl_status)
            self.lbl_status.style().polish(self.lbl_status)

    def _start_or_resume(self) -> None:
        if not self.video_path:
            QMessageBox.warning(self, "Thiếu Video", "Hãy chọn file video cầu lông trước.")
            return
        if not self.onnx_path:
            QMessageBox.warning(
                self,
                "Thiếu Model ONNX",
                "Hãy chọn file .onnx đã export từ Module 2 (vd: weights/badminton_net.onnx).",
            )
            return

        if self.worker is not None and self.worker.isRunning():
            self._is_paused = False
            self.worker.set_paused(False)
            self.btn_pause.setText("Tạm dừng")
            return

        self.engine = BadmintonHeatmapEngine(
            target_minutes=float(self.spin_minutes.value()),
            pause_if_player_out=self.chk_pause_out.isChecked(),
        )
        self._is_paused = False
        self.worker = VideoInferenceWorker(
            video_path=self.video_path,
            onnx_path=self.onnx_path,
            engine=self.engine,
            heatmap_mode=self._current_mode_key(),
            palette=self._current_palette_key(),
            target_fps=self._current_target_fps(),
        )
        self.worker.frame_ready.connect(self._on_frame_ready)
        self.worker.finished_run.connect(self._on_finished)
        self.worker.error_occurred.connect(self._on_error)
        self.worker.start()

        self.btn_pause.setText("Tạm dừng")
        self._update_action_buttons(running=True)

    def _toggle_pause(self) -> None:
        if self.worker is None or not self.worker.isRunning():
            return
        self._is_paused = not self._is_paused
        self.worker.set_paused(self._is_paused)
        self.btn_pause.setText("Tiếp tục" if self._is_paused else "Tạm dừng")
        self._update_action_buttons()

    def _reset_all(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(2000)
        self._is_paused = False
        self.engine.reset()
        self.btn_pause.setText("Tạm dừng")
        self.progress.setValue(0)
        self.lbl_fps.setText("FPS: --  (-- ms)")
        self.lbl_active.setText(f"Đã ghi: 00:00 / {self._fmt_sec(self.spin_minutes.value() * 60)}")
        self.lbl_skipped.setText("Bỏ qua: 00:00")
        self.far_card.reset_stats()
        self.near_card.reset_stats()
        self._set_status_pill("ĐÃ ĐẶT LẠI  —  Sẵn sàng chạy mới", "pillIdle")
        self._refresh_empty_heatmap()
        self._update_action_buttons(running=False)

    def _on_frame_ready(self, video_img: QImage, heatmap_img, info: dict) -> None:
        if self.worker is not None:
            self.worker.ack_frame()
        self._set_pixmap_fit(self.lbl_video, video_img)
        if heatmap_img is not None:
            self._set_pixmap_fit(self.lbl_heatmap, heatmap_img)

        self.lbl_fps.setText(f"FPS: {info['fps']:.1f}/{info['video_fps']:.0f}  ({info['infer_ms']:.0f} ms)")
        act = info["active_sec"]
        tgt = max(1.0, info["target_sec"])
        psd = info["paused_sec"]
        self.lbl_active.setText(f"Đã ghi: {self._fmt_sec(act)} / {self._fmt_sec(tgt)}")
        self.lbl_skipped.setText(f"Bỏ qua: {self._fmt_sec(psd)}")
        self.progress.setValue(min(1000, int(1000.0 * act / tgt)))

        if info["is_recording"]:
            self._set_status_pill(f"ĐANG GHI HEATMAP  (p={info['valid_prob']:.2f})", "pillRec")
        else:
            self._set_status_pill(f"TẠM DỪNG  —  {info['pause_reason']}", "pillPaused")

        if self.engine.recorded_frames % 25 == 0 and self.engine.recorded_frames > 0:
            self._update_stats_box()

    def _update_stats_box(self) -> None:
        st = self.engine.compute_zone_stats()
        self.far_card.update_stats(st["far_player"])
        self.near_card.update_stats(st["near_player"])

    def _on_finished(self, msg: str) -> None:
        self._is_paused = False
        self.btn_pause.setText("Tạm dừng")
        self._update_stats_box()
        self._refresh_empty_heatmap()
        self._set_status_pill(f"HOÀN TẤT  —  {msg}", "pillRec")
        self._update_action_buttons(running=False)

    def _on_error(self, msg: str) -> None:
        self._is_paused = False
        self.btn_pause.setText("Tạm dừng")
        self._update_action_buttons(running=False)
        QMessageBox.critical(self, "Lỗi", msg)

    def _export_report(self) -> None:
        if self.engine.recorded_frames == 0:
            QMessageBox.information(self, "Chưa có dữ liệu", "Chưa có frame heatmap nào được ghi để xuất.")
            return
        out_dir = QFileDialog.getExistingDirectory(self, "Chọn thư mục lưu Báo Cáo Heatmap", str(ROOT_DIR))
        if not out_dir:
            return
        prefix = Path(self.video_path).stem if self.video_path else "badminton"
        # Export using the currently selected green-free palette
        pal = self._current_palette_key()
        paths = {}
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        for mode in ("both", "far", "near"):
            img = self.engine.render_heatmap(mode=mode, palette=pal)
            p = out_p / f"{prefix}_{mode}.png"
            cv2.imwrite(str(p), img)
            paths[f"png_{mode}"] = p
        extra = self.engine.export_report(out_dir, prefix=prefix)
        # Overwrite PNGs with selected palette
        for mode in ("both", "far", "near"):
            img = self.engine.render_heatmap(mode=mode, palette=pal)
            cv2.imwrite(str(extra[f"png_{mode}"]), img)
        QMessageBox.information(
            self,
            "Xuất báo cáo thành công",
            "Đã lưu:\n" + "\n".join(f"- {p.name}" for p in extra.values()),
        )

    @staticmethod
    def _fmt_sec(sec: float) -> str:
        s = max(0, int(round(sec)))
        return f"{s // 60:02d}:{s % 60:02d}"

    def closeEvent(self, event) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(2000)
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
