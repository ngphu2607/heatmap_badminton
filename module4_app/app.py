"""Badminton Singles Activity Heatmap — Desktop Application (PySide6 + ONNX Runtime CPU).

Runs on any laptop CPU (>=24 FPS) with automatic court detection, automatic replay/break
pausing, 10-minute active-play heatmap accumulation, and PNG/CSV/JSON report export.

Usage:
    python module4_app/app.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Ensure project root is on sys.path (works both from source and PyInstaller bundle)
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
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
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
    bytes_per_line = ch * w
    return QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()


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
        target_fps: float = 25.0,
        parent=None,
    ):
        super().__init__(parent)
        self.video_path = video_path
        self.onnx_path = onnx_path
        self.engine = engine
        self.heatmap_mode = heatmap_mode
        self.target_fps = target_fps  # <= 0 means unlimited (max speed)
        self._stop_flag = False
        self._paused = False

    def set_heatmap_mode(self, mode: str) -> None:
        self.heatmap_mode = mode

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
            self.error_occurred.emit(f"Loi tai model ONNX:\n{exc}")
            return

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self.error_occurred.emit(f"Khong mo duoc video:\n{self.video_path}")
            return

        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        dt = 1.0 / float(video_fps)
        frame_idx = 0
        fps_ema = 0.0
        last_heatmap_render_t = 0.0
        next_frame_t = time.perf_counter()
        last_emit_t = time.perf_counter()

        try:
            while not self._stop_flag:
                if self._paused:
                    self.msleep(20)
                    next_frame_t = time.perf_counter()
                    last_emit_t = next_frame_t
                    continue

                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok or frame is None:
                    self.finished_run.emit("Da doc het video.")
                    break

                frame_idx += 1
                h, w = frame.shape[:2]
                pred = detector.predict(frame)
                step = self.engine.update(
                    pred,
                    frame_w=w,
                    frame_h=h,
                    dt_seconds=dt,
                    timestamp_sec=frame_idx * dt,
                )

                # Draw lightweight overlay on video preview
                preview = frame
                if w > 960:
                    scale = 960.0 / w
                    preview = cv2.resize(frame, (960, int(round(h * scale))), interpolation=cv2.INTER_AREA)
                else:
                    scale = 1.0

                if step.is_recording and step.smoothed_corners is not None:
                    preview = draw_court_overlay(
                        preview,
                        step.smoothed_corners,
                        pred.far_foot,
                        pred.near_foot,
                        scale=scale,
                    )
                else:
                    # Subtle amber border when auto-paused (replay / break)
                    cv2.rectangle(preview, (3, 3), (preview.shape[1] - 4, preview.shape[0] - 4), (0, 165, 255), 4)

                # Re-render 2D heatmap at ~6 Hz to keep CPU & GUI overhead minimal
                now = time.perf_counter()
                heatmap_qimg = None
                if now - last_heatmap_render_t >= 0.16 or frame_idx == 1 or step.reached_target:
                    hm_bgr = self.engine.render_heatmap(
                        mode=self.heatmap_mode,
                        cur_far_m=step.far_court_m if step.is_recording else None,
                        cur_near_m=step.near_court_m if step.is_recording else None,
                    )
                    heatmap_qimg = bgr_to_qimage(hm_bgr)
                    last_heatmap_render_t = now

                infer_elapsed = max(1e-6, time.perf_counter() - t0)

                # Drift-free frame pacing (avoids Windows 15.6ms msleep oversleep bug)
                if self.target_fps > 0:
                    target_dt = 1.0 / self.target_fps
                    next_frame_t += target_dt
                    now_p = time.perf_counter()
                    # If we fell far behind (e.g., slow disk seek), re-anchor clock
                    if now_p - next_frame_t > 0.15:
                        next_frame_t = now_p
                    else:
                        rem = next_frame_t - now_p
                        if rem > 0.016:
                            self.msleep(int((rem - 0.012) * 1000.0))
                        # Short precision wait for remaining few milliseconds
                        while time.perf_counter() < next_frame_t:
                            if self._stop_flag:
                                break
                            time.sleep(0)

                emit_now = time.perf_counter()
                frame_dt = max(1e-6, emit_now - last_emit_t)
                last_emit_t = emit_now
                inst_fps = 1.0 / frame_dt
                fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)

                info = {
                    "fps": fps_ema,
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
                        f"Da thu thap du {step.target_seconds / 60.0:.1f} phut thi dau thuc te!"
                    )
                    break
        finally:
            cap.release()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Badminton Singles Heatmap — AI CPU (>=24 FPS)")
        self.resize(1360, 820)

        self.video_path: Optional[str] = None
        self.onnx_path: Optional[str] = self._find_default_onnx()
        self.engine = BadmintonHeatmapEngine(target_minutes=10.0)
        self.worker: Optional[VideoInferenceWorker] = None
        self._is_paused = False

        self._build_ui()
        self._apply_dark_theme()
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
            # Fallback: any .onnx inside weights/
            w_dir = base / "weights"
            if w_dir.exists():
                found = sorted(w_dir.glob("*.onnx"))
                if found:
                    return str(found[0])
        return None

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(10)

        # --- Top Control Bar ---
        ctrl_bar = QHBoxLayout()
        ctrl_bar.setSpacing(8)

        self.btn_video = QPushButton("Chon Video...")
        self.btn_video.clicked.connect(self._choose_video)
        ctrl_bar.addWidget(self.btn_video)

        self.btn_model = QPushButton("Chon Model ONNX...")
        self.btn_model.clicked.connect(self._choose_model)
        ctrl_bar.addWidget(self.btn_model)

        ctrl_bar.addWidget(QLabel("Thoi gian (phut):"))
        self.spin_minutes = QDoubleSpinBox()
        self.spin_minutes.setRange(0.5, 60.0)
        self.spin_minutes.setSingleStep(1.0)
        self.spin_minutes.setValue(10.0)
        self.spin_minutes.setFixedWidth(86)
        ctrl_bar.addWidget(self.spin_minutes)

        ctrl_bar.addWidget(QLabel("Toc do:"))
        self.combo_fps = QComboBox()
        self.combo_fps.addItems(["25 FPS", "24 FPS", "30 FPS", "Toi da (Max)"])
        self.combo_fps.currentIndexChanged.connect(self._on_fps_changed)
        ctrl_bar.addWidget(self.combo_fps)

        ctrl_bar.addWidget(QLabel("Heatmap:"))
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["Ca 2 VDV", "VDV san tren (FAR)", "VDV san duoi (NEAR)"])
        self.combo_mode.currentIndexChanged.connect(self._on_mode_changed)
        ctrl_bar.addWidget(self.combo_mode)

        ctrl_bar.addStretch(1)

        self.btn_start = QPushButton("Bat dau")
        self.btn_start.setObjectName("primaryBtn")
        self.btn_start.clicked.connect(self._start_or_resume)
        ctrl_bar.addWidget(self.btn_start)

        self.btn_pause = QPushButton("Tam dung")
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(self._toggle_pause)
        ctrl_bar.addWidget(self.btn_pause)

        self.btn_reset = QPushButton("Dat lai")
        self.btn_reset.clicked.connect(self._reset_all)
        ctrl_bar.addWidget(self.btn_reset)

        self.btn_export = QPushButton("Xuat Bao Cao (PNG + CSV)")
        self.btn_export.setObjectName("exportBtn")
        self.btn_export.clicked.connect(self._export_report)
        ctrl_bar.addWidget(self.btn_export)

        root_layout.addLayout(ctrl_bar)

        # --- Status & Progress Strip ---
        status_frame = QFrame()
        status_frame.setObjectName("statusFrame")
        status_layout = QHBoxLayout(status_frame)
        status_layout.setContentsMargins(12, 8, 12, 8)
        status_layout.setSpacing(16)

        init_status = (
            f"SAN SANG — Chon video de bat dau (Model mac dinh: {Path(self.onnx_path).name})"
            if self.onnx_path
            else "SAN SANG — Chon video & model ONNX de bat dau"
        )
        self.lbl_status = QLabel(init_status)
        self.lbl_status.setObjectName("statusBadgeIdle")
        status_layout.addWidget(self.lbl_status)

        self.lbl_fps = QLabel("FPS: --")
        self.lbl_fps.setFixedWidth(155)
        status_layout.addWidget(self.lbl_fps)

        self.lbl_time = QLabel("Da ghi: 00:00 / 10:00  (Bo qua: 00:00)")
        status_layout.addWidget(self.lbl_time)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        self.progress.setFixedWidth(220)
        status_layout.addWidget(self.progress)

        root_layout.addWidget(status_frame)

        # --- Main Split View: Video (Left) + 2D Court Heatmap (Right) ---
        splitter = QSplitter(Qt.Orientation.Horizontal)

        self.lbl_video = QLabel("Khung hinh Video\n(Chon video de bat dau)")
        self.lbl_video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_video.setObjectName("canvasBox")
        self.lbl_video.setMinimumSize(640, 420)
        splitter.addWidget(self.lbl_video)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)

        self.lbl_heatmap = QLabel("2D Court Heatmap")
        self.lbl_heatmap.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_heatmap.setObjectName("canvasBox")
        self.lbl_heatmap.setMinimumSize(320, 480)
        right_layout.addWidget(self.lbl_heatmap, stretch=1)

        self.lbl_stats = QLabel("Thong ke vung hoat dong se cap nhat khi co du lieu...")
        self.lbl_stats.setObjectName("statsBox")
        self.lbl_stats.setWordWrap(True)
        right_layout.addWidget(self.lbl_stats)

        splitter.addWidget(right_panel)
        splitter.setSizes([920, 400])
        root_layout.addWidget(splitter, stretch=1)

        # Bottom file info bar
        self.lbl_files = QLabel(self._format_file_bar())
        self.lbl_files.setObjectName("mutedLabel")
        root_layout.addWidget(self.lbl_files)

    def _apply_dark_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background-color: #14181f; color: #e6edf3; font-family: 'Segoe UI', sans-serif; font-size: 13px; }
            QPushButton { background-color: #242c37; border: 1px solid #384352; border-radius: 6px; padding: 7px 14px; font-weight: 600; }
            QPushButton:hover { background-color: #2f3a48; }
            QPushButton:disabled { color: #6e7681; background-color: #1b2028; }
            QPushButton#primaryBtn { background-color: #1f883d; border-color: #2ea043; color: #ffffff; }
            QPushButton#primaryBtn:hover { background-color: #239a44; }
            QPushButton#exportBtn { background-color: #1f6feb; border-color: #388bfd; color: #ffffff; }
            QPushButton#exportBtn:hover { background-color: #388bfd; }
            QComboBox, QDoubleSpinBox { background-color: #1c2128; border: 1px solid #384352; border-radius: 5px; padding: 5px 8px; }
            QFrame#statusFrame { background-color: #1c2128; border: 1px solid #30363d; border-radius: 8px; }
            QLabel#canvasBox { background-color: #0d1117; border: 1px solid #30363d; border-radius: 8px; color: #8b949e; }
            QLabel#statsBox { background-color: #1c2128; border: 1px solid #30363d; border-radius: 8px; padding: 8px 10px; font-size: 12px; color: #c9d1d9; }
            QLabel#mutedLabel { color: #8b949e; font-size: 12px; }
            QLabel#statusBadgeIdle { color: #8b949e; font-weight: 700; }
            QLabel#statusBadgeRec { color: #3fb950; font-weight: 700; }
            QLabel#statusBadgePaused { color: #f0883e; font-weight: 700; }
            QProgressBar { background-color: #0d1117; border: 1px solid #30363d; border-radius: 5px; text-align: center; height: 20px; }
            QProgressBar::chunk { background-color: #2ea043; border-radius: 4px; }
            """
        )

    def _format_file_bar(self) -> str:
        v = Path(self.video_path).name if self.video_path else "(chua chon)"
        m = Path(self.onnx_path).name if self.onnx_path else "(chua chon)"
        return f"Video: {v}   |   Model ONNX: {m}"

    def _current_mode_key(self) -> str:
        idx = self.combo_mode.currentIndex()
        return ("both", "far", "near")[idx]

    def _current_target_fps(self) -> float:
        idx = self.combo_fps.currentIndex()
        return (25.0, 24.0, 30.0, 0.0)[idx]

    def _on_fps_changed(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.set_target_fps(self._current_target_fps())

    def _choose_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Chon Video Cau Long", str(ROOT_DIR / "data"), "Video (*.mp4 *.mkv *.avi *.mov)"
        )
        if path:
            self.video_path = path
            self.lbl_files.setText(self._format_file_bar())

    def _choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Chon Model ONNX", str(ROOT_DIR / "weights"), "ONNX Model (*.onnx)"
        )
        if path:
            self.onnx_path = path
            self.lbl_files.setText(self._format_file_bar())

    def _on_mode_changed(self) -> None:
        mode = self._current_mode_key()
        if self.worker is not None and self.worker.isRunning():
            self.worker.set_heatmap_mode(mode)
        else:
            self._refresh_empty_heatmap()

    def _refresh_empty_heatmap(self) -> None:
        hm = self.engine.render_heatmap(mode=self._current_mode_key())
        self._set_pixmap_fit(self.lbl_heatmap, bgr_to_qimage(hm))

    def _set_pixmap_fit(self, label: QLabel, img: QImage) -> None:
        pix = QPixmap.fromImage(img)
        scaled = pix.scaled(
            label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        label.setPixmap(scaled)

    def _start_or_resume(self) -> None:
        if not self.video_path:
            QMessageBox.warning(self, "Thieu Video", "Hay chon file video cau long truoc.")
            return
        if not self.onnx_path:
            QMessageBox.warning(
                self,
                "Thieu Model ONNX",
                "Hay chon file .onnx da export tu Module 2 (vd: weights/badminton_net.onnx).",
            )
            return

        if self.worker is not None and self.worker.isRunning():
            self._is_paused = False
            self.worker.set_paused(False)
            self.btn_pause.setText("Tam dung")
            return

        self.engine = BadmintonHeatmapEngine(target_minutes=float(self.spin_minutes.value()))
        self._is_paused = False
        self.worker = VideoInferenceWorker(
            video_path=self.video_path,
            onnx_path=self.onnx_path,
            engine=self.engine,
            heatmap_mode=self._current_mode_key(),
            target_fps=self._current_target_fps(),
        )
        self.worker.frame_ready.connect(self._on_frame_ready)
        self.worker.finished_run.connect(self._on_finished)
        self.worker.error_occurred.connect(self._on_error)
        self.worker.start()

        self.btn_start.setEnabled(False)
        self.btn_pause.setEnabled(True)
        self.btn_pause.setText("Tam dung")
        self.spin_minutes.setEnabled(False)

    def _toggle_pause(self) -> None:
        if self.worker is None or not self.worker.isRunning():
            return
        self._is_paused = not self._is_paused
        self.worker.set_paused(self._is_paused)
        self.btn_pause.setText("Tiep tuc" if self._is_paused else "Tam dung")

    def _reset_all(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(2000)
        self.engine.reset()
        self.btn_start.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.spin_minutes.setEnabled(True)
        self.progress.setValue(0)
        self.lbl_fps.setText("FPS: --")
        self.lbl_time.setText(f"Da ghi: 00:00 / {self._fmt_sec(self.spin_minutes.value() * 60)}  (Bo qua: 00:00)")
        self.lbl_status.setText("DA DAT LAI — San sang chay moi")
        self.lbl_status.setObjectName("statusBadgeIdle")
        self.lbl_status.style().polish(self.lbl_status)
        self._refresh_empty_heatmap()

    def _on_frame_ready(self, video_img: QImage, heatmap_img, info: dict) -> None:
        self._set_pixmap_fit(self.lbl_video, video_img)
        if heatmap_img is not None:
            self._set_pixmap_fit(self.lbl_heatmap, heatmap_img)

        self.lbl_fps.setText(f"FPS: {info['fps']:.1f} ({info['infer_ms']:.0f}ms)")
        act = info["active_sec"]
        tgt = max(1.0, info["target_sec"])
        psd = info["paused_sec"]
        self.lbl_time.setText(f"Da ghi: {self._fmt_sec(act)} / {self._fmt_sec(tgt)}  (Bo qua: {self._fmt_sec(psd)})")
        self.progress.setValue(min(1000, int(1000.0 * act / tgt)))

        if info["is_recording"]:
            self.lbl_status.setText(f"● DANG GHI HEATMAP (p={info['valid_prob']:.2f})")
            self.lbl_status.setObjectName("statusBadgeRec")
        else:
            self.lbl_status.setText(f"⏸ TU DONG TAM DUNG — {info['pause_reason']}")
            self.lbl_status.setObjectName("statusBadgePaused")
        self.lbl_status.style().polish(self.lbl_status)

        # Update zone stats text periodically
        if self.engine.recorded_frames % 25 == 0 and self.engine.recorded_frames > 0:
            self._update_stats_box()

    def _update_stats_box(self) -> None:
        st = self.engine.compute_zone_stats()
        f = st["far_player"]
        n = st["near_player"]
        self.lbl_stats.setText(
            f"VDV San Tren (FAR):  Truoc {f['front_pct']}% | Giua {f['mid_pct']}% | Sau {f['back_pct']}%\n"
            f"VDV San Duoi (NEAR): Truoc {n['front_pct']}% | Giua {n['mid_pct']}% | Sau {n['back_pct']}%"
        )

    def _on_finished(self, msg: str) -> None:
        self.btn_start.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.spin_minutes.setEnabled(True)
        self._update_stats_box()
        self._refresh_empty_heatmap()
        self.lbl_status.setText(f"✔ HOAN TAT — {msg}")
        self.lbl_status.setObjectName("statusBadgeRec")
        self.lbl_status.style().polish(self.lbl_status)

    def _on_error(self, msg: str) -> None:
        self.btn_start.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.spin_minutes.setEnabled(True)
        QMessageBox.critical(self, "Loi", msg)

    def _export_report(self) -> None:
        if self.engine.recorded_frames == 0:
            QMessageBox.information(self, "Chua co du lieu", "Chua co frame heatmap nao duoc ghi de xuat.")
            return
        out_dir = QFileDialog.getExistingDirectory(self, "Chon thu muc luu Bao Cao Heatmap", str(ROOT_DIR))
        if not out_dir:
            return
        prefix = Path(self.video_path).stem if self.video_path else "badminton"
        paths = self.engine.export_report(out_dir, prefix=prefix)
        QMessageBox.information(
            self,
            "Xuat bao cao thanh cong",
            "Da luu:\n" + "\n".join(f"- {p.name}" for p in paths.values()),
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
