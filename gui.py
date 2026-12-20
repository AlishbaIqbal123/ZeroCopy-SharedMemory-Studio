"""Modern PyQt6 Desktop GUI & Live Hardware Telemetry Dashboard.

Implements Task 1 & Task 4 GUI requirements:
- Dynamic RAM Allocation Slider (0.25 GB to 24 GB with 4/8/16/24 GB quick presets)
- CPU Core Selection Dropdown (1, 2, 4, 8, 16 Cores)
- Live Hardware Telemetry Dashboard:
    * Custom-painted circular RAM utilization gauge + SharedMemory buffer badge
    * Per-core CPU utilization bars lighting up during multiprocessing Pool runs
    * Real-time rolling CPU/RAM utilization history chart
- Automated Speedup (S = T1 / Tp) & Efficiency (E = S / p) live Matplotlib graphs
- Before / After zero-copy image preview directly from shared RAM
- Zero-Copy SharedMemory vs. Traditional Pickled IPC comparison runner
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import sys
import time
from typing import Any

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PIL import Image
from PyQt6.QtCore import QRectF, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from benchmark import (
    BenchmarkPoint,
    BenchmarkSuiteResult,
    default_core_sweep,
    export_benchmark_artifacts,
    render_benchmark_figure,
    run_benchmark_suite,
)
from shared_engine import (
    CORE_PRESETS,
    ExecutionReport,
    HardwareSnapshot,
    RAM_PRESET_GB,
    SharedMemoryEngine,
    WORKLOAD_IMAGE_BATCH,
    WORKLOAD_MATRIX_ANALYTICS,
    compute_dataset_spec_for_ram,
    get_hardware_snapshot,
    get_safe_max_allocatable_gb,
)


APP_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0b1220;
    color: #e2e8f0;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 12px;
}
QFrame#Card {
    background-color: #111b2e;
    border: 1px solid #1e2d48;
    border-radius: 10px;
}
QFrame#KpiCard {
    background-color: #111b2e;
    border: 1px solid #223454;
    border-radius: 10px;
}
QLabel#SectionTitle {
    color: #f8fafc;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.3px;
}
QLabel#Muted {
    color: #94a3b8;
    font-size: 11px;
}
QLabel#KpiValue {
    color: #38bdf8;
    font-size: 19px;
    font-weight: 700;
}
QLabel#KpiTitle {
    color: #94a3b8;
    font-size: 10.5px;
    font-weight: 600;
}
QPushButton {
    background-color: #1e293b;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 7px;
    padding: 7px 12px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #26354d;
    border-color: #38bdf8;
}
QPushButton:disabled {
    background-color: #141c2b;
    color: #475569;
    border-color: #1e293b;
}
QPushButton#PrimaryBtn {
    background-color: #0284c7;
    border: 1px solid #38bdf8;
    color: #ffffff;
}
QPushButton#PrimaryBtn:hover {
    background-color: #0369a1;
}
QPushButton#AccentBtn {
    background-color: #059669;
    border: 1px solid #34d399;
    color: #ffffff;
}
QPushButton#AccentBtn:hover {
    background-color: #047857;
}
QPushButton#WarnBtn {
    background-color: #b45309;
    border: 1px solid #f59e0b;
    color: #ffffff;
}
QPushButton#WarnBtn:hover {
    background-color: #92400e;
}
QPushButton#PresetChip {
    background-color: #162238;
    border: 1px solid #263859;
    border-radius: 6px;
    padding: 4px 6px;
    font-size: 11px;
}
QPushButton#PresetChip:hover {
    border-color: #38bdf8;
    color: #ffffff;
}
QComboBox {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 10px;
    color: #f8fafc;
}
QComboBox QAbstractItemView {
    background-color: #0f172a;
    color: #f8fafc;
    selection-background-color: #0284c7;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #1e293b;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #38bdf8;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #f8fafc;
    border: 2px solid #38bdf8;
    width: 15px;
    height: 15px;
    margin: -5px 0;
    border-radius: 8px;
}
QProgressBar {
    background-color: #0f172a;
    border: 1px solid #243554;
    border-radius: 5px;
    text-align: center;
    color: #e2e8f0;
    font-size: 10.5px;
    font-weight: 600;
}
QProgressBar::chunk {
    background-color: #38bdf8;
    border-radius: 4px;
}
QTabWidget::pane {
    border: 1px solid #1e2d48;
    border-radius: 8px;
    background-color: #111b2e;
    top: -1px;
}
QTabBar::tab {
    background-color: #0f172a;
    color: #94a3b8;
    padding: 8px 16px;
    margin-right: 4px;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    border: 1px solid #1e2d48;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #111b2e;
    color: #38bdf8;
    border-bottom-color: #111b2e;
}
QTableWidget {
    background-color: #0f172a;
    alternate-background-color: #131f36;
    gridline-color: #1e2d48;
    border: 1px solid #1e2d48;
    border-radius: 6px;
}
QHeaderView::section {
    background-color: #16233b;
    color: #cbd5e1;
    padding: 6px;
    border: none;
    border-right: 1px solid #243554;
    font-weight: 700;
}
QTextEdit {
    background-color: #0a101d;
    border: 1px solid #1e2d48;
    border-radius: 6px;
    font-family: "Cascadia Code", "Consolas", monospace;
    font-size: 11px;
    color: #cbd5e1;
}
QScrollBar:vertical {
    background: #0b1220;
    width: 8px;
    margin: 0px;
}
QScrollBar::handle:vertical {
    background: #2b3f63;
    border-radius: 4px;
    min-height: 24px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
"""


# ---------------------------------------------------------------------------
# Custom Painted Telemetry Widgets
# ---------------------------------------------------------------------------

class CircularRamGauge(QWidget):
    """Smooth custom-painted circular donut gauge for live system + shared RAM."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(156, 156)
        self._percent = 0.0
        self._used_gb = 0.0
        self._total_gb = 16.0
        self._shm_gb = 0.0

    def update_values(self, percent: float, used_gb: float, total_gb: float, shm_gb: float) -> None:
        self._percent = max(0.0, min(100.0, float(percent)))
        self._used_gb = float(used_gb)
        self._total_gb = max(0.1, float(total_gb))
        self._shm_gb = max(0.0, float(shm_gb))
        self.update()

    def paintEvent(self, event: Any) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        side = min(self.width(), self.height())
        margin = 14
        rect = QRectF(
            (self.width() - side) / 2 + margin,
            (self.height() - side) / 2 + margin,
            side - 2 * margin,
            side - 2 * margin,
        )

        # Background track
        track_pen = QPen(QColor("#1e293b"), 13, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(track_pen)
        painter.drawArc(rect, 0, 360 * 16)

        # Active RAM arc
        if self._percent < 65:
            arc_color = QColor("#38bdf8")
        elif self._percent < 85:
            arc_color = QColor("#f59e0b")
        else:
            arc_color = QColor("#ef4444")

        val_pen = QPen(arc_color, 13, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(val_pen)
        span_angle = int(-self._percent * 3.6 * 16)
        painter.drawArc(rect, 90 * 16, span_angle)

        # Highlight SharedMemory slice inside the gauge in emerald
        if self._shm_gb > 0 and self._total_gb > 0:
            shm_pct = min(self._percent, (self._shm_gb / self._total_gb) * 100.0)
            shm_pen = QPen(QColor("#34d399"), 6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            painter.setPen(shm_pen)
            inner = rect.adjusted(11, 11, -11, -11)
            painter.drawArc(inner, 90 * 16, int(-shm_pct * 3.6 * 16))

        # Center text
        fam = self.font().family() or "Segoe UI"
        painter.setPen(QColor("#f8fafc"))
        painter.setFont(QFont(fam, 15, QFont.Weight.Bold))
        painter.drawText(
            rect.adjusted(0, -16, 0, -16),
            Qt.AlignmentFlag.AlignCenter,
            f"{self._percent:.1f}%",
        )

        painter.setPen(QColor("#94a3b8"))
        painter.setFont(QFont(fam, 8, QFont.Weight.DemiBold))
        painter.drawText(
            rect.adjusted(0, 12, 0, 12),
            Qt.AlignmentFlag.AlignCenter,
            f"{self._used_gb:.1f} / {self._total_gb:.1f} GB",
        )

        painter.setPen(QColor("#34d399" if self._shm_gb > 0 else "#64748b"))
        painter.setFont(QFont(fam, 8, QFont.Weight.Bold))
        shm_txt = f"SHM: {self._shm_gb * 1024:.0f} MB" if self._shm_gb < 1.0 else f"SHM: {self._shm_gb:.2f} GB"
        painter.drawText(
            rect.adjusted(0, 30, 0, 30),
            Qt.AlignmentFlag.AlignCenter,
            shm_txt if self._shm_gb > 0 else "SHM: Idle",
        )


class TelemetrySparkline(QWidget):
    """Lightweight live rolling sparkline for Aggregate CPU % and RAM %."""

    def __init__(self, max_points: int = 60, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(88)
        self._cpu: deque[float] = deque([0.0] * max_points, maxlen=max_points)
        self._ram: deque[float] = deque([0.0] * max_points, maxlen=max_points)

    def push(self, cpu_pct: float, ram_pct: float) -> None:
        self._cpu.append(max(0.0, min(100.0, float(cpu_pct))))
        self._ram.append(max(0.0, min(100.0, float(ram_pct))))
        self.update()

    def paintEvent(self, event: Any) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        pad_l, pad_r, pad_t, pad_b = 8, 8, 18, 8
        plot_w = max(1, w - pad_l - pad_r)
        plot_h = max(1, h - pad_t - pad_b)

        p.fillRect(self.rect(), QColor("#0c1424"))
        p.setPen(QPen(QColor("#1e2d48"), 1))
        p.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 6, 6)

        # Horizontal grid lines (25%, 50%, 75%)
        grid_pen = QPen(QColor("#1b2a44"), 1, Qt.PenStyle.DashLine)
        p.setPen(grid_pen)
        for frac in (0.25, 0.5, 0.75):
            y = int(pad_t + plot_h * frac)
            p.drawLine(pad_l, y, pad_l + plot_w, y)

        # Legend
        fam = self.font().family() or "Segoe UI"
        p.setFont(QFont(fam, 8, QFont.Weight.Bold))
        p.setPen(QColor("#34d399"))
        p.drawText(pad_l + 4, 13, f"CPU {self._cpu[-1]:.0f}%")
        p.setPen(QColor("#38bdf8"))
        p.drawText(pad_l + 82, 13, f"RAM {self._ram[-1]:.0f}%")

        def _draw_series(series: deque[float], color: str) -> None:
            n = len(series)
            if n < 2:
                return
            pen = QPen(QColor(color), 2.0)
            p.setPen(pen)
            step = plot_w / (n - 1)
            prev_x = pad_l
            prev_y = pad_t + plot_h * (1.0 - series[0] / 100.0)
            for idx in range(1, n):
                x = pad_l + idx * step
                y = pad_t + plot_h * (1.0 - series[idx] / 100.0)
                p.drawLine(int(prev_x), int(prev_y), int(x), int(y))
                prev_x, prev_y = x, y

        _draw_series(self._ram, "#38bdf8")
        _draw_series(self._cpu, "#34d399")


# ---------------------------------------------------------------------------
# Background QThread Workers (Keep GUI & Live Telemetry 100% Responsive)
# ---------------------------------------------------------------------------

class AllocateWorker(QThread):
    progress = pyqtSignal(str, float)
    finished_ok = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(
        self,
        engine: SharedMemoryEngine,
        workload: str,
        target_ram_gb: float,
        image_folder: str | None,
        enforce_safe_limit: bool,
    ) -> None:
        super().__init__()
        self.engine = engine
        self.workload = workload
        self.target_ram_gb = target_ram_gb
        self.image_folder = image_folder
        self.enforce_safe_limit = enforce_safe_limit

    def run(self) -> None:
        try:
            spec = self.engine.allocate(
                workload=self.workload,
                target_ram_gb=self.target_ram_gb,
                image_folder=self.image_folder,
                enforce_safe_limit=self.enforce_safe_limit,
                progress_cb=lambda msg, frac: self.progress.emit(msg, frac),
            )
            self.finished_ok.emit(spec)
        except Exception as exc:
            self.failed.emit(str(exc))


class ParallelRunWorker(QThread):
    progress = pyqtSignal(str, float)
    finished_ok = pyqtSignal(object)  # ExecutionReport
    failed = pyqtSignal(str)

    def __init__(
        self,
        engine: SharedMemoryEngine,
        num_workers: int,
        intensity: int,
        use_map_async: bool,
    ) -> None:
        super().__init__()
        self.engine = engine
        self.num_workers = num_workers
        self.intensity = intensity
        self.use_map_async = use_map_async

    def run(self) -> None:
        try:
            report = self.engine.run_parallel(
                num_workers=self.num_workers,
                intensity=self.intensity,
                use_map_async=self.use_map_async,
                progress_cb=lambda msg, frac: self.progress.emit(msg, frac),
            )
            self.finished_ok.emit(report)
        except Exception as exc:
            self.failed.emit(str(exc))


class BenchmarkWorker(QThread):
    status_update = pyqtSignal(str)
    point_ready = pyqtSignal(object, int, int)  # BenchmarkPoint, idx, total
    finished_ok = pyqtSignal(object)  # BenchmarkSuiteResult
    failed = pyqtSignal(str)

    def __init__(
        self,
        engine: SharedMemoryEngine,
        core_counts: list[int],
        intensity: int,
        use_map_async: bool,
    ) -> None:
        super().__init__()
        self.engine = engine
        self.core_counts = core_counts
        self.intensity = intensity
        self.use_map_async = use_map_async
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            res = run_benchmark_suite(
                engine=self.engine,
                core_counts=self.core_counts,
                intensity=self.intensity,
                use_map_async=self.use_map_async,
                on_point=lambda pt, i, n: self.point_ready.emit(pt, i, n),
                on_status=lambda msg: self.status_update.emit(msg),
                cancel_check=lambda: self._cancelled,
            )
            self.finished_ok.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


class IpcCompareWorker(QThread):
    finished_ok = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, engine: SharedMemoryEngine, num_workers: int, intensity: int) -> None:
        super().__init__()
        self.engine = engine
        self.num_workers = num_workers
        self.intensity = intensity

    def run(self) -> None:
        try:
            res = self.engine.compare_zero_copy_vs_ipc(
                num_workers=self.num_workers,
                sample_items=128,
                intensity=max(1, min(2, self.intensity)),
            )
            self.finished_ok.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


# ---------------------------------------------------------------------------
# Main Desktop Window
# ---------------------------------------------------------------------------

def _resource_dir() -> Path:
    """Return directory containing bundled read-only assets (works in source & PyInstaller EXE)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass)
    return Path(__file__).resolve().parent


def _app_output_dir() -> Path:
    """Return writable directory next to the EXE (or project root when running from source)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _pil_to_pixmap(img: Image.Image, max_size: int = 260) -> QPixmap:
    rgb = img.convert("RGB").copy()
    rgb.thumbnail((max_size, max_size))
    w, h = rgb.size
    data = rgb.tobytes("raw", "RGB")
    qimg = QImage(data, w, h, w * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


class ZeroCopyDashboardWindow(QMainWindow):
    """Main PyQt6 application window for Zero-Copy In-Memory Parallel Processing."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ZeroCopy RAM Engine — Multi-Core Shared Memory & Speedup Profiler")
        self.resize(1380, 860)
        self.setStyleSheet(APP_STYLESHEET)

        self.engine = SharedMemoryEngine()
        self.hw_init: HardwareSnapshot = get_hardware_snapshot(per_cpu_interval=None)
        self.last_benchmark: BenchmarkSuiteResult | None = None
        self.live_points: list[BenchmarkPoint] = []
        self.active_thread: QThread | None = None
        self.selected_image_folder: str | None = None
        self._auto_benchmark_after_alloc = False

        # Pre-wire starter sample_data/images if present (works both from source & frozen EXE)
        default_samples = _resource_dir() / "sample_data" / "images"
        if default_samples.exists() and any(default_samples.glob("*.png")):
            self.selected_image_folder = str(default_samples)

        self._core_bars: list[QProgressBar] = []
        self._core_pct_labels: list[QLabel] = []
        self._kpi_values: dict[str, QLabel] = {}

        self._build_ui()
        self._update_dataset_preview_label()

        # Start non-blocking live telemetry timer (350 ms)
        self._telemetry_timer = QTimer(self)
        self._telemetry_timer.timeout.connect(self._poll_telemetry)
        self._telemetry_timer.start(350)
        self._poll_telemetry()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(10)

        # Header Bar
        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title_lbl = QLabel("Zero-Copy RAM Parallel Processing Studio")
        title_lbl.setStyleSheet("font-size: 18px; font-weight: 800; color: #f8fafc;")
        sub_lbl = QLabel(
            "multiprocessing.shared_memory  •  GIL-Bypassing Process Pool  •  "
            "In-Memory Chunking  •  Real-Time Telemetry & Speedup Benchmarking"
        )
        sub_lbl.setObjectName("Muted")
        title_box.addWidget(title_lbl)
        title_box.addWidget(sub_lbl)

        self.status_pill = QLabel("● IDLE — Ready to Start")
        self.status_pill.setStyleSheet(
            "background-color: #16233b; border: 1px solid #2b426b; border-radius: 14px; "
            "padding: 6px 14px; color: #38bdf8; font-weight: 700;"
        )
        self.help_btn = QPushButton("? How It Works")
        self.help_btn.setToolTip("Open a simple 3-step guide explaining every feature and metric")
        self.help_btn.clicked.connect(self._show_help_dialog)
        header.addLayout(title_box, 1)
        header.addWidget(self.help_btn, 0, Qt.AlignmentFlag.AlignRight)
        header.addWidget(self.status_pill, 0, Qt.AlignmentFlag.AlignRight)
        outer.addLayout(header)

        # Top KPI Strip
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        kpi_specs = [
            ("shm_size", "SHARED RAM BUFFER", "0 MB", "#34d399"),
            ("last_time", "EXECUTION TIME (Tp)", "—", "#38bdf8"),
            ("speedup", "PEAK SPEEDUP (S = T1/Tp)", "—", "#a78bfa"),
            ("efficiency", "EFFICIENCY (E = S/p)", "—", "#f59e0b"),
            ("bandwidth", "RAM BANDWIDTH", "—", "#22d3ee"),
            ("ipc_saved", "ZERO-COPY IPC AVOIDED", "—", "#4ade80"),
        ]
        for key, title, init_val, color in kpi_specs:
            card = QFrame()
            card.setObjectName("KpiCard")
            lay = QVBoxLayout(card)
            lay.setContentsMargins(12, 8, 12, 8)
            lay.setSpacing(2)
            t_lbl = QLabel(title)
            t_lbl.setObjectName("KpiTitle")
            v_lbl = QLabel(init_val)
            v_lbl.setObjectName("KpiValue")
            v_lbl.setStyleSheet(f"color: {color}; font-size: 17px; font-weight: 800;")
            lay.addWidget(t_lbl)
            lay.addWidget(v_lbl)
            self._kpi_values[key] = v_lbl
            kpi_row.addWidget(card)
        outer.addLayout(kpi_row)

        # Main Splitter: Left Resource Allocator | Right Telemetry + Benchmark Workspace
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(6)
        left_panel = self._build_left_allocator()
        right_panel = self._build_right_workspace()
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([415, 965])
        outer.addWidget(splitter, 1)

    def _build_left_allocator(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(410)
        scroll.setMaximumWidth(450)

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(6)

        # Guided Step Banner (Simple, friendly onboarding hint)
        self.guide_banner = QLabel(
            "Quick Start: Click 'Quick Start Demo' below, or follow Steps 1 → 2 → 3."
        )
        self.guide_banner.setWordWrap(True)
        self.guide_banner.setStyleSheet(
            "background-color: #0e2439; border: 1px solid #1d4e78; border-radius: 8px; "
            "padding: 7px 10px; color: #7dd3fc; font-size: 11px; font-weight: 600;"
        )
        layout.addWidget(self.guide_banner)

        # Card 1: Host Hardware Summary
        hw_card = QFrame()
        hw_card.setObjectName("Card")
        hw_lay = QVBoxLayout(hw_card)
        hw_lay.setContentsMargins(10, 7, 10, 7)
        hw_lay.setSpacing(3)
        hw_title = QLabel("Your Computer Hardware")
        hw_title.setObjectName("SectionTitle")
        hw_lay.addWidget(hw_title)

        self.hw_info_lbl = QLabel(
            f"CPU: {self.hw_init.physical_cores} Physical / {self.hw_init.logical_cores} Logical Cores\n"
            f"RAM: {self.hw_init.total_ram_gb:.2f} GB Total | "
            f"{self.hw_init.available_ram_gb:.2f} GB Available"
        )
        self.hw_info_lbl.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        hw_lay.addWidget(self.hw_info_lbl)
        layout.addWidget(hw_card)

        # Card 2: Dynamic RAM Allocation Slider
        ram_card = QFrame()
        ram_card.setObjectName("Card")
        ram_lay = QVBoxLayout(ram_card)
        ram_lay.setContentsMargins(10, 7, 10, 7)
        ram_lay.setSpacing(5)

        ram_hdr = QHBoxLayout()
        ram_title = QLabel("Step 1 — RAM Allocation Slider")
        ram_title.setObjectName("SectionTitle")
        self.ram_val_lbl = QLabel("0.50 GB")
        self.ram_val_lbl.setStyleSheet("color: #38bdf8; font-size: 13px; font-weight: 800;")
        ram_hdr.addWidget(ram_title)
        ram_hdr.addStretch()
        ram_hdr.addWidget(self.ram_val_lbl)
        ram_lay.addLayout(ram_hdr)

        # Slider maps to RAM_PRESET_GB indices (0.25, 0.5, 1, 2, 4, 8, 16, 24 GB)
        self.ram_slider = QSlider(Qt.Orientation.Horizontal)
        self.ram_slider.setMinimum(0)
        self.ram_slider.setMaximum(len(RAM_PRESET_GB) - 1)
        default_idx = 4 if self.hw_init.available_ram_gb >= 6.0 else 1
        self.ram_slider.setValue(default_idx)
        self.ram_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.ram_slider.setTickInterval(1)
        self.ram_slider.setToolTip("Drag or click a preset chip to choose how much RAM to allocate")
        self.ram_slider.valueChanged.connect(self._on_ram_slider_changed)
        ram_lay.addWidget(self.ram_slider)

        chip_grid = QGridLayout()
        chip_grid.setSpacing(4)
        for idx, gb in enumerate(RAM_PRESET_GB):
            lbl = f"{int(gb)} GB" if gb >= 1 else f"{int(gb * 1024)} MB"
            btn = QPushButton(lbl)
            btn.setObjectName("PresetChip")
            btn.clicked.connect(lambda _checked=False, i=idx: self.ram_slider.setValue(i))
            chip_grid.addWidget(btn, idx // 4, idx % 4)
        ram_lay.addLayout(chip_grid)

        self.safe_ram_chk = QCheckBox("Auto-cap to safe available host RAM (prevents crashes)")
        self.safe_ram_chk.setChecked(True)
        self.safe_ram_chk.setToolTip("Keeps OS RAM headroom safe on 8-16 GB laptops")
        self.safe_ram_chk.toggled.connect(self._update_dataset_preview_label)
        ram_lay.addWidget(self.safe_ram_chk)

        self.dataset_preview_lbl = QLabel("")
        self.dataset_preview_lbl.setWordWrap(True)
        self.dataset_preview_lbl.setStyleSheet(
            "background-color: #0c1424; border: 1px solid #1e2d48; border-radius: 6px; "
            "padding: 5px 7px; color: #93c5fd; font-size: 10.5px;"
        )
        ram_lay.addWidget(self.dataset_preview_lbl)
        layout.addWidget(ram_card)

        # Card 3: CPU Core & Workload Configuration
        cfg_card = QFrame()
        cfg_card.setObjectName("Card")
        cfg_lay = QVBoxLayout(cfg_card)
        cfg_lay.setContentsMargins(10, 7, 10, 7)
        cfg_lay.setSpacing(5)

        cfg_title = QLabel("Step 2 — CPU Cores & Task Type")
        cfg_title.setObjectName("SectionTitle")
        cfg_lay.addWidget(cfg_title)

        core_row = QHBoxLayout()
        core_row.addWidget(QLabel("CPU Cores:"))
        self.core_combo = QComboBox()
        self.core_combo.setToolTip("Number of parallel worker processes to launch (bypasses Python GIL)")
        for c in CORE_PRESETS:
            tag = " (host limit)" if c == self.hw_init.logical_cores else (
                " (oversubscribed)" if c > self.hw_init.logical_cores else ""
            )
            self.core_combo.addItem(f"{c} Core{'s' if c > 1 else ''}{tag}", c)
        best_core_idx = 0
        for i, c in enumerate(CORE_PRESETS):
            if c <= self.hw_init.logical_cores:
                best_core_idx = i
        self.core_combo.setCurrentIndex(best_core_idx)
        core_row.addWidget(self.core_combo, 1)
        cfg_lay.addLayout(core_row)

        wl_row = QHBoxLayout()
        wl_row.addWidget(QLabel("Workload:"))
        self.workload_combo = QComboBox()
        self.workload_combo.setToolTip("Choose between 500+ high-res images or float32 matrix analytics")
        self.workload_combo.addItem("High-Res Image Batch (500+ Images)", WORKLOAD_IMAGE_BATCH)
        self.workload_combo.addItem("Parallel Matrix Analytics (float32)", WORKLOAD_MATRIX_ANALYTICS)
        self.workload_combo.currentIndexChanged.connect(self._update_dataset_preview_label)
        wl_row.addWidget(self.workload_combo, 1)
        cfg_lay.addLayout(wl_row)

        int_row = QHBoxLayout()
        int_row.addWidget(QLabel("Load / Pool:"))
        self.intensity_combo = QComboBox()
        self.intensity_combo.addItem("Light (1x)", 1)
        self.intensity_combo.addItem("Standard (2x)", 2)
        self.intensity_combo.addItem("Heavy (4x)", 4)
        self.intensity_combo.setCurrentIndex(1)
        self.sched_combo = QComboBox()
        self.sched_combo.addItem("map_async", True)
        self.sched_combo.addItem("starmap", False)
        int_row.addWidget(self.intensity_combo, 1)
        int_row.addWidget(self.sched_combo, 1)
        cfg_lay.addLayout(int_row)

        folder_row = QHBoxLayout()
        self.folder_btn = QPushButton("Choose Image Folder...")
        self.folder_btn.setToolTip("Optional: pick your own folder of PNG/JPG images to load into RAM")
        self.folder_btn.clicked.connect(self._pick_image_folder)
        self.folder_lbl = QLabel(
            f"Folder: {Path(self.selected_image_folder).name}" if self.selected_image_folder else "Built-in HD Images"
        )
        self.folder_lbl.setObjectName("Muted")
        folder_row.addWidget(self.folder_btn)
        folder_row.addWidget(self.folder_lbl, 1)
        cfg_lay.addLayout(folder_row)

        layout.addWidget(cfg_card)

        # Card 4: Simple Execution Actions (All visible without scrolling!)
        act_card = QFrame()
        act_card.setObjectName("Card")
        act_lay = QVBoxLayout(act_card)
        act_lay.setContentsMargins(10, 7, 10, 7)
        act_lay.setSpacing(6)

        act_title = QLabel("Step 3 — Run & Benchmark")
        act_title.setObjectName("SectionTitle")
        act_lay.addWidget(act_title)

        self.btn_quick_demo = QPushButton("★ Quick Start Demo (Auto Allocate + Benchmark)")
        self.btn_quick_demo.setObjectName("WarnBtn")
        self.btn_quick_demo.setToolTip("One-click demo: allocates shared RAM and benchmarks 1 → max cores automatically")
        self.btn_quick_demo.clicked.connect(self._on_quick_demo)
        act_lay.addWidget(self.btn_quick_demo)

        alloc_row = QHBoxLayout()
        alloc_row.setSpacing(6)
        self.btn_allocate = QPushButton("1. Allocate RAM")
        self.btn_allocate.setObjectName("PrimaryBtn")
        self.btn_allocate.setToolTip("Create input & output SharedMemory buffers in system RAM")
        self.btn_allocate.clicked.connect(self._on_allocate)
        self.btn_release = QPushButton("Release RAM")
        self.btn_release.setToolTip("Free and unlink SharedMemory buffers from RAM")
        self.btn_release.clicked.connect(self._on_release)
        self.btn_release.setEnabled(False)
        alloc_row.addWidget(self.btn_allocate, 3)
        alloc_row.addWidget(self.btn_release, 2)
        act_lay.addLayout(alloc_row)

        run_row = QHBoxLayout()
        run_row.setSpacing(6)
        self.btn_run_parallel = QPushButton("2. Run Selected Cores")
        self.btn_run_parallel.setObjectName("AccentBtn")
        self.btn_run_parallel.setEnabled(False)
        self.btn_run_parallel.setToolTip("Process the shared RAM dataset using the selected CPU core count")
        self.btn_run_parallel.clicked.connect(self._on_run_parallel)
        self.btn_benchmark = QPushButton("3. Speedup Sweep")
        self.btn_benchmark.setEnabled(False)
        self.btn_benchmark.setToolTip("Measure 1, 2, 4, ... cores and plot live Speedup & Efficiency curves")
        self.btn_benchmark.clicked.connect(self._on_run_benchmark)
        run_row.addWidget(self.btn_run_parallel, 1)
        run_row.addWidget(self.btn_benchmark, 1)
        act_lay.addLayout(run_row)

        extra_row = QHBoxLayout()
        extra_row.setSpacing(6)
        self.btn_ipc_demo = QPushButton("Zero-Copy vs IPC")
        self.btn_ipc_demo.setEnabled(False)
        self.btn_ipc_demo.setToolTip("Compare SharedMemory zero-copy against traditional pickled IPC queues")
        self.btn_ipc_demo.clicked.connect(self._on_ipc_compare)
        self.btn_export = QPushButton("Export Report")
        self.btn_export.setEnabled(False)
        self.btn_export.setToolTip("Save benchmark JSON, CSV table, and PNG curves to benchmarks/")
        self.btn_export.clicked.connect(self._on_export)
        extra_row.addWidget(self.btn_ipc_demo, 1)
        extra_row.addWidget(self.btn_export, 1)
        act_lay.addLayout(extra_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Ready")
        act_lay.addWidget(self.progress_bar)

        layout.addWidget(act_card)
        layout.addStretch()

        scroll.setWidget(panel)
        return scroll

    def _build_right_workspace(self) -> QWidget:
        right = QWidget()
        layout = QVBoxLayout(right)
        layout.setContentsMargins(6, 0, 0, 0)
        layout.setSpacing(10)

        # Top Section: Live Hardware Telemetry Dashboard (RAM Gauge + Per-Core CPU Bars)
        tele_card = QFrame()
        tele_card.setObjectName("Card")
        tele_lay = QHBoxLayout(tele_card)
        tele_lay.setContentsMargins(14, 10, 14, 10)
        tele_lay.setSpacing(16)

        # Left of Telemetry: Circular RAM Gauge
        ram_box = QVBoxLayout()
        ram_lbl = QLabel("Active System & Shared RAM")
        ram_lbl.setObjectName("SectionTitle")
        ram_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ram_gauge = CircularRamGauge()
        ram_box.addWidget(ram_lbl)
        ram_box.addWidget(self.ram_gauge, 1, Qt.AlignmentFlag.AlignCenter)
        tele_lay.addLayout(ram_box)

        # Center of Telemetry: Per-Core CPU Utilization Gauges
        cpu_box = QVBoxLayout()
        cpu_hdr = QHBoxLayout()
        cpu_lbl = QLabel(f"Live Per-Core CPU Utilization ({self.hw_init.logical_cores} Logical Cores)")
        cpu_lbl.setObjectName("SectionTitle")
        self.cpu_avg_lbl = QLabel("Aggregate: 0.0%")
        self.cpu_avg_lbl.setStyleSheet("color: #34d399; font-weight: 700;")
        cpu_hdr.addWidget(cpu_lbl)
        cpu_hdr.addStretch()
        cpu_hdr.addWidget(self.cpu_avg_lbl)
        cpu_box.addLayout(cpu_hdr)

        core_grid = QGridLayout()
        core_grid.setVerticalSpacing(6)
        core_grid.setHorizontalSpacing(16)
        cols = 2 if self.hw_init.logical_cores <= 8 else 4
        for core_idx in range(self.hw_init.logical_cores):
            cell = QHBoxLayout()
            cell.setSpacing(6)
            name = QLabel(f"C{core_idx:02d}")
            name.setFixedWidth(26)
            name.setStyleSheet("color: #94a3b8; font-weight: 700; font-size: 11px;")
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setFixedHeight(16)
            bar.setTextVisible(False)
            pct = QLabel("  0%")
            pct.setFixedWidth(36)
            pct.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            pct.setStyleSheet("color: #cbd5e1; font-size: 11px; font-weight: 600;")
            cell.addWidget(name)
            cell.addWidget(bar, 1)
            cell.addWidget(pct)
            self._core_bars.append(bar)
            self._core_pct_labels.append(pct)
            core_grid.addLayout(cell, core_idx // cols, core_idx % cols)
        cpu_box.addLayout(core_grid)

        self.sparkline = TelemetrySparkline(max_points=60)
        cpu_box.addWidget(self.sparkline)
        tele_lay.addLayout(cpu_box, 1)

        layout.addWidget(tele_card)

        # Bottom Section: Tabbed Graphs, Results Table, Image Preview & Logs
        self.tabs = QTabWidget()

        # Tab 1: Live Benchmark Curves (Matplotlib)
        tab_graphs = QWidget()
        g_lay = QVBoxLayout(tab_graphs)
        g_lay.setContentsMargins(8, 8, 8, 8)
        self.fig = Figure(figsize=(11.5, 3.8), dpi=105)
        self.canvas = FigureCanvasQTAgg(self.fig)
        render_benchmark_figure([], fig=self.fig)
        g_lay.addWidget(self.canvas, 1)

        self.ipc_summary_lbl = QLabel(
            "Zero-Copy Architecture: Workers attach to OS SharedMemory by name and process "
            "disjoint NumPy slices directly in RAM — eliminating pickle/IPC serialization overhead."
        )
        self.ipc_summary_lbl.setStyleSheet(
            "background-color: #0c1424; border: 1px solid #1e2d48; border-radius: 6px; "
            "padding: 7px 10px; color: #a7f3d0; font-size: 11.5px;"
        )
        g_lay.addWidget(self.ipc_summary_lbl)
        self.tabs.addTab(tab_graphs, "Speedup && Efficiency Graphs")

        # Tab 2: Benchmark Data Table
        tab_table = QWidget()
        t_lay = QVBoxLayout(tab_table)
        t_lay.setContentsMargins(8, 8, 8, 8)
        self.bench_table = QTableWidget(0, 8)
        self.bench_table.setAlternatingRowColors(True)
        self.bench_table.setHorizontalHeaderLabels([
            "Cores (p)",
            "Time Tp (s)",
            "Pool Init (s)",
            "Speedup (S)",
            "Efficiency (E)",
            "Items / sec",
            "BW (GB/s)",
            "IPC (Bytes)",
        ])
        self.bench_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        t_lay.addWidget(self.bench_table)
        self.tabs.addTab(tab_table, "Benchmark Metrics Table")

        # Tab 3: Before / After In-Memory Image Preview
        tab_preview = QWidget()
        p_lay = QVBoxLayout(tab_preview)
        p_lay.setContentsMargins(10, 10, 10, 10)
        p_info = QLabel(
            "Live Zero-Copy RAM Inspection — Sample frame read directly from input_shm "
            "vs. worker-written output_shm (no disk I/O)."
        )
        p_info.setObjectName("Muted")
        p_lay.addWidget(p_info)

        img_row = QHBoxLayout()
        self.before_img_lbl = QLabel("Input SharedMemory Frame\n(Allocate Image Workload)")
        self.after_img_lbl = QLabel("Output SharedMemory Frame\n(Run Parallel Pool)")
        for lbl in (self.before_img_lbl, self.after_img_lbl):
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setMinimumSize(270, 240)
            lbl.setStyleSheet(
                "background-color: #0c1424; border: 1px solid #243554; border-radius: 8px; color: #64748b;"
            )
        img_row.addWidget(self.before_img_lbl, 1)
        img_row.addWidget(self.after_img_lbl, 1)
        p_lay.addLayout(img_row, 1)
        self.tabs.addTab(tab_preview, "In-Memory Image Preview")

        # Tab 4: Execution & Telemetry Log
        tab_log = QWidget()
        l_lay = QVBoxLayout(tab_log)
        l_lay.setContentsMargins(8, 8, 8, 8)
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        l_lay.addWidget(self.log_view)
        self.tabs.addTab(tab_log, "Execution Log")

        layout.addWidget(self.tabs, 1)
        return right

    # ------------------------------------------------------------------
    # Helpers & Live Telemetry Polling
    # ------------------------------------------------------------------

    def _selected_ram_gb(self) -> float:
        return RAM_PRESET_GB[self.ram_slider.value()]

    def _on_ram_slider_changed(self) -> None:
        gb = self._selected_ram_gb()
        self.ram_val_lbl.setText(f"{gb:.2f} GB" if gb < 1 else f"{gb:.0f} GB")
        self._update_dataset_preview_label()

    def _update_dataset_preview_label(self) -> None:
        gb = self._selected_ram_gb()
        self.ram_val_lbl.setText(f"{gb:.2f} GB" if gb < 1 else f"{gb:.0f} GB")
        workload = self.workload_combo.currentData()
        safe_max = get_safe_max_allocatable_gb()
        eff_gb = min(gb, safe_max) if self.safe_ram_chk.isChecked() else gb
        spec = compute_dataset_spec_for_ram(target_ram_gb=eff_gb, workload=workload)
        clamp_note = (
            f"\nSafe-RAM Cap Active: host has ~{safe_max:.2f} GB safely allocatable."
            if (self.safe_ram_chk.isChecked() and gb > safe_max)
            else ""
        )
        if workload == WORKLOAD_IMAGE_BATCH:
            txt = (
                f"Planned Shared Buffer: {spec['actual_ram_gb']:.2f} GB "
                f"(In + Out)\nBatch: {spec['total_items']:,} images @ "
                f"{spec['image_resolution']}×{spec['image_resolution']} RGB (uint8){clamp_note}"
            )
        else:
            txt = (
                f"Planned Shared Buffer: {spec['actual_ram_gb']:.2f} GB "
                f"(In + Out)\nMatrix: {spec['total_items']:,} × {spec['matrix_cols']} (float32){clamp_note}"
            )
        self.dataset_preview_lbl.setText(txt)

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.log_view.append(f"[{ts}] {msg}")

    def _set_busy(self, busy: bool, status_text: str) -> None:
        self.btn_quick_demo.setEnabled(not busy)
        self.btn_allocate.setEnabled(not busy)
        self.btn_release.setEnabled((not busy) and self.engine.is_allocated)
        self.btn_run_parallel.setEnabled((not busy) and self.engine.is_allocated)
        self.btn_benchmark.setEnabled((not busy) and self.engine.is_allocated)
        self.btn_ipc_demo.setEnabled((not busy) and self.engine.is_allocated)
        self.btn_export.setEnabled((not busy) and (self.last_benchmark is not None))
        self.ram_slider.setEnabled(not busy)
        self.workload_combo.setEnabled(not busy)
        self.core_combo.setEnabled(not busy)
        color = "#f59e0b" if busy else ("#34d399" if self.engine.is_allocated else "#38bdf8")
        self.status_pill.setText(f"● {status_text}")
        self.status_pill.setStyleSheet(
            f"background-color: #16233b; border: 1px solid {color}; border-radius: 14px; "
            f"padding: 6px 14px; color: {color}; font-weight: 700;"
        )

    def _poll_telemetry(self) -> None:
        snap = get_hardware_snapshot(per_cpu_interval=None)
        shm_gb = self.engine.total_buffer_bytes / (1024**3)
        self.ram_gauge.update_values(snap.ram_percent, snap.used_ram_gb, snap.total_ram_gb, shm_gb)
        self.cpu_avg_lbl.setText(f"Aggregate: {snap.total_cpu_percent:4.1f}%")
        self.sparkline.push(snap.total_cpu_percent, snap.ram_percent)
        self.hw_info_lbl.setText(
            f"CPU: {snap.physical_cores} Physical / {snap.logical_cores} Logical Cores\n"
            f"RAM: {snap.total_ram_gb:.2f} GB Total | {snap.available_ram_gb:.2f} GB Available"
        )

        for idx, pct in enumerate(snap.per_core_cpu):
            if idx >= len(self._core_bars):
                break
            val = int(round(pct))
            bar = self._core_bars[idx]
            bar.setValue(val)
            if val >= 80:
                chunk_col = "#34d399"
            elif val >= 40:
                chunk_col = "#f59e0b"
            else:
                chunk_col = "#38bdf8"
            bar.setStyleSheet(
                f"QProgressBar {{ background-color: #0f172a; border: 1px solid #243554; border-radius: 4px; }}"
                f"QProgressBar::chunk {{ background-color: {chunk_col}; border-radius: 3px; }}"
            )
            self._core_pct_labels[idx].setText(f"{val:3d}%")

    # ------------------------------------------------------------------
    # User Actions
    # ------------------------------------------------------------------

    def _show_help_dialog(self) -> None:
        QMessageBox.information(
            self,
            "How Zero-Copy RAM Processor Works (3 Simple Steps)",
            "<h3>Quick Start (3 Easy Steps)</h3>"
            "<ol>"
            "<li><b>Pick RAM &amp; CPU Cores:</b> Use the RAM slider (256 MB – 24 GB) and Core dropdown (1 – 16 Cores). "
            "Leave <i>Auto-cap</i> checked on 8–16 GB laptops to stay safe.</li>"
            "<li><b>Allocate Shared RAM:</b> Click <b>1. Allocate RAM</b> (or <b>★ Quick Start Demo</b>) to load 500+ high-res "
            "images or a large float32 matrix directly into OS <code>SharedMemory</code>.</li>"
            "<li><b>Run &amp; Benchmark:</b> Click <b>2. Run Selected Cores</b> or <b>3. Speedup Sweep</b>. Watch all per-core CPU "
            "bars light up as <code>multiprocessing.Pool</code> bypasses Python's GIL and plots live Speedup "
            "(<i>S = T₁ / Tₚ</i>) and Efficiency (<i>E = S / p</i>) curves.</li>"
            "</ol>"
            "<p><b>Why Zero-Copy?</b> Instead of pickling hundreds of MB across worker processes, workers attach to the same "
            "physical RAM by name and write directly to disjoint slices—eliminating >99.99% of IPC data copying.</p>",
        )

    def _on_quick_demo(self) -> None:
        """One-click user-friendly flow: allocate shared RAM, then run full speedup sweep."""
        if self.engine.is_allocated:
            self._on_run_benchmark()
            return
        self._auto_benchmark_after_alloc = True
        self.guide_banner.setText("Quick Demo running: Step 1/2 — Allocating Shared RAM...")
        self._on_allocate()

    def _pick_image_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Folder of Images to Load into Shared RAM")
        if folder:
            self.selected_image_folder = folder
            self.folder_lbl.setText(f"Folder: {Path(folder).name}")
            self._log(f"Selected image dataset folder: {folder}")

    def _on_allocate(self) -> None:
        workload = self.workload_combo.currentData()
        target_gb = self._selected_ram_gb()
        self._set_busy(True, "ALLOCATING SHARED RAM...")
        self.progress_bar.setValue(10)
        self.progress_bar.setFormat("Allocating SharedMemory...")
        self._log(f"Allocating SharedMemory buffer (requested {target_gb:.2f} GB, workload={workload})...")

        worker = AllocateWorker(
            engine=self.engine,
            workload=workload,
            target_ram_gb=target_gb,
            image_folder=self.selected_image_folder if workload == WORKLOAD_IMAGE_BATCH else None,
            enforce_safe_limit=self.safe_ram_chk.isChecked(),
        )
        worker.progress.connect(self._on_progress)
        worker.finished_ok.connect(self._on_allocated)
        worker.failed.connect(self._on_worker_error)
        self.active_thread = worker
        worker.start()

    def _on_allocated(self, spec: dict[str, Any]) -> None:
        gb = spec["actual_ram_gb"]
        self._kpi_values["shm_size"].setText(f"{gb * 1024:.0f} MB" if gb < 1.0 else f"{gb:.2f} GB")
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat("Shared RAM Ready")
        self._set_busy(False, f"BUFFER READY ({gb:.2f} GB)")
        self._log(
            f"Allocated SharedMemory: in='{spec['in_shm_name']}', out='{spec['out_shm_name']}', "
            f"shape={spec['shape']}, total={gb:.3f} GB (loaded in {spec['populate_sec']:.2f}s)."
        )
        if spec.get("clamped_to_safe_ram"):
            self._log(
                f"Note: Requested {spec['requested_ram_gb']:.2f} GB was safely capped to "
                f"{gb:.2f} GB to preserve OS RAM headroom."
            )
        self._refresh_image_preview()
        if self._auto_benchmark_after_alloc:
            self._auto_benchmark_after_alloc = False
            self.guide_banner.setText("Quick Demo running: Step 2/2 — Benchmarking 1 → max cores...")
            self._on_run_benchmark()
        else:
            self.guide_banner.setText(
                "Step 2 Ready: Click '2. Run Selected Cores' or '3. Speedup Sweep' to process in parallel."
            )

    def _on_release(self) -> None:
        self._auto_benchmark_after_alloc = False
        self.engine.release()
        self._kpi_values["shm_size"].setText("0 MB")
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Released")
        self._set_busy(False, "IDLE — Buffer Released")
        self.guide_banner.setText("Buffer released. Pick RAM & Cores, then click '1. Allocate RAM' or 'Quick Start Demo'.")
        self._log("Released and unlinked SharedMemory buffers from RAM.")

    def _on_run_parallel(self) -> None:
        cores = int(self.core_combo.currentData())
        intensity = int(self.intensity_combo.currentData())
        use_async = bool(self.sched_combo.currentData())
        self._set_busy(True, f"RUNNING ON {cores} CORE(S)...")
        self.progress_bar.setValue(15)
        self.progress_bar.setFormat(f"Executing on {cores} worker(s)...")
        self._log(f"Starting Zero-Copy Pool run: workers={cores}, intensity={intensity}, map_async={use_async}")

        worker = ParallelRunWorker(self.engine, cores, intensity, use_async)
        worker.progress.connect(self._on_progress)
        worker.finished_ok.connect(self._on_parallel_done)
        worker.failed.connect(self._on_worker_error)
        self.active_thread = worker
        worker.start()

    def _on_parallel_done(self, report: ExecutionReport) -> None:
        self._kpi_values["last_time"].setText(f"{report.elapsed_sec:.3f} s")
        self._kpi_values["bandwidth"].setText(f"{report.bandwidth_gb_per_sec:.2f} GB/s")
        self._kpi_values["ipc_saved"].setText(f"{report.zero_copy_ratio_pct:.4f}%")
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat(f"Completed in {report.elapsed_sec:.3f}s")
        self._set_busy(False, f"DONE ({report.num_workers} CORES • {report.elapsed_sec:.2f}s)")
        self._log(
            f"Run complete on {report.num_workers} workers (PIDs={len(report.worker_pids)}): "
            f"compute={report.elapsed_sec:.3f}s, pool_init={report.pool_init_sec:.3f}s, "
            f"throughput={report.throughput_items_per_sec:.1f} items/s, "
            f"bandwidth={report.bandwidth_gb_per_sec:.2f} GB/s, "
            f"IPC metadata={report.ipc_metadata_bytes} B vs {report.buffer_mb:.1f} MB RAM buffer."
        )
        self._refresh_image_preview()

    def _on_run_benchmark(self) -> None:
        selected_max = int(self.core_combo.currentData())
        sweep = default_core_sweep(max_cores=selected_max)
        intensity = int(self.intensity_combo.currentData())
        use_async = bool(self.sched_combo.currentData())

        self.live_points = []
        self.bench_table.setRowCount(0)
        render_benchmark_figure([], fig=self.fig)
        self.canvas.draw()
        self.tabs.setCurrentIndex(0)

        self._set_busy(True, f"BENCHMARKING {sweep}...")
        self.progress_bar.setValue(5)
        self.progress_bar.setFormat(f"Benchmark sweep: {sweep}")
        self._log(f"Starting automated speedup sweep across cores={sweep} (intensity={intensity})...")

        worker = BenchmarkWorker(self.engine, sweep, intensity, use_async)
        worker.status_update.connect(lambda s: self._on_progress(s, -1))
        worker.point_ready.connect(self._on_benchmark_point)
        worker.finished_ok.connect(self._on_benchmark_done)
        worker.failed.connect(self._on_worker_error)
        self.active_thread = worker
        worker.start()

    def _on_benchmark_point(self, pt: BenchmarkPoint, idx: int, total: int) -> None:
        self.live_points.append(pt)
        pct = int((idx / max(1, total)) * 100)
        self.progress_bar.setValue(pct)
        self.progress_bar.setFormat(f"Measured {pt.cores} cores ({idx}/{total}) — S={pt.speedup:.2f}x")

        # Update KPI strip live
        self._kpi_values["last_time"].setText(f"{pt.elapsed_sec:.3f} s")
        best_s = max(p.speedup for p in self.live_points)
        self._kpi_values["speedup"].setText(f"{best_s:.2f}x")
        self._kpi_values["efficiency"].setText(f"{pt.efficiency_pct:.1f}%")
        self._kpi_values["bandwidth"].setText(f"{pt.bandwidth_gb_per_sec:.2f} GB/s")
        ratio = (1.0 - pt.ipc_metadata_bytes / max(1, pt.buffer_bytes_total)) * 100.0
        self._kpi_values["ipc_saved"].setText(f"{ratio:.4f}%")

        # Append row to table
        row = self.bench_table.rowCount()
        self.bench_table.insertRow(row)
        vals = [
            str(pt.cores),
            f"{pt.elapsed_sec:.4f}",
            f"{pt.pool_init_sec:.3f}",
            f"{pt.speedup:.2f}x",
            f"{pt.efficiency_pct:.1f}%",
            f"{pt.throughput_items_per_sec:.1f}",
            f"{pt.bandwidth_gb_per_sec:.2f}",
            f"{pt.ipc_metadata_bytes:,}",
        ]
        for col, v in enumerate(vals):
            item = QTableWidgetItem(v)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.bench_table.setItem(row, col, item)

        # Re-render live Matplotlib speedup & efficiency curves
        render_benchmark_figure(self.live_points, fig=self.fig)
        self.canvas.draw()

        self._log(
            f"Benchmark p={pt.cores:2d}: Tp={pt.elapsed_sec:.3f}s | S={pt.speedup:.2f}x | "
            f"E={pt.efficiency_pct:.1f}% | BW={pt.bandwidth_gb_per_sec:.2f} GB/s | "
            f"Amdahl f={pt.amdahl_serial_fraction:.3f}"
        )

    def _on_benchmark_done(self, result: BenchmarkSuiteResult) -> None:
        self.last_benchmark = result
        best = result.best_point
        self.progress_bar.setValue(100)
        if best:
            self.progress_bar.setFormat(
                f"Benchmark Complete — Peak {best.speedup:.2f}x on {best.cores} cores"
            )
            self._set_busy(False, f"BENCHMARK DONE (PEAK {best.speedup:.2f}x)")
            self.guide_banner.setText(
                f"Done! Peak {best.speedup:.2f}x speedup on {best.cores} cores. "
                "Explore the Graphs, Table & Preview tabs or click 'Export Report'."
            )
            self._log(
                f"Benchmark finished: T1={result.t1_sec:.3f}s, Best Tp={best.elapsed_sec:.3f}s "
                f"on {best.cores} cores -> Speedup={best.speedup:.2f}x, Efficiency={best.efficiency_pct:.1f}%."
            )
        else:
            self._set_busy(False, "BENCHMARK DONE")
        self._refresh_image_preview()

    def _on_ipc_compare(self) -> None:
        cores = max(2, min(int(self.core_combo.currentData()), self.hw_init.logical_cores))
        intensity = int(self.intensity_combo.currentData())
        self._set_busy(True, "COMPARING ZERO-COPY VS IPC...")
        self.progress_bar.setRange(0, 0)
        self._log(f"Running Zero-Copy SharedMemory vs. Traditional Pickled IPC test on {cores} cores...")

        worker = IpcCompareWorker(self.engine, cores, intensity)
        worker.finished_ok.connect(self._on_ipc_done)
        worker.failed.connect(self._on_worker_error)
        self.active_thread = worker
        worker.start()

    def _on_ipc_done(self, res: dict[str, Any]) -> None:
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat("IPC Comparison Ready")
        badge = (
            f"ZERO-COPY {res['speedup_over_ipc']:.2f}x FASTER • {res['ipc_reduction_factor']:,.0f}x LESS IPC"
            if res["speedup_over_ipc"] >= 1.0
            else f"ZERO-COPY: {res['ipc_reduction_factor']:,.0f}x LESS IPC TRAFFIC"
        )
        self._set_busy(False, badge)
        summary = (
            f"Zero-Copy vs. Pickled IPC ({res['sample_items']} items, {res['num_workers']} cores):  "
            f"Zero-Copy = {res['zero_copy_sec']:.3f}s ({res['zero_copy_ipc_bytes']:,} B metadata)  vs.  "
            f"Pickled IPC = {res['ipc_copy_sec']:.3f}s ({res['traditional_ipc_bytes'] / (1024**2):.1f} MB copied)  →  "
            f"{res['ipc_reduction_factor']:,.0f}x less IPC traffic ({res['speedup_over_ipc']:.2f}x time ratio)."
        )
        self.ipc_summary_lbl.setText(summary)
        self._log(summary)

    def _on_export(self) -> None:
        if self.last_benchmark is None:
            return
        out_dir = _app_output_dir() / "benchmarks"
        paths = export_benchmark_artifacts(self.last_benchmark, out_dir)
        self._log(f"Exported benchmark files to {out_dir}: {[p.name for p in paths.values()]}")
        QMessageBox.information(
            self,
            "Benchmark Exported",
            f"Saved report artifacts to:\n{out_dir}\n\n"
            + "\n".join(f"• {p.name}" for p in paths.values()),
        )

    def _on_progress(self, msg: str, frac: float) -> None:
        if frac >= 0:
            self.progress_bar.setValue(int(frac * 100))
        self.progress_bar.setFormat(msg)

    def _on_worker_error(self, err: str) -> None:
        self._auto_benchmark_after_alloc = False
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Error")
        self._set_busy(False, "ERROR")
        self._log(f"ERROR: {err}")
        QMessageBox.critical(self, "Execution Error", err)

    def _refresh_image_preview(self) -> None:
        pair = self.engine.get_preview_image_pair(index=0)
        if pair is None:
            self.before_img_lbl.setText("Matrix Workload Active\n(No RGB Image Preview)")
            self.after_img_lbl.setText("Matrix Workload Active\n(Float32 Shared Tensor)")
            return
        before_pil, after_pil = pair
        self.before_img_lbl.setPixmap(_pil_to_pixmap(before_pil, max_size=260))
        self.after_img_lbl.setPixmap(_pil_to_pixmap(after_pil, max_size=260))

    def closeEvent(self, event: Any) -> None:  # noqa: N802
        self._telemetry_timer.stop()
        self.engine.release()
        super().closeEvent(event)
