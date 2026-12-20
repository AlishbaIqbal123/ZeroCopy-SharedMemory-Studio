"""Automated UI Screenshot & Execution GIF Capture Utility.

Drives the real PyQt6 ``ZeroCopyDashboardWindow`` offscreen, allocates a 500+
high-resolution image buffer in ``multiprocessing.shared_memory``, runs a real
multi-core benchmark (1 -> 2 -> 4 -> 8 cores) while polling live ``psutil``
telemetry, and saves:
  - screenshots/01_dashboard_idle.png
  - screenshots/02_shared_ram_allocated.png
  - screenshots/03_speedup_curves_benchmark.png
  - screenshots/04_metrics_table.png
  - screenshots/05_zero_copy_image_preview.png
  - screenshots/execution_demo.gif  (animated multi-core RAM & CPU telemetry demo)
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time

os.environ["QT_QPA_PLATFORM"] = "offscreen"

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
from PIL import Image
from PyQt6.QtCore import QBuffer, QIODevice
from PyQt6.QtGui import QFont, QFontDatabase
from PyQt6.QtWidgets import QApplication

from benchmark import export_benchmark_artifacts
from gui import APP_STYLESHEET, ZeroCopyDashboardWindow


def _register_offscreen_fonts(app: QApplication) -> str:
    """Register Matplotlib's bundled DejaVu TTF fonts so offscreen Qt renders crisp glyphs."""
    ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    loaded_family = "DejaVu Sans"
    for fname in ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSansMono.ttf"):
        fpath = ttf_dir / fname
        if fpath.exists():
            fid = QFontDatabase.addApplicationFont(str(fpath))
            if fid != -1 and fname == "DejaVuSans.ttf":
                fams = QFontDatabase.applicationFontFamilies(fid)
                if fams:
                    loaded_family = fams[0]
    app.setFont(QFont(loaded_family, 9))
    return loaded_family


def _grab_pil(widget: ZeroCopyDashboardWindow) -> Image.Image:
    pixmap = widget.grab()
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.ReadWrite)
    pixmap.save(buf, "PNG")
    raw = bytes(buf.data())
    buf.close()
    from io import BytesIO

    return Image.open(BytesIO(raw)).convert("RGB")


def _pump_until_idle(app: QApplication, win: ZeroCopyDashboardWindow, gif_frames: list[Image.Image], sample_every: float = 0.45) -> None:
    last_shot = 0.0
    while win.active_thread is not None and win.active_thread.isRunning():
        app.processEvents()
        now = time.perf_counter()
        if now - last_shot >= sample_every:
            win._poll_telemetry()
            app.processEvents()
            frame = _grab_pil(win)
            frame.thumbnail((1100, 700), Image.Resampling.LANCZOS)
            gif_frames.append(frame)
            last_shot = now
        time.sleep(0.03)
    # Process final queued signals
    for _ in range(10):
        app.processEvents()
        time.sleep(0.02)


def main() -> None:
    out_dir = ROOT / "screenshots"
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_dir = ROOT / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)

    app = QApplication(sys.argv)
    fam = _register_offscreen_fonts(app)
    win = ZeroCopyDashboardWindow()
    win.setStyleSheet(
        APP_STYLESHEET.replace('"Segoe UI", "Inter", sans-serif', f'"{fam}", sans-serif')
        .replace('"Cascadia Code", "Consolas", monospace', '"DejaVu Sans Mono", monospace')
    )
    win.resize(1380, 860)
    win.show()

    # Warm up telemetry sparkline a bit so initial screenshot looks alive
    for _ in range(8):
        win._poll_telemetry()
        app.processEvents()
        time.sleep(0.08)

    gif_frames: list[Image.Image] = []

    # 1. Idle Dashboard screenshot
    img_idle = _grab_pil(win)
    img_idle.save(out_dir / "01_dashboard_idle.png")
    f_idle = img_idle.copy()
    f_idle.thumbnail((1100, 700), Image.Resampling.LANCZOS)
    gif_frames.append(f_idle)
    print("Saved 01_dashboard_idle.png")

    if "--idle-only" in sys.argv:
        win.close()
        app.processEvents()
        return

    # Select 0.5 GB (512 MB -> 500+ images) & Standard 2-pass workload
    win.ram_slider.setValue(1)  # 0.5 GB
    win.intensity_combo.setCurrentIndex(1)  # Standard (2 passes)
    app.processEvents()

    # 2. Allocate Shared RAM Buffer
    win._on_allocate()
    _pump_until_idle(app, win, gif_frames, sample_every=0.4)
    win._poll_telemetry()
    app.processEvents()
    img_alloc = _grab_pil(win)
    img_alloc.save(out_dir / "02_shared_ram_allocated.png")
    f_alloc = img_alloc.copy()
    f_alloc.thumbnail((1100, 700), Image.Resampling.LANCZOS)
    gif_frames.append(f_alloc)
    print("Saved 02_shared_ram_allocated.png")

    # 3. Run full multi-core speedup benchmark (1 -> 2 -> 4 -> 8 cores)
    win._on_run_benchmark()
    _pump_until_idle(app, win, gif_frames, sample_every=0.9)

    # Also run Zero-Copy vs Pickled IPC comparison so summary bar shows live ratio
    win._on_ipc_compare()
    _pump_until_idle(app, win, gif_frames, sample_every=0.7)

    win._poll_telemetry()
    app.processEvents()
    img_bench = _grab_pil(win)
    img_bench.save(out_dir / "03_speedup_curves_benchmark.png")
    for _ in range(3):
        f_b = img_bench.copy()
        f_b.thumbnail((1100, 700), Image.Resampling.LANCZOS)
        gif_frames.append(f_b)
    print("Saved 03_speedup_curves_benchmark.png")

    # Export real benchmark artifacts from GUI run
    if win.last_benchmark is not None:
        export_benchmark_artifacts(win.last_benchmark, bench_dir)
        print("Exported real GUI benchmark artifacts to benchmarks/")

    # 4. Metrics Table tab screenshot
    win.tabs.setCurrentIndex(1)
    app.processEvents()
    img_tbl = _grab_pil(win)
    img_tbl.save(out_dir / "04_metrics_table.png")
    f_tbl = img_tbl.copy()
    f_tbl.thumbnail((1100, 700), Image.Resampling.LANCZOS)
    gif_frames.append(f_tbl)
    print("Saved 04_metrics_table.png")

    # 5. Before / After In-Memory Image Preview tab screenshot
    win.tabs.setCurrentIndex(2)
    app.processEvents()
    img_prev = _grab_pil(win)
    img_prev.save(out_dir / "05_zero_copy_image_preview.png")
    for _ in range(2):
        f_p = img_prev.copy()
        f_p.thumbnail((1100, 700), Image.Resampling.LANCZOS)
        gif_frames.append(f_p)
    print("Saved 05_zero_copy_image_preview.png")

    # Save animated execution GIF
    if gif_frames:
        # Cap total frames to keep GIF crisp & lightweight (< 4 MB for GitHub)
        step = max(1, len(gif_frames) // 28)
        selected = gif_frames[::step]
        if selected[-1] is not gif_frames[-1]:
            selected.append(gif_frames[-1])
        gif_path = out_dir / "execution_demo.gif"
        selected[0].save(
            gif_path,
            save_all=True,
            append_images=selected[1:],
            duration=480,
            loop=0,
            optimize=True,
        )
        print(f"Saved {gif_path.name} ({len(selected)} frames, {gif_path.stat().st_size / 1024:.1f} KB)")

    win.close()
    app.processEvents()


if __name__ == "__main__":
    main()
