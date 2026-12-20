"""Build standalone Windows executables for ZeroCopy_RAM_Processor.

Usage:
    python tools/build_exe.py

Outputs into ``dist/ZeroCopy_RAM_Processor/``:
  - ZeroCopy_RAM_Processor.exe   (Windowed Desktop GUI — double-click to run)
  - ZeroCopy_Benchmark_CLI.exe   (Console CLI benchmark runner)
  - README.txt                   (Quick-start instructions for any Windows PC)
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist" / "ZeroCopy_RAM_Processor"
WORK = ROOT / "build"

EXCLUDES = [
    "tkinter",
    "scipy",
    "pandas",
    "PySide6",
    "PyQt5",
    "IPython",
    "jupyter",
    "pytest",
    "pygame",
    "torch",
    "torchvision",
    "cv2",
]

HIDDEN_IMPORTS = [
    "shared_engine",
    "benchmark",
    "gui",
    "matplotlib.backends.backend_qtagg",
    "matplotlib.backends.backend_agg",
    "PIL._tkinter_finder",
]

DIST_README = """Zero-Copy RAM Parallel Processing Studio — Portable Windows Executables
=======================================================================

No Python installation is required! Copy this folder to any Windows 10/11 PC.

1. Desktop Application (Recommended):
   Double-click  ZeroCopy_RAM_Processor.exe
   - Click "? How It Works" in the top-right for a 3-step walkthrough.
   - Click "★ Quick Start Demo" for an automatic 1-click RAM allocation +
     multi-core speedup benchmark, OR follow Steps 1 -> 2 -> 3 manually.
   - Exported benchmark JSON / CSV / PNG reports are saved into a
     "benchmarks/" folder right next to the .exe.

2. Command-Line Benchmark Tool (Optional):
   Open PowerShell or Command Prompt in this folder and run:
     .\\ZeroCopy_Benchmark_CLI.exe --cli-bench --workload image_batch --ram-gb 0.5 --cores 1 2 4 8

Note:
- On first launch, Windows SmartScreen may show a warning for unsigned local
  executables. Click "More info" -> "Run anyway".
- Keep "Auto-cap to safe available host RAM" enabled on 8-16 GB laptops to
  prevent out-of-memory swapping; uncheck it on 32 GB workstations to test
  16 GB / 24 GB shared RAM allocations.
"""


def build_one(name: str, windowed: bool) -> Path:
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--windowed" if windowed else "--console",
        "--name",
        name,
        "--distpath",
        str(DIST),
        "--workpath",
        str(WORK / name),
        "--specpath",
        str(WORK),
        "--paths",
        str(ROOT),
    ]
    for mod in EXCLUDES:
        cmd += ["--exclude-module", mod]
    for hidden in HIDDEN_IMPORTS:
        cmd += ["--hidden-import", hidden]

    sample_imgs = ROOT / "sample_data" / "images"
    if sample_imgs.exists():
        cmd += ["--add-data", f"{sample_imgs};sample_data/images"]

    cmd.append(str(ROOT / "main.py"))
    print(f"\n=== Building {name}.exe ({'windowed' if windowed else 'console'}) ===")
    subprocess.run(cmd, check=True, cwd=str(ROOT))
    out_exe = DIST / f"{name}.exe"
    size_mb = out_exe.stat().st_size / (1024**2)
    print(f"Built {out_exe} ({size_mb:.1f} MB)")
    return out_exe


def main() -> None:
    DIST.mkdir(parents=True, exist_ok=True)
    build_one("ZeroCopy_RAM_Processor", windowed=True)
    build_one("ZeroCopy_Benchmark_CLI", windowed=False)
    (DIST / "README.txt").write_text(DIST_README, encoding="utf-8")
    print(f"\nAll executables ready in: {DIST}")


if __name__ == "__main__":
    main()
