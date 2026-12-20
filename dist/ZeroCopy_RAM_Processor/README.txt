Zero-Copy RAM Parallel Processing Studio — Portable Windows Executables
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
     .\ZeroCopy_Benchmark_CLI.exe --cli-bench --workload image_batch --ram-gb 0.5 --cores 1 2 4 8

Note:
- On first launch, Windows SmartScreen may show a warning for unsigned local
  executables. Click "More info" -> "Run anyway".
- Keep "Auto-cap to safe available host RAM" enabled on 8-16 GB laptops to
  prevent out-of-memory swapping; uncheck it on 32 GB workstations to test
  16 GB / 24 GB shared RAM allocations.
