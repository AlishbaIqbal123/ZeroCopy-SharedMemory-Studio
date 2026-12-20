# Zero-Copy RAM Parallel Processing Studio

A modern Python desktop application (**PyQt6 + `multiprocessing.shared_memory` + `multiprocessing.Pool` + `psutil` + `matplotlib`**) demonstrating **zero-copy in-memory parallel processing**, **GIL-bypassing multi-core scheduling**, **live hardware telemetry**, and **automated Speedup ($S = T_1 / T_p$) & Parallel Efficiency ($E = S / p$) benchmarking**.

> **Direct Windows Download (No Python Required):**
> - [**Download `ZeroCopy_RAM_Processor.exe`** (Desktop GUI, 64.6 MB)](https://github.com/AlishbaIqbal123/ZeroCopy-SharedMemory-Studio/raw/main/dist/ZeroCopy_RAM_Processor/ZeroCopy_RAM_Processor.exe)
> - [**Download `ZeroCopy_Benchmark_CLI.exe`** (CLI Runner, 64.6 MB)](https://github.com/AlishbaIqbal123/ZeroCopy-SharedMemory-Studio/raw/main/dist/ZeroCopy_RAM_Processor/ZeroCopy_Benchmark_CLI.exe)
> - Browse folder: [`dist/ZeroCopy_RAM_Processor/`](dist/ZeroCopy_RAM_Processor/)

---

## Live Demo & UI Walkthrough

### Animated Execution Demo (RAM Allocation → Multi-Core Pool → Live Speedup Curves)

![Zero-Copy Multi-Core RAM Execution Demo](screenshots/execution_demo.gif)

### Dashboard Screenshots

| Live Speedup & Efficiency Benchmark (`1 → 2 → 4 → 8` Cores) | Benchmark Metrics Table & Per-Core CPU Gauges |
|---|---|
| ![Speedup Curves Benchmark](screenshots/03_speedup_curves_benchmark.png) | ![Metrics Table](screenshots/04_metrics_table.png) |

| Zero-Copy In-Memory Before/After Image Preview (`input_shm` vs `output_shm`) | Shared RAM Allocation (`512 MB` Active Buffer) |
|---|---|
| ![Zero-Copy Image Preview](screenshots/05_zero_copy_image_preview.png) | ![Shared RAM Allocated](screenshots/02_shared_ram_allocated.png) |

---

## 1. Architectural Overview (Zero-Copy Shared Memory)

Traditional Python `multiprocessing` pipelines serialize (`pickle`) array chunks over OS pipes/queues to every worker and deserialize the results back into the parent process. For large datasets (500+ high-resolution images or multi-gigabyte feature matrices), IPC serialization and memory copying create a severe bottleneck and double/triple peak RAM consumption.

This application eliminates IPC data copying using OS-backed **`multiprocessing.shared_memory.SharedMemory`**:

```text
+------------------------------------------------------------------------------+
|                      COORDINATOR PROCESS (PyQt6 GUI)                         |
|  1. Allocates contiguous raw RAM blocks via SharedMemory(create=True):       |
|       input_shm  (e.g., 256 MB - 12 GB)  --> NumPy zero-copy ndarray view    |
|       output_shm (e.g., 256 MB - 12 GB)  --> NumPy zero-copy ndarray view    |
|  2. Loads 500+ high-res images or float32 feature matrices directly in RAM.  |
|  3. Partitions index range [0 .. N) into contiguous, disjoint chunks.        |
|  4. Sends ONLY tiny ~230-byte ChunkTask descriptors over Pool.map_async().   |
+-------------------------------+----------------------------------------------+
                                |  IPC Pipe: ~467 B - 3.7 KB metadata ONLY
                                |  (NO image pixels or matrix floats copied!)
        +-----------------------+-----------------------+
        v                       v                       v
+-----------------+     +-----------------+     +-----------------+
| Worker Process 0|     | Worker Process 1| ... | Worker Process P|
| Separate Python |     | Separate Python |     | Separate Python |
| Interpreter     |     | Interpreter     |     | Interpreter     |
| (Bypasses GIL!) |     | (Bypasses GIL!) |     | (Bypasses GIL!) |
+--------+--------+     +--------+--------+     +--------+--------+
         |                       |                       |
         | Attach by name: SharedMemory(name=in_shm_name / out_shm_name)
         v                       v                       v
+==============================================================================+
|                OS SHARED PHYSICAL RAM (ZERO-COPY BUFFERS)                    |
|  input_shm : [  Chunk 0  |  Chunk 1  |  Chunk 2  |  ...  |  Chunk K-1  ]     |
|                  (read)     (read)      (read)               (read)          |
|  output_shm: [  Chunk 0  |  Chunk 1  |  Chunk 2  |  ...  |  Chunk K-1  ]     |
|                 (write)    (write)     (write)              (write)          |
|  * Disjoint slice ownership [start:end] guarantees lock-free, race-free      |
|    concurrent writes without memory corruption or mutex contention.          |
+==============================================================================+
```

### Core PDC Principles Implemented

1. **Bypassing Python's GIL via Multiprocessing (`shared_engine.py`)**:
   - Uses `multiprocessing.get_context("spawn").Pool(processes=p)` with `map_async` or `starmap` so each worker runs in its own OS process with an independent Python interpreter and GIL.
   - Pins inner BLAS/OpenMP threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) inside each worker via `Pool(initializer=_init_worker_env)` to prevent thread oversubscription.
2. **Zero-Copy Shared Memory (`multiprocessing.shared_memory`)**:
   - Coordinator creates `input_shm` and `output_shm`, exposes them as zero-copy NumPy views (`np.ndarray(shape, dtype=dtype, buffer=shm.buf)`), and passes only `ChunkTask(in_shm_name, out_shm_name, shape, dtype_str, start_idx, end_idx, ...)` to workers.
   - Achieves **99.9993% IPC serialization avoidance** (`467 B – 3,739 B` metadata vs. `536.7 MB` raw RAM data).
   - Guaranteed cleanup: workers call `shm.close()` inside `finally:`; coordinator calls `shm.close()` + `shm.unlink()` via context manager and window `closeEvent`.
3. **In-Memory Contiguous Workload Chunking**:
   - `partition_contiguous_chunks(total_items, num_chunks)` divides the dataset into contiguous, non-overlapping `[start, end)` ranges.
   - Workers process cache-friendly micro-tiles using reusable L2-cache-resident scratch buffers (`_process_image_slice` & `_process_matrix_slice`) and write output pixels/rows directly into their owned slice of `output_shm`.
4. **Real-Time Telemetry & Speedup Benchmarking (`gui.py`, `benchmark.py`)**:
   - Non-blocking `QTimer` (350 ms) polls `psutil.virtual_memory()` and `psutil.cpu_percent(percpu=True)` to animate the circular RAM donut gauge, per-core CPU bars, and rolling sparkline while background `QThread`s run benchmarks.
   - Automatically sweeps core counts `1 → 2 → 4 → 8 → ...`, records $T_1$ and $T_p$, computes Speedup $S = T_1 / T_p$, Parallel Efficiency $E = S / p$, and Amdahl's estimated serial fraction $f = \frac{1/S - 1/p}{1 - 1/p}$, and plots all 3 curves live in embedded Matplotlib canvases.

---

## 2. Project Structure

```text
ZeroCopy_RAM_Processor/
├── main.py                          # Entry point (PyQt6 GUI + --cli-bench headless mode)
├── gui.py                           # Modern PyQt6 GUI, RAM slider, core selector, live gauges & graphs
├── shared_engine.py                 # Zero-copy SharedMemory manager, chunk partitioner & Pool workers
├── benchmark.py                     # Automated T1 vs Tp speedup/efficiency suite & JSON/CSV/PNG exporter
├── requirements.txt                 # Python dependencies (PyQt6, numpy, Pillow, matplotlib, psutil, pytest)
├── sample_data/
│   ├── generate_dataset.py          # Generates sample high-resolution PNG datasets on demand
│   └── images/                      # Starter 512x512 RGB sample test images
├── benchmarks/
│   ├── benchmark_results.json       # Exported machine-readable benchmark metrics
│   ├── benchmark_summary.csv        # Tabular results for spreadsheets/reports
│   └── speedup_curves.png           # High-DPI Matplotlib Execution Time / Speedup / Efficiency figure
├── screenshots/                     # Captured GUI screenshots & execution_demo.gif
├── dist/ZeroCopy_RAM_Processor/     # Standalone Windows .exe binaries (GUI & CLI)
├── tools/
│   ├── build_exe.py                 # PyInstaller build script for standalone .exe files
│   └── capture_media.py             # Reproducible offscreen GUI screenshot & GIF generator
└── tests/
    └── test_engine_and_benchmark.py # Automated pytest suite (6 tests)
```

---

## 3. Hardware Setup & Installation Guide

### Recommended Hardware
- **Workstation Target**: 8–16 logical CPU cores, 16–32 GB RAM (enables full 8 GB / 16 GB / 24 GB shared RAM buffers).
- **Standard Laptop Compatibility**: Runs safely on 8–16 GB laptops thanks to the built-in **Auto-cap to safe available host RAM** guard (`get_safe_max_allocatable_gb()`), which preserves OS headroom to avoid disk swapping/OOM crashes. Uncheck the guard only when running on high-RAM workstations where you want to force exact 16–24 GB allocations.

### Option A: Portable Windows Executables (No Python Needed)

Pre-built standalone Windows executables are included in [`dist/ZeroCopy_RAM_Processor/`](dist/ZeroCopy_RAM_Processor/):
- **[`ZeroCopy_RAM_Processor.exe`](https://github.com/AlishbaIqbal123/ZeroCopy-SharedMemory-Studio/raw/main/dist/ZeroCopy_RAM_Processor/ZeroCopy_RAM_Processor.exe)** — Direct download for the Desktop GUI (double-click to run, no terminal window).
- **[`ZeroCopy_Benchmark_CLI.exe`](https://github.com/AlishbaIqbal123/ZeroCopy-SharedMemory-Studio/raw/main/dist/ZeroCopy_RAM_Processor/ZeroCopy_Benchmark_CLI.exe)** — Direct download for the optional command-line benchmark runner.
- **[`README.txt`](dist/ZeroCopy_RAM_Processor/README.txt)** — Quick-start instructions for running the portable executables on any Windows 10/11 PC.

To rebuild both executables from source at any time:
```powershell
pip install pyinstaller
python tools/build_exe.py
```

### Option B: Run From Python Source

```powershell
# 1. Clone the repository and enter the project folder
git clone https://github.com/AlishbaIqbal123/ZeroCopy-SharedMemory-Studio.git
cd ZeroCopy-SharedMemory-Studio

# 2. (Optional) Create & activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the Desktop GUI Application
python main.py
```

### Optional CLI Commands

```powershell
# Generate 500 high-resolution (512x512) test PNGs locally
python sample_data/generate_dataset.py --out sample_data/generated_500 --count 500 --resolution 512

# Run headless automated speedup benchmark and export JSON/CSV/PNG
python main.py --cli-bench --workload image_batch --ram-gb 0.5 --intensity 2 --cores 1 2 4 8

# Run parallel matrix analytics benchmark
python main.py --cli-bench --workload matrix_analytics --ram-gb 0.5 --intensity 2 --cores 1 2 4 8

# Run automated verification test suite
python -m pytest tests -v
```

---

## 4. Measured Benchmark Results & Analysis

### Test Environment
- **Host OS / Runtime**: Windows 11 | Python 3.14.8 | NumPy 2.5.3 | PyQt6 | Matplotlib 3.11.2
- **CPU**: 4 Physical Cores / 8 Logical Threads (Hyper-Threading / SMT)
- **System RAM**: 11.77 GB Total
- **Workload**: `image_batch` — **1,365 RGB images** (`shape = (1365, 256, 256, 3)`, `uint8`, **512 MB / 0.50 GB** total zero-copy `input_shm + output_shm`, 2-pass separable Gaussian + 2D Sobel edge + unsharp + nonlinear filmic tone curve)

### Speedup & Efficiency Table (from `benchmarks/benchmark_results.json`)

| CPU Cores ($p$) | Compute Time $T_p$ (s) | Pool Init (s) | Speedup ($S = T_1 / T_p$) | Efficiency ($E = S / p$) | Throughput (img/s) | IPC Metadata Sent | Raw RAM Processed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 25.074 s | 1.765 s | **1.00×** | **100.0%** | 54.4 img/s | 467 B | 536.7 MB |
| **2** | 18.187 s | 2.116 s | **1.38×** | **68.9%** | 75.1 img/s | 935 B | 536.7 MB |
| **4** | 13.386 s | 4.536 s | **1.87×** | **46.8%** | 102.0 img/s | 1,869 B | 536.7 MB |
| **8** | 12.105 s | 6.614 s | **2.07×** | **25.9%** | 112.8 img/s | 3,739 B | 536.7 MB |

![Exported Speedup & Efficiency Curves](benchmarks/speedup_curves.png)

### Key Performance Findings

1. **99.9993% IPC Serialization Elimination**:
   - Traditional `multiprocessing` queues would serialize and copy **536.7 MB** across pipes (`in + out`), whereas our `SharedMemory` engine transmits only **467 B – 3,739 B** of `ChunkTask` metadata (**27,118× less IPC traffic** in the head-to-head comparison).
2. **Sub-Linear Speedup & Amdahl's Law ($S < p$)**:
   - Going from 1 → 4 physical cores cuts compute time from **25.07s → 13.39s** (`1.87×`). Moving from 4 → 8 logical cores (Hyper-Threading/SMT) adds a smaller gain (`13.39s → 12.11s`, `2.07×`), causing efficiency $E = S/p$ to decline from `68.9%` → `46.8%` → `25.9%`.
   - **Why?** Three real hardware effects observable on laptops/workstations:
     1. **Physical vs. Logical Cores (SMT)**: 8 logical threads share 4 physical FPUs/SIMD pipelines, so compute-heavy SIMD math saturates near the physical core count.
     2. **Turbo Boost Power Throttling**: Single-core runs sustain peak turbo frequency, whereas all-core parallel runs lower clock speed to stay within CPU thermal/TDP limits.
     3. **Shared DRAM & L3 Cache Contention**: Multiple workers streaming image frames simultaneously compete for shared L3 cache and memory controller bandwidth.
3. **Windows `spawn` Pool Startup Cost**:
   - Unlike Linux `fork`, Windows spawns fresh Python interpreters (`1.77s` for 1 worker up to `6.61s` for 8 workers). Pre-warming the pool separates one-time process-creation latency from pure zero-copy compute time and explains why process pools should be reused across batches in production systems.

---

## 5. Quick Viva Preparation Notes

- **Q: Why doesn't Python `threading` achieve multi-core speedup for CPU-bound workloads?**
  - *A:* CPython's **Global Interpreter Lock (GIL)** allows only one thread to execute Python bytecode at a time inside a process. `multiprocessing.Pool` creates separate OS processes with independent interpreters and GILs, enabling true parallel execution across physical CPU cores.
- **Q: How does `multiprocessing.shared_memory` achieve zero-copy data sharing?**
  - *A:* The coordinator allocates a named OS shared-memory segment (`SharedMemory(create=True, size=N)`) mapped into physical RAM. Workers attach to the exact same physical pages by string name (`SharedMemory(name=...)`) and wrap `shm.buf` directly as a NumPy `ndarray` without copying bytes or pickling arrays over IPC pipes.
- **Q: How do you prevent race conditions when multiple workers write to `output_shm` concurrently?**
  - *A:* The coordinator partitions `[0, total_items)` into **disjoint, contiguous slices** (`[start_idx : end_idx)`). Each worker writes exclusively to its own slice of `output_shm`, guaranteeing bit-for-bit deterministic, lock-free thread/process safety (verified by `test_zero_copy_image_batch_parallel_execution_and_cleanup`).
- **Q: Why must workers call `close()` while only the coordinator calls `unlink()`?**
  - *A:* `close()` detaches the calling process's virtual memory mapping without destroying the shared segment for other processes. `unlink()` requests the OS to destroy and reclaim the shared memory block once all handles are closed; calling `unlink()` too early in a worker would break sibling workers.
- **Q: Why does parallel efficiency $E = S/p$ drop as core count increases?**
  - *A:* By **Amdahl's Law** ($S(p) = \frac{1}{f + (1-f)/p}$), any serial overhead $f$, memory-bus contention, L3 cache sharing, SMT (hyper-threading) ALU sharing, and CPU thermal clock scaling reduce marginal speedup at higher core counts.
