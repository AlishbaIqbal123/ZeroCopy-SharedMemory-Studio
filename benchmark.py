"""Automated Speedup (S = T1 / Tp) & Parallel Efficiency (E = S / p) Benchmarking Suite.

Evaluates the exact same in-memory shared dataset across increasing CPU core
counts (e.g. 1, 2, 4, 8, ...), computes Amdahl's Law metrics, emits real-time
progress callbacks for live GUI plotting, and exports JSON/CSV/PNG reports.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import platform
import time
from typing import Any, Callable

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import psutil

from shared_engine import (
    ExecutionReport,
    SharedMemoryEngine,
    WORKLOAD_IMAGE_BATCH,
)


@dataclass(frozen=True)
class BenchmarkPoint:
    """Single core-count measurement in a speedup sweep."""

    cores: int
    elapsed_sec: float
    pool_init_sec: float
    total_wall_sec: float
    speedup: float
    efficiency: float
    efficiency_pct: float
    throughput_items_per_sec: float
    bandwidth_gb_per_sec: float
    ipc_metadata_bytes: int
    buffer_bytes_total: int
    peak_ram_gb: float
    amdahl_serial_fraction: float


@dataclass
class BenchmarkSuiteResult:
    """Complete multi-core benchmark run with system metadata and points."""

    timestamp: str
    workload: str
    shape: list[int]
    dtype_str: str
    total_items: int
    buffer_gb: float
    intensity: int
    physical_cores: int
    logical_cores: int
    total_ram_gb: float
    platform_info: str
    t1_sec: float
    points: list[BenchmarkPoint]

    @property
    def max_speedup(self) -> float:
        return max((p.speedup for p in self.points), default=1.0)

    @property
    def best_point(self) -> BenchmarkPoint | None:
        if not self.points:
            return None
        return max(self.points, key=lambda p: p.speedup)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "workload": self.workload,
            "shape": self.shape,
            "dtype_str": self.dtype_str,
            "total_items": self.total_items,
            "buffer_gb": round(self.buffer_gb, 4),
            "intensity": self.intensity,
            "physical_cores": self.physical_cores,
            "logical_cores": self.logical_cores,
            "total_ram_gb": round(self.total_ram_gb, 2),
            "platform_info": self.platform_info,
            "t1_sec": round(self.t1_sec, 4),
            "max_speedup": round(self.max_speedup, 4),
            "points": [asdict(p) for p in self.points],
        }


def default_core_sweep(max_cores: int | None = None) -> list[int]:
    """Build a clean power-of-two core count ladder up to ``max_cores``."""
    logical = psutil.cpu_count(logical=True) or os.cpu_count() or 4
    ceiling = int(max_cores) if max_cores is not None else logical
    ceiling = max(1, ceiling)
    ladder = [c for c in (1, 2, 4, 8, 16) if c <= ceiling]
    if ceiling not in ladder:
        ladder.append(ceiling)
    return sorted(set(ladder))


def compute_speedup_metrics(
    t1_sec: float,
    tp_sec: float,
    cores: int,
) -> tuple[float, float, float]:
    """Return ``(speedup, efficiency, amdahl_serial_fraction)``.

    Formulas:
      - Speedup:    S = T1 / Tp
      - Efficiency: E = S / p
      - Amdahl f:   f = (1/S - 1/p) / (1 - 1/p)  for p > 1
    """
    p = max(1, int(cores))
    if tp_sec <= 0 or t1_sec <= 0:
        return 1.0, 1.0 / p, 0.0
    speedup = t1_sec / tp_sec
    efficiency = speedup / p
    if p == 1 or speedup <= 0:
        serial_f = 0.0
    else:
        serial_f = ((1.0 / speedup) - (1.0 / p)) / (1.0 - (1.0 / p))
        serial_f = max(0.0, min(1.0, serial_f))
    return speedup, efficiency, serial_f


def run_benchmark_suite(
    engine: SharedMemoryEngine,
    core_counts: list[int] | None = None,
    intensity: int = 2,
    use_map_async: bool = True,
    on_point: Callable[[BenchmarkPoint, int, int], None] | None = None,
    on_status: Callable[[str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> BenchmarkSuiteResult:
    """Benchmark an already-allocated shared memory dataset across ``core_counts``.

    Always starts with ``1`` core to capture the true single-core baseline ``T1``.
    """
    if not engine.is_allocated or engine.spec is None:
        raise RuntimeError("SharedMemoryEngine must be allocated before benchmarking.")

    sweep = sorted(set([1] + [max(1, int(c)) for c in (core_counts or default_core_sweep())]))
    points: list[BenchmarkPoint] = []
    t1_sec = 0.0

    for idx, cores in enumerate(sweep):
        if cancel_check and cancel_check():
            if on_status:
                on_status("Benchmark cancelled by user.")
            break

        if on_status:
            on_status(f"Benchmarking {cores} core(s) ({idx + 1}/{len(sweep)})...")

        report: ExecutionReport = engine.run_parallel(
            num_workers=cores,
            intensity=intensity,
            use_map_async=use_map_async,
        )

        if cores == 1 or t1_sec <= 0:
            t1_sec = report.elapsed_sec

        speedup, efficiency, serial_f = compute_speedup_metrics(
            t1_sec=t1_sec,
            tp_sec=report.elapsed_sec,
            cores=cores,
        )
        point = BenchmarkPoint(
            cores=cores,
            elapsed_sec=report.elapsed_sec,
            pool_init_sec=report.pool_init_sec,
            total_wall_sec=report.total_wall_sec,
            speedup=speedup,
            efficiency=efficiency,
            efficiency_pct=efficiency * 100.0,
            throughput_items_per_sec=report.throughput_items_per_sec,
            bandwidth_gb_per_sec=report.bandwidth_gb_per_sec,
            ipc_metadata_bytes=report.ipc_metadata_bytes,
            buffer_bytes_total=report.buffer_bytes_total,
            peak_ram_gb=report.peak_ram_gb,
            amdahl_serial_fraction=serial_f,
        )
        points.append(point)

        if on_point:
            on_point(point, idx + 1, len(sweep))

    vm = psutil.virtual_memory()
    return BenchmarkSuiteResult(
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        workload=str(engine.spec["workload"]),
        shape=list(engine.spec["shape"]),
        dtype_str=str(engine.spec["dtype_str"]),
        total_items=int(engine.spec["total_items"]),
        buffer_gb=float(engine.spec["actual_ram_gb"]),
        intensity=int(intensity),
        physical_cores=psutil.cpu_count(logical=False) or 1,
        logical_cores=psutil.cpu_count(logical=True) or os.cpu_count() or 1,
        total_ram_gb=vm.total / (1024**3),
        platform_info=f"{platform.system()} {platform.release()} | Python {platform.python_version()}",
        t1_sec=t1_sec,
        points=points,
    )


def render_benchmark_figure(
    points: list[BenchmarkPoint],
    fig: Figure | None = None,
    title_suffix: str = "",
) -> Figure:
    """Populate a 3-panel dark-themed Matplotlib figure with live speedup curves.

    Panels:
      1. Execution Time (Tp in seconds) vs. CPU Cores
      2. Speedup Factor (S = T1 / Tp) vs. Ideal Linear Speedup
      3. Parallel Efficiency (E = S / p * 100%) vs. CPU Cores
    """
    if fig is None:
        fig = Figure(figsize=(11.5, 3.8), dpi=110)

    fig.clear()
    fig.patch.set_facecolor("#0f172a")

    axes = fig.subplots(1, 3)
    bg = "#111c33"
    grid_col = "#243554"
    text_col = "#e2e8f0"
    muted_col = "#94a3b8"

    for ax in axes:
        ax.set_facecolor(bg)
        ax.grid(True, color=grid_col, linestyle="--", linewidth=0.7, alpha=0.8)
        ax.tick_params(colors=muted_col, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    if not points:
        for ax, ttl in zip(
            axes,
            [
                "Execution Time (Tp)",
                "Speedup Factor (S = T1 / Tp)",
                "Parallel Efficiency (E = S / p)",
            ],
        ):
            ax.set_title(ttl, color=text_col, fontsize=10, fontweight="bold", pad=8)
            ax.text(
                0.5,
                0.5,
                "Run Benchmark to plot live curves",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color=muted_col,
                fontsize=9,
            )
        fig.tight_layout(pad=1.6)
        return fig

    cores = [p.cores for p in points]
    times = [p.elapsed_sec for p in points]
    speedups = [p.speedup for p in points]
    effs = [p.efficiency_pct for p in points]

    # Panel 1: Execution Time
    ax0 = axes[0]
    ax0.plot(cores, times, marker="o", linewidth=2.4, markersize=6, color="#38bdf8", label="Measured Tp")
    ax0.fill_between(cores, times, color="#38bdf8", alpha=0.12)
    for c, t in zip(cores, times):
        ax0.annotate(
            f"{t:.2f}s",
            (c, t),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            color="#e0f2fe",
            fontsize=8,
        )
    ax0.set_title("Execution Time vs. Cores", color=text_col, fontsize=10, fontweight="bold", pad=8)
    ax0.set_xlabel("CPU Cores (p)", color=muted_col, fontsize=8.5)
    ax0.set_ylabel("Time (seconds)", color=muted_col, fontsize=8.5)
    ax0.set_xticks(cores)
    ax0.set_ylim(0, max(times) * 1.22)

    # Panel 2: Speedup vs. Ideal
    ax1 = axes[1]
    ax1.plot(cores, cores, linestyle="--", linewidth=1.4, color="#64748b", label="Ideal Linear (S = p)")
    ax1.plot(cores, speedups, marker="s", linewidth=2.4, markersize=6, color="#34d399", label="Measured S = T1/Tp")
    ax1.fill_between(cores, speedups, color="#34d399", alpha=0.12)
    for c, s in zip(cores, speedups):
        ax1.annotate(
            f"{s:.2f}x",
            (c, s),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            color="#d1fae5",
            fontsize=8,
        )
    ax1.set_title("Speedup Curve (S = T1 / Tp)", color=text_col, fontsize=10, fontweight="bold", pad=8)
    ax1.set_xlabel("CPU Cores (p)", color=muted_col, fontsize=8.5)
    ax1.set_ylabel("Speedup (x)", color=muted_col, fontsize=8.5)
    ax1.set_xticks(cores)
    ax1.set_ylim(0, max(max(cores), max(speedups)) * 1.18)
    ax1.legend(loc="upper left", frameon=False, fontsize=7.8, labelcolor=text_col)

    # Panel 3: Parallel Efficiency
    ax2 = axes[2]
    ax2.axhline(100.0, linestyle="--", linewidth=1.2, color="#64748b", label="100% Ideal")
    ax2.plot(cores, effs, marker="^", linewidth=2.4, markersize=6, color="#f59e0b", label="Efficiency E = S/p")
    ax2.fill_between(cores, effs, color="#f59e0b", alpha=0.12)
    for c, e in zip(cores, effs):
        ax2.annotate(
            f"{e:.0f}%",
            (c, e),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            color="#fef3c7",
            fontsize=8,
        )
    ax2.set_title("Parallel Efficiency (E = S / p)", color=text_col, fontsize=10, fontweight="bold", pad=8)
    ax2.set_xlabel("CPU Cores (p)", color=muted_col, fontsize=8.5)
    ax2.set_ylabel("Efficiency (%)", color=muted_col, fontsize=8.5)
    ax2.set_xticks(cores)
    ax2.set_ylim(0, max(115.0, max(effs) * 1.18))
    ax2.legend(loc="lower left", frameon=False, fontsize=7.8, labelcolor=text_col)

    if title_suffix:
        fig.suptitle(title_suffix, color=text_col, fontsize=10.5, fontweight="bold", y=0.99)
        fig.tight_layout(rect=(0, 0, 1, 0.93), pad=1.4)
    else:
        fig.tight_layout(pad=1.5)
    return fig


def export_benchmark_artifacts(
    result: BenchmarkSuiteResult,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Save JSON data, CSV table, and high-res PNG speedup curves to ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "benchmark_results.json"
    csv_path = out / "benchmark_summary.csv"
    png_path = out / "speedup_curves.png"

    json_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "cores",
            "elapsed_sec",
            "pool_init_sec",
            "total_wall_sec",
            "speedup",
            "efficiency",
            "efficiency_pct",
            "throughput_items_per_sec",
            "bandwidth_gb_per_sec",
            "ipc_metadata_bytes",
            "buffer_bytes_total",
            "peak_ram_gb",
            "amdahl_serial_fraction",
        ])
        for p in result.points:
            writer.writerow([
                p.cores,
                f"{p.elapsed_sec:.4f}",
                f"{p.pool_init_sec:.4f}",
                f"{p.total_wall_sec:.4f}",
                f"{p.speedup:.4f}",
                f"{p.efficiency:.4f}",
                f"{p.efficiency_pct:.2f}",
                f"{p.throughput_items_per_sec:.2f}",
                f"{p.bandwidth_gb_per_sec:.4f}",
                p.ipc_metadata_bytes,
                p.buffer_bytes_total,
                f"{p.peak_ram_gb:.3f}",
                f"{p.amdahl_serial_fraction:.4f}",
            ])

    fig = render_benchmark_figure(
        result.points,
        title_suffix=(
            f"Zero-Copy Shared Memory Benchmark | {result.workload} | "
            f"{result.total_items:,} items ({result.buffer_gb:.2f} GB RAM)"
        ),
    )
    FigureCanvasAgg(fig)
    fig.savefig(png_path, dpi=150, facecolor=fig.get_facecolor())
    return {"json": json_path, "csv": csv_path, "png": png_path}


def run_cli_benchmark(
    workload: str = WORKLOAD_IMAGE_BATCH,
    ram_gb: float = 0.5,
    intensity: int = 2,
    core_counts: list[int] | None = None,
    output_dir: str | Path = "benchmarks",
) -> BenchmarkSuiteResult:
    """Headless CLI runner for automated verification and report generation."""
    print(f"[Benchmark] Allocating {ram_gb:.2f} GB shared buffer for '{workload}'...")
    with SharedMemoryEngine() as engine:
        spec = engine.allocate(
            workload=workload,
            target_ram_gb=ram_gb,
            progress_cb=lambda msg, _: print(f"  {msg}"),
        )
        print(
            f"[Benchmark] Allocated shape={spec['shape']} dtype={spec['dtype_str']} "
            f"({spec['actual_ram_gb']:.3f} GB total shared RAM)"
        )

        def _on_point(pt: BenchmarkPoint, idx: int, total: int) -> None:
            print(
                f"  [{idx}/{total}] p={pt.cores:2d} cores | "
                f"Tp={pt.elapsed_sec:6.3f}s | S={pt.speedup:5.2f}x | "
                f"E={pt.efficiency_pct:5.1f}% | BW={pt.bandwidth_gb_per_sec:5.2f} GB/s | "
                f"IPC={pt.ipc_metadata_bytes} B"
            )

        res = run_benchmark_suite(
            engine=engine,
            core_counts=core_counts,
            intensity=intensity,
            on_point=_on_point,
        )
        paths = export_benchmark_artifacts(res, output_dir)
        print(f"[Benchmark] Exported artifacts: {', '.join(str(p) for p in paths.values())}")
        return res
