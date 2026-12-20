"""Automated verification suite for ZeroCopy_RAM_Processor.

Verifies:
1. Contiguous disjoint chunk partitioning (zero overlap, full coverage).
2. Zero-copy SharedMemory allocation, multi-process writes, determinism, and cleanup.
3. Both workloads: High-Res Image Batch (500+ images) & Parallel Matrix Analytics.
4. Zero-Copy IPC payload minimization (>99.99% IPC reduction).
5. Speedup (S = T1/Tp), Efficiency (E = S/p), Amdahl's Law math & artifact export.
6. Headless PyQt6 GUI instantiation & live widget updates.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import (
    compute_speedup_metrics,
    default_core_sweep,
    export_benchmark_artifacts,
    run_benchmark_suite,
)
from sample_data.generate_dataset import generate_sample_images
from shared_engine import (
    SharedMemoryEngine,
    WORKLOAD_IMAGE_BATCH,
    WORKLOAD_MATRIX_ANALYTICS,
    compute_dataset_spec_for_ram,
    partition_contiguous_chunks,
)


def test_partition_contiguous_chunks_disjoint_and_complete() -> None:
    slices = partition_contiguous_chunks(total_items=513, num_chunks=8)
    assert len(slices) == 8
    covered = []
    for idx, (s, e) in enumerate(slices):
        assert e > s
        if idx > 0:
            assert s == slices[idx - 1][1], "Chunks must be contiguous and disjoint"
        covered.extend(range(s, e))
    assert covered == list(range(513))


def test_dataset_spec_guarantees_500_plus_images() -> None:
    spec = compute_dataset_spec_for_ram(target_ram_gb=0.5, workload=WORKLOAD_IMAGE_BATCH)
    assert spec["total_items"] >= 500
    assert spec["shape"][0] == spec["total_items"]
    assert spec["shape"][3] == 3


def test_zero_copy_image_batch_parallel_execution_and_cleanup(tmp_path: Path) -> None:
    sample_dir = tmp_path / "imgs"
    generate_sample_images(sample_dir, count=4, resolution=128)

    with SharedMemoryEngine() as engine:
        spec = engine.allocate(
            workload=WORKLOAD_IMAGE_BATCH,
            target_ram_gb=0.1,
            image_resolution=128,
            min_images=500,
            image_folder=sample_dir,
            enforce_safe_limit=False,
        )
        assert engine.is_allocated
        assert spec["total_items"] >= 500

        # Run single-worker and multi-worker and verify identical output bytes (zero race conditions)
        rep1 = engine.run_parallel(num_workers=1, intensity=1, use_map_async=False)
        out_single = np.array(engine.output_array, copy=True)

        engine.output_array.fill(0)
        rep2 = engine.run_parallel(num_workers=2, intensity=1, use_map_async=True)
        out_multi = np.array(engine.output_array, copy=True)

        assert np.array_equal(out_single, out_multi), "Parallel output must match single-core output bit-for-bit"
        assert int(out_multi.sum()) > 0, "Output shared buffer must contain processed pixel data"
        assert rep2.zero_copy_ratio_pct > 99.99
        assert rep2.ipc_metadata_bytes < 10_000
        assert len(rep2.worker_pids) >= 1

        pair = engine.get_preview_image_pair(0)
        assert pair is not None
        assert pair[0].size == (128, 128)
        assert pair[1].size == (128, 128)

    assert not engine.is_allocated


def test_zero_copy_matrix_analytics_and_ipc_comparison() -> None:
    with SharedMemoryEngine() as engine:
        engine.allocate(
            workload=WORKLOAD_MATRIX_ANALYTICS,
            target_ram_gb=0.06,
            matrix_cols=256,
            enforce_safe_limit=False,
        )
        rep = engine.run_parallel(num_workers=2, intensity=1, use_map_async=True)
        assert rep.total_items >= 4096
        assert rep.elapsed_sec > 0
        assert np.isfinite(engine.output_array).all()
        # L2 row norms should be ~1.0
        norms = np.linalg.norm(engine.output_array[:16], axis=1)
        assert np.allclose(norms, 1.0, atol=1e-3)

        cmp_res = engine.compare_zero_copy_vs_ipc(num_workers=2, sample_items=1024, intensity=1)
        assert cmp_res["ipc_reduction_factor"] > 100.0
        assert cmp_res["zero_copy_sec"] > 0
        assert cmp_res["ipc_copy_sec"] > 0


def test_speedup_metrics_and_benchmark_export(tmp_path: Path) -> None:
    s, e, f = compute_speedup_metrics(t1_sec=4.0, tp_sec=1.0, cores=4)
    assert s == pytest.approx(4.0)
    assert e == pytest.approx(1.0)
    assert f == pytest.approx(0.0)

    s2, e2, f2 = compute_speedup_metrics(t1_sec=4.0, tp_sec=2.0, cores=4)
    assert s2 == pytest.approx(2.0)
    assert e2 == pytest.approx(0.5)
    assert 0.0 < f2 < 1.0

    sweep = default_core_sweep(max_cores=4)
    assert sweep == [1, 2, 4]

    with SharedMemoryEngine() as engine:
        engine.allocate(
            workload=WORKLOAD_MATRIX_ANALYTICS,
            target_ram_gb=0.04,
            matrix_cols=256,
            enforce_safe_limit=False,
        )
        seen_cores: list[int] = []
        res = run_benchmark_suite(
            engine=engine,
            core_counts=[1, 2],
            intensity=1,
            on_point=lambda pt, _i, _n: seen_cores.append(pt.cores),
        )
        assert seen_cores == [1, 2]
        assert len(res.points) == 2
        assert res.points[0].speedup == pytest.approx(1.0)
        paths = export_benchmark_artifacts(res, tmp_path / "bench_out")
        assert paths["json"].exists()
        assert paths["csv"].exists()
        assert paths["png"].exists() and paths["png"].stat().st_size > 5_000


def test_gui_window_headless_startup() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from gui import ZeroCopyDashboardWindow

    app = QApplication.instance() or QApplication([])
    win = ZeroCopyDashboardWindow()
    win.show()
    win._poll_telemetry()
    app.processEvents()
    pm = win.grab()
    assert pm.width() > 400 and pm.height() > 300
    assert win.ram_slider.maximum() == 7
    assert win.core_combo.count() == 5
    win.close()
    app.processEvents()
