"""Zero-Copy In-Memory Shared Data Engine & Multiprocessing Pool Executor.

Core PDC Concepts Demonstrated:
1. Bypassing Python's GIL via ``multiprocessing.Pool`` (true multi-core execution).
2. Zero-Copy Shared Memory via ``multiprocessing.shared_memory.SharedMemory``
   paired with NumPy array views — workers receive only tiny metadata descriptors
   (~200 bytes) instead of pickling megabytes/gigabytes of payload over IPC pipes.
3. In-Memory Contiguous Workload Chunking — datasets are partitioned into
   disjoint index slices ``[start:end]`` so every worker reads and writes directly
   in RAM with zero race conditions and zero data copies.
4. Safe Lifecycle & Windows ``spawn`` Compatibility — top-level worker functions,
   explicit handle closing in workers, and guaranteed ``close()`` + ``unlink()``
   cleanup in the coordinator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import multiprocessing as mp
from multiprocessing import shared_memory
import os
from pathlib import Path
import pickle
import time
from typing import Any, Callable

import numpy as np
from PIL import Image
import psutil


# ---------------------------------------------------------------------------
# Workload Identifiers & Hardware Helpers
# ---------------------------------------------------------------------------

WORKLOAD_IMAGE_BATCH = "image_batch"
WORKLOAD_MATRIX_ANALYTICS = "matrix_analytics"

RAM_PRESET_GB = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 24.0]
CORE_PRESETS = [1, 2, 4, 8, 16]


@dataclass(frozen=True)
class HardwareSnapshot:
    """Point-in-time hardware telemetry read from ``psutil``."""

    physical_cores: int
    logical_cores: int
    total_ram_gb: float
    available_ram_gb: float
    used_ram_gb: float
    ram_percent: float
    per_core_cpu: list[float]
    total_cpu_percent: float


def get_hardware_snapshot(per_cpu_interval: float | None = None) -> HardwareSnapshot:
    """Capture current CPU and RAM telemetry."""
    vm = psutil.virtual_memory()
    per_core = psutil.cpu_percent(interval=per_cpu_interval, percpu=True)
    total_cpu = float(sum(per_core) / len(per_core)) if per_core else 0.0
    return HardwareSnapshot(
        physical_cores=psutil.cpu_count(logical=False) or 1,
        logical_cores=psutil.cpu_count(logical=True) or os.cpu_count() or 1,
        total_ram_gb=vm.total / (1024**3),
        available_ram_gb=vm.available / (1024**3),
        used_ram_gb=vm.used / (1024**3),
        ram_percent=float(vm.percent),
        per_core_cpu=[float(x) for x in per_core],
        total_cpu_percent=total_cpu,
    )


def get_safe_max_allocatable_gb(reserve_headroom_gb: float = 0.6) -> float:
    """Return a safe upper bound (GB) for RAM buffer allocation on this host.

    Leaves OS headroom so testing on 8-16 GB laptops does not trigger OOM/swapping,
    while allowing full 16-24 GB allocations on 32 GB+ workstations.
    """
    vm = psutil.virtual_memory()
    avail_gb = vm.available / (1024**3)
    return max(0.125, round(avail_gb - reserve_headroom_gb, 3))


# ---------------------------------------------------------------------------
# Zero-Copy Task Descriptor (Tiny IPC Payload)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ChunkTask:
    """Lightweight metadata passed to each worker process via ``Pool.starmap``.

    Notice that NO image pixels or matrix floats are included here — only the OS
    shared memory names, array shape/dtype, and the worker's disjoint slice range.
    """

    in_shm_name: str
    out_shm_name: str
    shape: tuple[int, ...]
    dtype_str: str
    start_idx: int
    end_idx: int
    workload: str
    intensity: int = 2
    worker_slot: int = 0


@dataclass(frozen=True)
class ChunkResult:
    """Compact summary returned by each worker after writing directly to ``out_shm``."""

    worker_pid: int
    worker_slot: int
    start_idx: int
    end_idx: int
    items_processed: int
    bytes_processed: int
    elapsed_sec: float
    checksum: float


@dataclass
class ExecutionReport:
    """Aggregate execution metrics for a single parallel run."""

    workload: str
    num_workers: int
    total_items: int
    shape: tuple[int, ...]
    dtype_str: str
    buffer_bytes_total: int  # input + output shared memory bytes
    ipc_metadata_bytes: int  # actual pickled bytes sent over multiprocessing pipe
    elapsed_sec: float
    throughput_items_per_sec: float
    bandwidth_gb_per_sec: float
    worker_pids: list[int]
    chunk_results: list[ChunkResult] = field(default_factory=list)
    peak_ram_gb: float = 0.0
    zero_copy_ratio_pct: float = 99.99
    pool_init_sec: float = 0.0
    total_wall_sec: float = 0.0

    @property
    def buffer_mb(self) -> float:
        return self.buffer_bytes_total / (1024**2)

    @property
    def buffer_gb(self) -> float:
        return self.buffer_bytes_total / (1024**3)


# ---------------------------------------------------------------------------
# Pure CPU-Bound Worker Kernels (Executed Inside Worker Processes)
# ---------------------------------------------------------------------------

def _init_worker_env() -> None:
    """Prevent inner BLAS/OpenMP thread oversubscription inside Pool workers."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


def _process_image_slice(
    in_slice: np.ndarray,
    out_slice: np.ndarray,
    intensity: int,
) -> float:
    """Execute a cache-resident, ALU-bound multi-stage image filter directly on shared RAM.

    Processes one image at a time using reusable L2-cache-resident float32 scratch
    buffers so workers do not thrash DRAM with giant temporary allocations:
      1. Separable 3x3 Gaussian smoothing (horizontal + vertical passes) in-place.
      2. 2D Sobel gradient magnitude edge detection on luminance.
      3. Unsharp mask + nonlinear trigonometric/gamma tone mapping + edge blend.
      4. Zero-copy write of processed uint8 RGB pixels directly into ``out_slice``.
    """
    checksum = 0.0
    n_imgs, h, w, _ = in_slice.shape
    passes = max(1, int(intensity))

    # Reusable per-worker L2-cache-resident scratch buffers (only ~2-3 MB total)
    tile = np.empty((h, w, 3), dtype=np.float32)
    blur = np.empty((h, w, 3), dtype=np.float32)
    tmp = np.empty((h, w, 3), dtype=np.float32)
    luma = np.empty((h, w), dtype=np.float32)
    gx = np.empty((h, w), dtype=np.float32)
    gy = np.empty((h, w), dtype=np.float32)

    inv255 = np.float32(1.0 / 255.0)
    q25 = np.float32(0.25)
    q50 = np.float32(0.50)

    for i in range(n_imgs):
        np.multiply(in_slice[i], inv255, out=tile, casting="unsafe")
        np.copyto(blur, tile)

        # Separable 3x3 binomial Gaussian blur ([1, 2, 1] / 4 horizontally then vertically)
        for _ in range(passes):
            # Horizontal pass -> tmp
            tmp[:, 1:-1, :] = blur[:, :-2, :] * q25 + blur[:, 1:-1, :] * q50 + blur[:, 2:, :] * q25
            tmp[:, 0, :] = blur[:, 0, :]
            tmp[:, -1, :] = blur[:, -1, :]
            # Vertical pass -> blur
            blur[1:-1, :, :] = tmp[:-2, :, :] * q25 + tmp[1:-1, :, :] * q50 + tmp[2:, :, :] * q25
            blur[0, :, :] = tmp[0, :, :]
            blur[-1, :, :] = tmp[-1, :, :]

        # Luminance + 2D Sobel edge magnitude
        np.multiply(blur[:, :, 0], np.float32(0.299), out=luma)
        luma += blur[:, :, 1] * np.float32(0.587)
        luma += blur[:, :, 2] * np.float32(0.114)

        gx.fill(0.0)
        gy.fill(0.0)
        gx[1:-1, 1:-1] = (
            (luma[:-2, 2:] - luma[:-2, :-2])
            + np.float32(2.0) * (luma[1:-1, 2:] - luma[1:-1, :-2])
            + (luma[2:, 2:] - luma[2:, :-2])
        )
        gy[1:-1, 1:-1] = (
            (luma[2:, :-2] - luma[:-2, :-2])
            + np.float32(2.0) * (luma[2:, 1:-1] - luma[:-2, 1:-1])
            + (luma[2:, 2:] - luma[:-2, 2:])
        )
        edges = np.hypot(gx, gy)

        # Unsharp mask + ALU-heavy filmic tone curve + edge accent
        np.subtract(tile, blur, out=tmp)
        tmp *= np.float32(0.75)
        tmp += tile
        np.clip(tmp, 0.0, 1.0, out=tmp)
        # Smooth nonlinear S-curve tone mapping (CPU ALU-bound, cache-resident)
        np.sin(tmp * np.float32(1.5707963), out=blur)
        blur *= np.float32(0.84)
        blur += edges[:, :, np.newaxis] * np.float32(0.18)
        np.clip(blur, 0.0, 1.0, out=blur)
        blur *= np.float32(255.0)

        # Zero-copy write directly into this worker's disjoint SharedMemory output slice
        out_slice[i] = blur.astype(np.uint8)
        checksum += float(edges.mean())

    return checksum


def _process_matrix_slice(
    in_slice: np.ndarray,
    out_slice: np.ndarray,
    intensity: int,
) -> float:
    """Execute L2-cache-resident CPU-bound matrix analytics & feature transformations."""
    checksum = 0.0
    n_rows = in_slice.shape[0]
    passes = max(1, int(intensity))
    micro = 64

    for i in range(0, n_rows, micro):
        j = min(n_rows, i + micro)
        x = np.array(in_slice[i:j], dtype=np.float32, copy=True)

        mean = x.mean(axis=1, keepdims=True)
        std = x.std(axis=1, keepdims=True) + np.float32(1e-6)
        acc = (x - mean) / std

        for p in range(passes):
            phase = np.float32(0.5 + 0.25 * p)
            acc = (
                np.tanh(acc * phase)
                + np.float32(0.35) * np.sin(acc * np.float32(1.7))
                + np.float32(0.15) * np.cos(acc * acc)
            )

        mixed = np.empty_like(acc)
        mixed[:, 1:-1] = (
            np.float32(0.25) * acc[:, :-2]
            + np.float32(0.50) * acc[:, 1:-1]
            + np.float32(0.25) * acc[:, 2:]
        )
        mixed[:, 0] = acc[:, 0]
        mixed[:, -1] = acc[:, -1]

        norm = np.linalg.norm(mixed, axis=1, keepdims=True) + np.float32(1e-6)
        mixed /= norm
        out_slice[i:j] = mixed
        checksum += float(mixed.mean())

    return checksum


def _zero_copy_worker(task: ChunkTask) -> ChunkResult:
    """Top-level worker entry point (Windows ``spawn`` safe).

    Attaches to existing shared memory segments by name (NO data copying),
    creates zero-copy NumPy views over ``shm.buf``, computes strictly on
    ``[task.start_idx : task.end_idx]``, and closes its local handles.
    """
    t0 = time.perf_counter()
    in_shm = shared_memory.SharedMemory(name=task.in_shm_name)
    out_shm = shared_memory.SharedMemory(name=task.out_shm_name)
    try:
        dtype = np.dtype(task.dtype_str)
        in_arr = np.ndarray(task.shape, dtype=dtype, buffer=in_shm.buf)
        out_arr = np.ndarray(task.shape, dtype=dtype, buffer=out_shm.buf)

        in_slice = in_arr[task.start_idx : task.end_idx]
        out_slice = out_arr[task.start_idx : task.end_idx]

        if task.workload == WORKLOAD_IMAGE_BATCH:
            checksum = _process_image_slice(in_slice, out_slice, task.intensity)
        elif task.workload == WORKLOAD_MATRIX_ANALYTICS:
            checksum = _process_matrix_slice(in_slice, out_slice, task.intensity)
        else:
            raise ValueError(f"Unsupported workload: {task.workload}")

        elapsed = time.perf_counter() - t0
        return ChunkResult(
            worker_pid=os.getpid(),
            worker_slot=task.worker_slot,
            start_idx=task.start_idx,
            end_idx=task.end_idx,
            items_processed=task.end_idx - task.start_idx,
            bytes_processed=int(in_slice.nbytes + out_slice.nbytes),
            elapsed_sec=elapsed,
            checksum=checksum,
        )
    finally:
        # Workers ONLY close their handles; coordinator calls unlink().
        in_shm.close()
        out_shm.close()


def _warmup_worker(_: int) -> int:
    """No-op worker to pre-warm spawned worker processes before timing compute."""
    return os.getpid()


def _ipc_copy_worker(
    payload_chunk: np.ndarray,
    workload: str,
    intensity: int,
) -> tuple[np.ndarray, float]:
    """Traditional IPC-copy worker for side-by-side comparison.

    Unlike ``_zero_copy_worker``, this receives a full pickled copy of the NumPy
    array over the multiprocessing IPC pipe and pickles the full result array back.
    """
    t0 = time.perf_counter()
    out_chunk = np.empty_like(payload_chunk)
    if workload == WORKLOAD_IMAGE_BATCH:
        _process_image_slice(payload_chunk, out_chunk, intensity)
    else:
        _process_matrix_slice(payload_chunk, out_chunk, intensity)
    return out_chunk, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Coordinator: Shared Memory Lifecycle & Parallel Pool Engine
# ---------------------------------------------------------------------------

def partition_contiguous_chunks(total_items: int, num_chunks: int) -> list[tuple[int, int]]:
    """Divide ``total_items`` into contiguous, disjoint ``(start, end)`` slices."""
    if total_items <= 0:
        raise ValueError("total_items must be positive")
    n_chunks = max(1, min(int(num_chunks), total_items))
    base, rem = divmod(total_items, n_chunks)
    slices: list[tuple[int, int]] = []
    cursor = 0
    for i in range(n_chunks):
        size = base + (1 if i < rem else 0)
        slices.append((cursor, cursor + size))
        cursor += size
    return slices


def compute_dataset_spec_for_ram(
    target_ram_gb: float,
    workload: str,
    image_resolution: int = 512,
    min_images: int = 500,
    matrix_cols: int = 1024,
) -> dict[str, Any]:
    """Map a target RAM allocation budget (input + output buffers) to array shape.

    Because the engine allocates BOTH an input shared memory buffer and an output
    shared memory buffer, each buffer occupies ``target_ram_gb / 2``.
    """
    total_bytes = max(int(target_ram_gb * (1024**3)), 16 * 1024 * 1024)
    single_buffer_bytes = total_bytes // 2

    if workload == WORKLOAD_IMAGE_BATCH:
        res = int(image_resolution)
        bytes_per_image = res * res * 3  # RGB uint8
        # Automatically adjust resolution down if user selected very small RAM
        # while still honoring >= 500 images for batch workloads!
        if single_buffer_bytes // bytes_per_image < min_images and target_ram_gb < 1.0:
            res = 256
            bytes_per_image = res * res * 3
        count = max(min_images, single_buffer_bytes // bytes_per_image)
        shape = (int(count), res, res, 3)
        dtype = np.dtype(np.uint8)
        actual_total_bytes = int(np.prod(shape)) * dtype.itemsize * 2
        return {
            "workload": workload,
            "shape": shape,
            "dtype": dtype,
            "dtype_str": dtype.str,
            "total_items": int(count),
            "image_resolution": res,
            "single_buffer_bytes": actual_total_bytes // 2,
            "total_buffer_bytes": actual_total_bytes,
            "actual_ram_gb": actual_total_bytes / (1024**3),
        }

    # Matrix analytics (float32)
    cols = int(matrix_cols)
    bytes_per_row = cols * 4  # float32 = 4 bytes
    rows = max(4096, single_buffer_bytes // bytes_per_row)
    shape = (int(rows), cols)
    dtype = np.dtype(np.float32)
    actual_total_bytes = int(np.prod(shape)) * dtype.itemsize * 2
    return {
        "workload": workload,
        "shape": shape,
        "dtype": dtype,
        "dtype_str": dtype.str,
        "total_items": int(rows),
        "matrix_cols": cols,
        "single_buffer_bytes": actual_total_bytes // 2,
        "total_buffer_bytes": actual_total_bytes,
        "actual_ram_gb": actual_total_bytes / (1024**3),
    }


class SharedMemoryEngine:
    """Manages raw RAM shared-memory buffers and executes parallel Pool workloads.

    Usage:
        with SharedMemoryEngine() as engine:
            engine.allocate(workload=WORKLOAD_IMAGE_BATCH, target_ram_gb=0.5)
            report = engine.run_parallel(num_workers=4)
    """

    def __init__(self) -> None:
        self._in_shm: shared_memory.SharedMemory | None = None
        self._out_shm: shared_memory.SharedMemory | None = None
        self._in_view: np.ndarray | None = None
        self._out_view: np.ndarray | None = None
        self.spec: dict[str, Any] | None = None
        self.workload: str | None = None
        self.allocated_at: float | None = None

    @property
    def is_allocated(self) -> bool:
        return self._in_shm is not None and self._out_shm is not None and self.spec is not None

    @property
    def input_array(self) -> np.ndarray | None:
        return self._in_view

    @property
    def output_array(self) -> np.ndarray | None:
        return self._out_view

    @property
    def total_buffer_bytes(self) -> int:
        if not self.is_allocated or self.spec is None:
            return 0
        return int(self.spec["total_buffer_bytes"])

    def __enter__(self) -> SharedMemoryEngine:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()

    def release(self) -> None:
        """Close and unlink both shared memory blocks safely."""
        self._in_view = None
        self._out_view = None
        for attr in ("_in_shm", "_out_shm"):
            shm: shared_memory.SharedMemory | None = getattr(self, attr)
            if shm is not None:
                try:
                    shm.close()
                except Exception:
                    pass
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
                except Exception:
                    pass
                setattr(self, attr, None)
        self.spec = None
        self.workload = None
        self.allocated_at = None

    def allocate(
        self,
        workload: str = WORKLOAD_IMAGE_BATCH,
        target_ram_gb: float = 0.5,
        image_resolution: int = 512,
        min_images: int = 500,
        matrix_cols: int = 1024,
        image_folder: str | Path | None = None,
        enforce_safe_limit: bool = True,
        progress_cb: Callable[[str, float], None] | None = None,
    ) -> dict[str, Any]:
        """Allocate input & output ``SharedMemory`` buffers and populate dataset in RAM.

        If ``image_folder`` is provided for ``WORKLOAD_IMAGE_BATCH``, real images on
        disk are decoded via Pillow and tiled/loaded into shared RAM up to the
        configured batch count so zero disk I/O happens during parallel execution.
        """
        self.release()

        safe_max = get_safe_max_allocatable_gb()
        effective_ram_gb = float(target_ram_gb)
        clamped = False
        if enforce_safe_limit and effective_ram_gb > safe_max:
            effective_ram_gb = safe_max
            clamped = True

        spec = compute_dataset_spec_for_ram(
            target_ram_gb=effective_ram_gb,
            workload=workload,
            image_resolution=image_resolution,
            min_images=min_images,
            matrix_cols=matrix_cols,
        )
        spec["requested_ram_gb"] = float(target_ram_gb)
        spec["clamped_to_safe_ram"] = clamped
        spec["safe_max_gb"] = safe_max

        nbytes = int(spec["single_buffer_bytes"])
        shape = spec["shape"]
        dtype = spec["dtype"]

        if progress_cb:
            progress_cb(f"Allocating {spec['actual_ram_gb']:.2f} GB in SharedMemory...", 0.15)

        try:
            self._in_shm = shared_memory.SharedMemory(create=True, size=nbytes)
            self._out_shm = shared_memory.SharedMemory(create=True, size=nbytes)
            self._in_view = np.ndarray(shape, dtype=dtype, buffer=self._in_shm.buf)
            self._out_view = np.ndarray(shape, dtype=dtype, buffer=self._out_shm.buf)
        except Exception:
            self.release()
            raise

        # Populate input buffer directly in RAM (pre-faulting physical pages so
        # subsequent timing measures pure compute + RAM bandwidth).
        t0 = time.perf_counter()
        if workload == WORKLOAD_IMAGE_BATCH:
            self._populate_images(shape, image_folder, progress_cb)
        else:
            self._populate_matrix(shape, progress_cb)

        # Touch output buffer pages cleanly
        self._out_view.fill(0)
        populate_sec = time.perf_counter() - t0

        spec["in_shm_name"] = self._in_shm.name
        spec["out_shm_name"] = self._out_shm.name
        spec["populate_sec"] = populate_sec
        self.spec = spec
        self.workload = workload
        self.allocated_at = time.time()

        if progress_cb:
            progress_cb(
                f"Ready: {spec['total_items']:,} items in {spec['actual_ram_gb']:.2f} GB Shared RAM "
                f"(loaded in {populate_sec:.2f}s)",
                1.0,
            )
        return spec

    def _populate_images(
        self,
        shape: tuple[int, ...],
        image_folder: str | Path | None,
        progress_cb: Callable[[str, float], None] | None,
    ) -> None:
        assert self._in_view is not None
        count, h, w, _ = shape
        loaded_templates: list[np.ndarray] = []

        if image_folder is not None:
            folder = Path(image_folder)
            if folder.exists():
                exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
                img_paths = sorted(
                    p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts
                )
                for p in img_paths[: min(len(img_paths), 64)]:
                    try:
                        with Image.open(p) as im:
                            arr = np.asarray(im.convert("RGB").resize((w, h)), dtype=np.uint8)
                            loaded_templates.append(arr)
                    except Exception:
                        continue

        if loaded_templates:
            n_tpl = len(loaded_templates)
            for idx in range(count):
                base = loaded_templates[idx % n_tpl]
                # Slight deterministic variation so every image in the 500+ batch is unique
                shift = np.uint8((idx * 7) % 29)
                self._in_view[idx] = np.bitwise_xor(base, shift)
                if progress_cb and idx % max(1, count // 10) == 0:
                    progress_cb(
                        f"Loading {idx + 1}/{count} images into shared RAM...",
                        0.2 + 0.75 * (idx / count),
                    )
            return

        # Fast procedural high-resolution textured RGB frames (visually rich for preview)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        yn = yy / max(1, h - 1)
        xn = xx / max(1, w - 1)
        base_templates: list[np.ndarray] = []
        n_bases = 16
        for k in range(n_bases):
            freq_x = 3.0 + (k % 5) * 1.5
            freq_y = 2.5 + ((k // 3) % 5) * 1.5
            r = (0.5 + 0.5 * np.sin(2 * np.pi * (freq_x * xn + 0.3 * k))) * 220 + 20
            g = (0.5 + 0.5 * np.cos(2 * np.pi * (freq_y * yn - 0.2 * k))) * 210 + 25
            b = (0.5 + 0.5 * np.sin(2 * np.pi * ((xn + yn) * (2.0 + 0.4 * k)))) * 230 + 15
            # Add sharp geometric checker/circle features so Sobel edge detection pops visually
            cx, cy = 0.25 + 0.5 * ((k * 37) % 100) / 100.0, 0.25 + 0.5 * ((k * 53) % 100) / 100.0
            dist = np.sqrt((xn - cx) ** 2 + (yn - cy) ** 2)
            ring = (dist > 0.14) & (dist < 0.19)
            r = np.where(ring, 250.0, r)
            g = np.where(ring, 240.0, g)
            b = np.where(ring, 60.0, b)
            frame = np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)
            base_templates.append(frame)

        for idx in range(count):
            tpl = base_templates[idx % n_bases]
            # Roll slightly per frame so each frame has distinct edge structure
            shift_x = (idx * 5) % w
            self._in_view[idx] = np.roll(tpl, shift_x, axis=1)
            if progress_cb and idx % max(1, count // 10) == 0:
                progress_cb(
                    f"Populating {idx + 1}/{count} high-res images in shared RAM...",
                    0.2 + 0.75 * (idx / count),
                )

    def _populate_matrix(
        self,
        shape: tuple[int, ...],
        progress_cb: Callable[[str, float], None] | None,
    ) -> None:
        assert self._in_view is not None
        rows, cols = shape
        rng = np.random.default_rng(42)
        chunk_rows = max(1024, rows // 10)
        for start in range(0, rows, chunk_rows):
            end = min(rows, start + chunk_rows)
            self._in_view[start:end] = rng.standard_normal(
                size=(end - start, cols), dtype=np.float32
            )
            if progress_cb:
                progress_cb(
                    f"Populating matrix rows {end:,}/{rows:,} in shared RAM...",
                    0.2 + 0.75 * (end / rows),
                )

    def run_parallel(
        self,
        num_workers: int,
        intensity: int = 2,
        chunks_per_worker: int = 2,
        use_map_async: bool = True,
        progress_cb: Callable[[str, float], None] | None = None,
    ) -> ExecutionReport:
        """Execute the loaded shared-memory workload across ``num_workers`` processes.

        Uses ``multiprocessing.Pool`` (``map_async`` or ``starmap``) to bypass Python's
        GIL and schedule contiguous in-memory chunks dynamically across worker cores.
        """
        if not self.is_allocated or self.spec is None or self._in_shm is None or self._out_shm is None:
            raise RuntimeError("Shared memory buffer is not allocated. Call allocate() first.")

        workers = max(1, int(num_workers))
        total_items = int(self.spec["total_items"])
        num_chunks = min(total_items, max(workers, workers * max(1, chunks_per_worker)))
        slices = partition_contiguous_chunks(total_items, num_chunks)

        tasks = [
            ChunkTask(
                in_shm_name=self._in_shm.name,
                out_shm_name=self._out_shm.name,
                shape=self.spec["shape"],
                dtype_str=self.spec["dtype_str"],
                start_idx=s,
                end_idx=e,
                workload=self.spec["workload"],
                intensity=intensity,
                worker_slot=idx,
            )
            for idx, (s, e) in enumerate(slices)
        ]

        # Measure exact pickled IPC metadata overhead sent to workers
        ipc_metadata_bytes = sum(len(pickle.dumps(t)) for t in tasks)
        peak_ram_gb = psutil.virtual_memory().used / (1024**3)

        if progress_cb:
            progress_cb(f"Launching Pool({workers} workers) over {len(tasks)} chunks...", 0.05)

        t_pool_start = time.perf_counter()
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=workers, initializer=_init_worker_env) as pool:
            # Warm spawned worker interpreters so Windows process-boot latency is
            # separated transparently from pure zero-copy parallel compute time.
            pool.map(_warmup_worker, range(workers))
            pool_init_sec = time.perf_counter() - t_pool_start

            t0 = time.perf_counter()
            if use_map_async:
                async_res = pool.map_async(_zero_copy_worker, tasks)
                while not async_res.ready():
                    peak_ram_gb = max(peak_ram_gb, psutil.virtual_memory().used / (1024**3))
                    time.sleep(0.02)
                chunk_results = async_res.get()
            else:
                chunk_results = pool.starmap(_zero_copy_worker, [(t,) for t in tasks])
            elapsed = time.perf_counter() - t0

        total_wall_sec = pool_init_sec + elapsed
        peak_ram_gb = max(peak_ram_gb, psutil.virtual_memory().used / (1024**3))

        total_bytes = int(self.spec["total_buffer_bytes"])
        throughput = total_items / elapsed if elapsed > 0 else 0.0
        bandwidth_gb_s = (total_bytes / (1024**3)) / elapsed if elapsed > 0 else 0.0
        zero_copy_ratio = max(0.0, (1.0 - ipc_metadata_bytes / max(1, total_bytes)) * 100.0)
        worker_pids = sorted({r.worker_pid for r in chunk_results})

        if progress_cb:
            progress_cb(
                f"Done on {workers} core(s) in {elapsed:.3f}s ({throughput:.1f} items/s, {bandwidth_gb_s:.2f} GB/s)",
                1.0,
            )

        return ExecutionReport(
            workload=self.spec["workload"],
            num_workers=workers,
            total_items=total_items,
            shape=self.spec["shape"],
            dtype_str=self.spec["dtype_str"],
            buffer_bytes_total=total_bytes,
            ipc_metadata_bytes=ipc_metadata_bytes,
            elapsed_sec=elapsed,
            throughput_items_per_sec=throughput,
            bandwidth_gb_per_sec=bandwidth_gb_s,
            worker_pids=worker_pids,
            chunk_results=chunk_results,
            peak_ram_gb=peak_ram_gb,
            zero_copy_ratio_pct=zero_copy_ratio,
            pool_init_sec=pool_init_sec,
            total_wall_sec=total_wall_sec,
        )

    def compare_zero_copy_vs_ipc(
        self,
        num_workers: int = 4,
        sample_items: int = 128,
        intensity: int = 1,
    ) -> dict[str, Any]:
        """Run a controlled head-to-head comparison: Zero-Copy SharedMemory vs. Pickled IPC.

        Uses a bounded slice of the already-allocated buffer so the comparison finishes
        in a few seconds while clearly demonstrating IPC serialization overhead.
        """
        if not self.is_allocated or self.spec is None or self._in_view is None or self._in_shm is None or self._out_shm is None:
            raise RuntimeError("Allocate a shared buffer before running the IPC comparison.")

        total_items = int(self.spec["total_items"])
        n = min(total_items, max(num_workers * 4, int(sample_items)))
        slices = partition_contiguous_chunks(n, max(1, num_workers))
        workload = self.spec["workload"]

        # 1. Zero-Copy SharedMemory run
        tasks = [
            ChunkTask(
                in_shm_name=self._in_shm.name,
                out_shm_name=self._out_shm.name,
                shape=self.spec["shape"],
                dtype_str=self.spec["dtype_str"],
                start_idx=s,
                end_idx=e,
                workload=workload,
                intensity=intensity,
                worker_slot=idx,
            )
            for idx, (s, e) in enumerate(slices)
        ]
        zc_ipc_bytes = sum(len(pickle.dumps(t)) for t in tasks)

        ctx = mp.get_context("spawn")
        w_count = max(1, num_workers)
        with ctx.Pool(processes=w_count, initializer=_init_worker_env) as pool:
            # Pre-warm worker interpreters so neither Zero-Copy nor Pickled IPC
            # is penalized by one-time Windows process-spawn startup latency.
            pool.map(_warmup_worker, range(w_count))

            t0 = time.perf_counter()
            pool.map_async(_zero_copy_worker, tasks).get()
            zc_time = time.perf_counter() - t0

            # 2. Traditional IPC-copy run (pickles input array chunks in and output chunks back)
            sub_chunks = [np.array(self._in_view[s:e], copy=True) for s, e in slices]
            ipc_payload_bytes = sum(c.nbytes * 2 for c in sub_chunks)
            t1 = time.perf_counter()
            pool.starmap(_ipc_copy_worker, [(c, workload, intensity) for c in sub_chunks])
            ipc_time = time.perf_counter() - t1

        return {
            "num_workers": max(1, num_workers),
            "sample_items": n,
            "workload": workload,
            "zero_copy_sec": zc_time,
            "ipc_copy_sec": ipc_time,
            "speedup_over_ipc": (ipc_time / zc_time) if zc_time > 0 else 1.0,
            "zero_copy_ipc_bytes": zc_ipc_bytes,
            "traditional_ipc_bytes": ipc_payload_bytes,
            "ipc_reduction_factor": (ipc_payload_bytes / max(1, zc_ipc_bytes)),
        }

    def get_preview_image_pair(self, index: int = 0) -> tuple[Image.Image, Image.Image] | None:
        """Return ``(before_pil, after_pil)`` for image workloads directly from RAM."""
        if (
            not self.is_allocated
            or self.workload != WORKLOAD_IMAGE_BATCH
            or self._in_view is None
            or self._out_view is None
        ):
            return None
        idx = max(0, min(int(index), self._in_view.shape[0] - 1))
        before = Image.fromarray(self._in_view[idx], mode="RGB")
        after = Image.fromarray(self._out_view[idx], mode="RGB")
        return before, after
