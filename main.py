"""Main Entry Point for ZeroCopy RAM Parallel Processing Studio.

Supports:
  1. Desktop GUI mode (default):
         python main.py
  2. Automated headless CLI benchmark mode:
         python main.py --cli-bench --workload image_batch --ram-gb 0.5 --cores 1 2 4 8
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-Copy In-Memory Parallel Processing Desktop Application"
    )
    parser.add_argument(
        "--cli-bench",
        action="store_true",
        help="Run headless automated speedup benchmark instead of launching GUI.",
    )
    parser.add_argument(
        "--workload",
        choices=["image_batch", "matrix_analytics"],
        default="image_batch",
        help="Workload type for CLI benchmark mode.",
    )
    parser.add_argument(
        "--ram-gb",
        type=float,
        default=0.5,
        help="Target shared RAM allocation in GB (input + output buffers).",
    )
    parser.add_argument(
        "--intensity",
        type=int,
        default=2,
        help="CPU compute passes per item.",
    )
    parser.add_argument(
        "--cores",
        type=int,
        nargs="+",
        default=None,
        help="Core counts to sweep (e.g. --cores 1 2 4 8).",
    )
    parser.add_argument(
        "--out",
        default="benchmarks",
        help="Output folder for exported JSON/CSV/PNG benchmark artifacts.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    # Essential on Windows ('spawn' start method) & PyInstaller EXEs so worker
    # processes never re-launch the GUI window.
    mp.freeze_support()
    args = parse_args(argv if argv is not None else sys.argv[1:])

    if args.cli_bench:
        from benchmark import run_cli_benchmark

        run_cli_benchmark(
            workload=args.workload,
            ram_gb=args.ram_gb,
            intensity=args.intensity,
            core_counts=args.cores,
            output_dir=args.out,
        )
        return 0

    from PyQt6.QtWidgets import QApplication
    from gui import ZeroCopyDashboardWindow

    app = QApplication(sys.argv)
    app.setApplicationName("ZeroCopy RAM Processor")
    win = ZeroCopyDashboardWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
