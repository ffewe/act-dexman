"""Plot a right-arm 6-axis force CSV recorded by --force-log.

Example::

    python3 plot_force_curve.py
    python3 plot_force_curve.py /home/kira/act-dexman/force_curve.csv \\
        --output /home/kira/act-dexman/force_curve.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FORCE_COLUMNS = (
    ("fx_n", "Fx"),
    ("fy_n", "Fy"),
    ("fz_n", "Fz"),
)
TORQUE_COLUMNS = (
    ("mx_nm", "Mx"),
    ("my_nm", "My"),
    ("mz_nm", "Mz"),
)


def parse_args() -> argparse.Namespace:
    repo_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv",
        nargs="?",
        default=str(repo_dir / "force_curve.csv"),
        help="force CSV from --force-log (default: force_curve.csv next to this script)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="PNG path (default: the CSV path with a .png suffix)",
    )
    return parser.parse_args()


def load_force_csv(path: Path) -> np.ndarray:
    data = np.genfromtxt(path, delimiter=",", names=True)
    if data.size == 0:
        raise ValueError(f"force CSV has no samples: {path}")
    required = ("timestamp_s",) + tuple(name for name, _ in FORCE_COLUMNS + TORQUE_COLUMNS)
    missing = [name for name in required if name not in data.dtype.names]
    if missing:
        raise ValueError(f"force CSV is missing columns {missing}: {path}")
    if data.shape == ():
        data = np.array([data], dtype=data.dtype)
    return data


def plot_force_curve(data: np.ndarray, source: Path, output: Path) -> None:
    time_s = np.asarray(data["timestamp_s"], dtype=np.float64)
    figure, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    for column, label in FORCE_COLUMNS:
        axes[0].plot(time_s, np.asarray(data[column], dtype=np.float64), label=label, linewidth=1.0)
    for column, label in TORQUE_COLUMNS:
        axes[1].plot(time_s, np.asarray(data[column], dtype=np.float64), label=label, linewidth=1.0)
    axes[0].set_ylabel("Force (N)")
    axes[1].set_ylabel("Torque (N·m)")
    axes[1].set_xlabel("Time (s)")
    duration = float(time_s[-1] - time_s[0]) if time_s.size else 0.0
    figure.suptitle(f"{source.name}  ({time_s.size} samples, {duration:.2f} s)")
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend(loc="upper right", ncol=3)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    csv_path = Path(args.csv).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"force CSV not found: {csv_path}")
    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else csv_path.with_suffix(".png")
    )
    data = load_force_csv(csv_path)
    plot_force_curve(data, csv_path, output)
    print(f"[Force-plot] Wrote {output}")


if __name__ == "__main__":
    main()
