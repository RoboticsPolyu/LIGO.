#!/usr/bin/env python3
"""Plot local/ECEF trajectories and velocities from LIGO state_estimate.csv."""

import argparse
import csv
import io
from pathlib import Path
from typing import Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np


SCRIPT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = SCRIPT_ROOT / "Log" / "state_estimate.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot the timestamped local/ECEF position and velocity written by "
            "ligo_mapping. ECEF rows are restricted to ecef_valid=1."
        )
    )
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"state CSV path (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="save the combined figure to this file (for example plots/state.png)",
    )
    parser.add_argument(
        "--absolute-ecef",
        action="store_true",
        help="plot absolute ECEF coordinates instead of offsets from the first valid point",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="do not open an interactive plot window (normally used with --output)",
    )
    parser.add_argument("--dpi", type=int, default=160, help="saved image DPI (default: 160)")
    return parser.parse_args()


def require_columns(names: Iterable[str], required: Iterable[str]) -> None:
    available = set(names or ())
    missing = [name for name in required if name not in available]
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing))


def load_state_csv(path: Path) -> np.ndarray:
    """Load a logger snapshot while safely ignoring incomplete CSV rows.

    The mapping process may still be appending to the file when this tool is
    launched. In that case the last visible line can contain fewer fields than
    the header. Filtering rows before passing them to NumPy avoids rejecting an
    otherwise valid log and also handles isolated malformed lines explicitly.
    """
    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        try:
            header = next(reader)
        except StopIteration as error:
            raise ValueError(f"state CSV is empty: {path}") from error

        expected_columns = len(header)
        valid_rows = []
        skipped_lines = []
        for line_number, row in enumerate(reader, start=2):
            if not row or all(not field.strip() for field in row):
                continue
            if len(row) != expected_columns:
                skipped_lines.append((line_number, len(row)))
                continue
            valid_rows.append(row)

    if not valid_rows:
        raise ValueError(f"state CSV contains no complete data rows: {path}")
    if skipped_lines:
        details = ", ".join(
            f"{line} ({count} columns)" for line, count in skipped_lines[:8]
        )
        remainder = len(skipped_lines) - 8
        if remainder > 0:
            details += f", and {remainder} more"
        print(
            f"Warning: skipped {len(skipped_lines)} malformed/incomplete CSV "
            f"row(s); expected {expected_columns} columns: {details}"
        )

    snapshot = io.StringIO()
    writer = csv.writer(snapshot, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(valid_rows)
    snapshot.seek(0)
    return np.genfromtxt(
        snapshot, delimiter=",", names=True, dtype=None, encoding=None
    )


def xyz(data: np.ndarray, prefix: str, suffix: str) -> np.ndarray:
    return np.column_stack(
        [data[f"{prefix}_{axis}_{suffix}"] for axis in ("x", "y", "z")]
    )


def set_equal_3d_axes(axis: plt.Axes, points: np.ndarray) -> None:
    """Apply one scale to all 3D axes so geometry is not visually distorted."""
    if len(points) == 0:
        return
    minimum = np.nanmin(points, axis=0)
    maximum = np.nanmax(points, axis=0)
    center = 0.5 * (minimum + maximum)
    half_span = max(0.5 * np.max(maximum - minimum), 0.5)
    axis.set_xlim(center[0] - half_span, center[0] + half_span)
    axis.set_ylim(center[1] - half_span, center[1] + half_span)
    axis.set_zlim(center[2] - half_span, center[2] + half_span)


def plot_trajectory(
    axis: plt.Axes,
    points: np.ndarray,
    title: str,
    labels: Tuple[str, str, str],
) -> None:
    axis.plot(points[:, 0], points[:, 1], points[:, 2], color="tab:blue", linewidth=1.2)
    axis.scatter(*points[0], color="tab:green", s=42, label="start", depthshade=False)
    axis.scatter(*points[-1], color="tab:red", s=42, label="end", depthshade=False)
    axis.set_title(title)
    axis.set_xlabel(labels[0])
    axis.set_ylabel(labels[1])
    axis.set_zlabel(labels[2])
    axis.legend(loc="best")
    set_equal_3d_axes(axis, points)


def plot_velocity(
    axis: plt.Axes, elapsed: np.ndarray, velocity: np.ndarray, title: str
) -> None:
    for index, (label, color) in enumerate(
        (("x", "tab:red"), ("y", "tab:green"), ("z", "tab:blue"))
    ):
        axis.plot(elapsed, velocity[:, index], label=f"v{label}", color=color, linewidth=1.0)
    axis.plot(
        elapsed,
        np.linalg.norm(velocity, axis=1),
        label="speed",
        color="black",
        linewidth=1.3,
    )
    axis.set_title(title)
    axis.set_xlabel("elapsed LiDAR time [s]")
    axis.set_ylabel("velocity [m/s]")
    axis.grid(True, alpha=0.3)
    axis.legend(loc="best", ncol=2)


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(f"state CSV does not exist: {args.input}")

    data = load_state_csv(args.input)
    data = np.atleast_1d(data)
    if data.size == 0:
        raise ValueError(f"state CSV contains no data rows: {args.input}")

    required = (
        "timestamp_lidar_s",
        "ecef_valid",
        "local_pos_x_m", "local_pos_y_m", "local_pos_z_m",
        "ecef_pos_x_m", "ecef_pos_y_m", "ecef_pos_z_m",
        "local_vel_x_mps", "local_vel_y_mps", "local_vel_z_mps",
        "ecef_vel_x_mps", "ecef_vel_y_mps", "ecef_vel_z_mps",
    )
    require_columns(data.dtype.names, required)

    timestamp = np.asarray(data["timestamp_lidar_s"], dtype=float)
    local_position = xyz(data, "local_pos", "m")
    local_velocity = xyz(data, "local_vel", "mps")
    local_mask = np.isfinite(timestamp) & np.all(np.isfinite(local_position), axis=1)
    if not np.any(local_mask):
        raise ValueError("CSV contains no finite local trajectory samples")

    timestamp_local = timestamp[local_mask]
    local_position = local_position[local_mask]
    local_velocity = local_velocity[local_mask]
    elapsed_local = timestamp_local - timestamp_local[0]

    ecef_position_all = xyz(data, "ecef_pos", "m")
    ecef_velocity_all = xyz(data, "ecef_vel", "mps")
    ecef_mask = (
        (np.asarray(data["ecef_valid"], dtype=int) == 1)
        & np.isfinite(timestamp)
        & np.all(np.isfinite(ecef_position_all), axis=1)
    )

    figure = plt.figure(figsize=(15, 11), constrained_layout=True)
    local_trajectory_axis = figure.add_subplot(2, 2, 1, projection="3d")
    ecef_trajectory_axis = figure.add_subplot(2, 2, 2, projection="3d")
    local_velocity_axis = figure.add_subplot(2, 2, 3)
    ecef_velocity_axis = figure.add_subplot(2, 2, 4)

    plot_trajectory(
        local_trajectory_axis,
        local_position,
        "Local-frame trajectory",
        ("local x [m]", "local y [m]", "local z [m]"),
    )
    plot_velocity(local_velocity_axis, elapsed_local, local_velocity, "Local-frame velocity")

    if np.any(ecef_mask):
        ecef_position = ecef_position_all[ecef_mask]
        ecef_velocity = ecef_velocity_all[ecef_mask]
        timestamp_ecef = timestamp[ecef_mask]
        ecef_anchor = ecef_position[0].copy()
        plotted_ecef = ecef_position if args.absolute_ecef else ecef_position - ecef_anchor
        title = "ECEF trajectory (absolute)" if args.absolute_ecef else (
            "ECEF trajectory relative to first valid point\n"
            f"anchor = [{ecef_anchor[0]:.3f}, {ecef_anchor[1]:.3f}, {ecef_anchor[2]:.3f}] m"
        )
        prefix = "ECEF" if args.absolute_ecef else "delta ECEF"
        plot_trajectory(
            ecef_trajectory_axis,
            plotted_ecef,
            title,
            (f"{prefix} x [m]", f"{prefix} y [m]", f"{prefix} z [m]"),
        )
        plot_velocity(
            ecef_velocity_axis,
            timestamp_ecef - timestamp_ecef[0],
            ecef_velocity,
            "ECEF-frame velocity",
        )
    else:
        ecef_trajectory_axis.set_title("ECEF trajectory unavailable")
        ecef_trajectory_axis.text2D(
            0.5, 0.5, "No rows have ecef_valid=1", ha="center", va="center",
            transform=ecef_trajectory_axis.transAxes,
        )
        ecef_velocity_axis.set_title("ECEF-frame velocity unavailable")
        ecef_velocity_axis.text(
            0.5, 0.5, "No rows have ecef_valid=1", ha="center", va="center",
            transform=ecef_velocity_axis.transAxes,
        )

    figure.suptitle(f"LIGO state trajectory and velocity — {args.input.name}", fontsize=14)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.output, dpi=args.dpi)
        print(f"Saved plot: {args.output}")
    if not args.no_show:
        plt.show()
    else:
        plt.close(figure)


if __name__ == "__main__":
    main()
