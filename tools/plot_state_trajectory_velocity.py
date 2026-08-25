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
        help=("output filename base; saves plots with _3d_trajectories, "
              "_2d_trajectories, _velocities, _alignment, and (when GT is "
              "provided) _errors suffixes"),
    )
    parser.add_argument(
        "--absolute-ecef",
        action="store_true",
        help="plot absolute ECEF instead of transforming ECEF trajectories to local",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        help="Inertial Explorer ground-truth report to overlay on ECEF trajectories",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="do not open an interactive plot window (normally used with --output)",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="first CSV data-row index to plot, inclusive (default: 0)",
    )
    parser.add_argument(
        "--end-index",
        type=int,
        help="last CSV data-row index boundary, exclusive (default: end of file)",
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


def load_inertial_explorer_gt(
    path: Path, start_time: float, end_time: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Stream ECEF samples within the estimator interval from a large IE report."""
    timestamps = []
    positions = []
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            fields = line.split()
            if len(fields) < 9:
                continue
            try:
                timestamp = float(fields[0])
            except ValueError:
                continue
            if timestamp < start_time:
                continue
            if timestamp > end_time:
                # Numeric records are chronological; avoid scanning the 245 MB
                # report after the requested interval has ended.
                if timestamps:
                    break
                continue
            try:
                position = [float(fields[index]) for index in (6, 7, 8)]
            except ValueError:
                continue
            timestamps.append(timestamp)
            positions.append(position)
    if not timestamps:
        raise ValueError(
            f"ground truth has no samples in [{start_time:.3f}, {end_time:.3f}]: {path}"
        )
    return np.asarray(timestamps), np.asarray(positions)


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
    reference: np.ndarray = None,
) -> None:
    axis.plot(points[:, 0], points[:, 1], points[:, 2], color="tab:blue", linewidth=1.2,
              label="algorithm estimate")
    if reference is not None:
        axis.plot(reference[:, 0], reference[:, 1], reference[:, 2], color="tab:orange",
                  linewidth=1.2, label="ground truth")
    axis.scatter(*points[0], color="tab:green", s=42, label="start", depthshade=False)
    axis.scatter(*points[-1], color="tab:red", s=42, label="end", depthshade=False)
    axis.set_title(title)
    axis.set_xlabel(labels[0])
    axis.set_ylabel(labels[1])
    axis.set_zlabel(labels[2])
    axis.legend(loc="best")
    plotted_points = np.vstack((points, reference)) if reference is not None else points
    set_equal_3d_axes(axis, plotted_points)


def plot_trajectory_2d(
    axis: plt.Axes,
    points: np.ndarray,
    title: str,
    labels: Tuple[str, str],
    reference: np.ndarray = None,
    use_x_as_horizontal: bool = True,  # New parameter
) -> None:
    """Plot trajectory with selectable horizontal axis.

    Args:
        use_x_as_horizontal: If True, x is horizontal; if False, y is horizontal
    """
    # Select indices based on parameter
    h_idx = 0 if use_x_as_horizontal else 1  # horizontal axis index
    v_idx = 1 if use_x_as_horizontal else 0  # vertical axis index

    # Plot using selected indices
    axis.plot(points[:, h_idx], points[:, v_idx], color="tab:blue", linewidth=1.2,
            marker='o', markersize=2,  # Add circular markers
            label="algorithm estimate")
    if reference is not None:
        axis.plot(reference[:, h_idx], reference[:, v_idx], color="tab:orange",
                linewidth=1.2, marker='o', markersize=2,
                label="ground truth")
    
    axis.scatter(points[0, h_idx], points[0, v_idx], color="tab:green",
                 s=42, label="start", zorder=3)
    axis.scatter(points[-1, h_idx], points[-1, v_idx], color="tab:red",
                 s=42, label="end", zorder=3)

    # Set labels based on selection
    if use_x_as_horizontal:
        axis.set_xlabel(labels[0])  # x label
        axis.set_ylabel(labels[1])  # y label
    else:
        axis.set_xlabel(labels[1])  # y as horizontal
        axis.set_ylabel(labels[0])  # x as vertical

    axis.set_title(title)
    axis.set_aspect("equal", adjustable="datalim")
    axis.grid(True, alpha=0.3)
    axis.legend(loc="best")


def overlay_rtk_pvt_trajectory(
    axis_3d: plt.Axes,
    axis_2d: plt.Axes,
    points: np.ndarray,
) -> None:
    """Overlay receiver PVT ECEF positions expressed in the selected frame."""
    if len(points) == 0:
        return
    axis_3d.plot(
        points[:, 0], points[:, 1], points[:, 2], color="tab:purple",
        linewidth=1.2, label="RTK-PVT from ECEF",
    )
    axis_3d.scatter(*points[0], color="mediumorchid", marker="^", s=38,
                    label="RTK-PVT start", depthshade=False)
    axis_3d.scatter(*points[-1], color="indigo", marker="^", s=38,
                    label="RTK-PVT end", depthshade=False)
    axis_3d.legend(loc="best")

    axis_2d.plot(
        points[:, 0], points[:, 1], color="tab:purple", linewidth=1.2,
        marker="o", markersize=2, label="RTK-PVT from ECEF",
    )
    axis_2d.scatter(points[0, 0], points[0, 1], color="mediumorchid",
                    marker="^", s=38, label="RTK-PVT start", zorder=3)
    axis_2d.scatter(points[-1, 0], points[-1, 1], color="indigo",
                    marker="^", s=38, label="RTK-PVT end", zorder=3)
    axis_2d.legend(loc="best")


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


def plot_components(
    axis: plt.Axes,
    elapsed: np.ndarray,
    values: np.ndarray,
    labels: Tuple[str, ...],
    title: str,
    ylabel: str,
) -> None:
    for index, label in enumerate(labels):
        axis.plot(elapsed, values[:, index], label=label, linewidth=1.0)
    axis.set_title(title)
    axis.set_xlabel("elapsed LiDAR time [s]")
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.3)
    axis.legend(loc="best", ncol=2)


def plot_position_errors(
    component_axis: plt.Axes,
    norm_axis: plt.Axes,
    elapsed: np.ndarray,
    error: np.ndarray,
) -> None:
    """Plot synchronized estimate-minus-GT position errors and their norms."""
    for index, (label, color) in enumerate(
        (("x", "tab:red"), ("y", "tab:green"), ("z", "tab:blue"))
    ):
        component_axis.plot(
            elapsed, error[:, index], label=f"e{label}", color=color,
            linewidth=1.0,
        )
    component_axis.axhline(0.0, color="black", linewidth=0.7, alpha=0.6)
    component_axis.set_title("Position error components (estimate − GT)")
    component_axis.set_xlabel("elapsed GNSS time [s]")
    component_axis.set_ylabel("error [m]")
    component_axis.grid(True, alpha=0.3)
    component_axis.legend(loc="best", ncol=3)

    horizontal_error = np.linalg.norm(error[:, :2], axis=1)
    error_3d = np.linalg.norm(error, axis=1)
    norm_axis.plot(elapsed, horizontal_error, label="horizontal", linewidth=1.0)
    norm_axis.plot(elapsed, np.abs(error[:, 2]), label="vertical", linewidth=1.0)
    norm_axis.plot(elapsed, error_3d, label="3D", color="black", linewidth=1.3)
    norm_axis.set_title("Position error magnitude")
    norm_axis.set_xlabel("elapsed GNSS time [s]")
    norm_axis.set_ylabel("error [m]")
    norm_axis.grid(True, alpha=0.3)
    norm_axis.legend(loc="best")


def quaternion_to_euler_degrees(quaternion: np.ndarray) -> np.ndarray:
    """Convert w-x-y-z quaternions to ZYX roll, pitch, yaw in degrees."""
    norm = np.linalg.norm(quaternion, axis=1)
    normalized = quaternion / norm[:, None]
    w, x, y, z = normalized.T
    roll = np.arctan2(2.0 * (w * x + y * z),
                      1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y),
                     1.0 - 2.0 * (y * y + z * z))
    return np.rad2deg(np.column_stack((roll, pitch, yaw)))


def quaternion_to_rotation_matrix(quaternion: np.ndarray) -> np.ndarray:
    """Return the local-to-ECEF rotation for one w-x-y-z quaternion."""
    quaternion = np.asarray(quaternion, dtype=float)
    quaternion /= np.linalg.norm(quaternion)
    w, x, y, z = quaternion
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),
         2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z),
         2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w),
         1.0 - 2.0 * (x * x + y * y)],
    ])


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(f"state CSV does not exist: {args.input}")

    data = load_state_csv(args.input)
    data = np.atleast_1d(data)
    if data.size == 0:
        raise ValueError(f"state CSV contains no data rows: {args.input}")

    if args.start_index < 0:
        raise ValueError("--start-index must be non-negative")
    if args.end_index is not None and args.end_index < 0:
        raise ValueError("--end-index must be non-negative")
    if args.start_index >= data.size:
        raise ValueError(
            f"--start-index {args.start_index} is outside the CSV data range "
            f"[0, {data.size})"
        )
    end_index = data.size if args.end_index is None else min(args.end_index, data.size)
    if end_index <= args.start_index:
        raise ValueError(
            f"empty index range [{args.start_index}, {end_index}); "
            "--end-index must be greater than --start-index"
        )
    original_size = data.size
    data = data[args.start_index:end_index]
    print(
        f"Plotting CSV data-row indices [{args.start_index}, {end_index}) "
        f"({data.size} of {original_size} rows)"
    )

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

    trajectory_3d_figure = plt.figure(figsize=(15, 7), constrained_layout=True)
    local_trajectory_axis = trajectory_3d_figure.add_subplot(1, 2, 1, projection="3d")
    ecef_trajectory_axis = trajectory_3d_figure.add_subplot(1, 2, 2, projection="3d")

    trajectory_2d_figure, (local_trajectory_2d_axis, ecef_trajectory_2d_axis) = (
        plt.subplots(1, 2, figsize=(15, 7), constrained_layout=True)
    )
    velocity_figure, (local_velocity_axis, ecef_velocity_axis) = plt.subplots(
        1, 2, figsize=(15, 7), constrained_layout=True
    )
    alignment_figure, (anchor_axis, alignment_axis) = plt.subplots(
        1, 2, figsize=(15, 7), constrained_layout=True
    )
    error_figure = None

    plot_trajectory(
        local_trajectory_axis,
        local_position,
        "Local-frame trajectory",
        ("local x [m]", "local y [m]", "local z [m]"),
    )
    plot_trajectory_2d(
        local_trajectory_2d_axis,
        local_position,
        "Local-frame trajectory (x-y)",
        ("local x [m]", "local y [m]"),
        reference=None,
        use_x_as_horizontal=False,
    )
    plot_velocity(local_velocity_axis, elapsed_local, local_velocity, "Local-frame velocity")

    if np.any(ecef_mask):
        ecef_position = ecef_position_all[ecef_mask]
        ecef_velocity = ecef_velocity_all[ecef_mask]
        timestamp_ecef = timestamp[ecef_mask]
        available_columns = set(data.dtype.names or ())
        anchor_columns = tuple(f"anchor_e0_{axis}_m" for axis in "xyz")
        alignment_columns = tuple(
            f"alignment_p0_q_{component}" for component in ("w", "x", "y", "z")
        )
        require_columns(available_columns, anchor_columns + alignment_columns)
        anchor_all = np.column_stack([data[name] for name in anchor_columns]).astype(float)
        alignment_all = np.column_stack(
            [data[name] for name in alignment_columns]
        ).astype(float)
        transform_mask = (
            ecef_mask
            & np.all(np.isfinite(anchor_all), axis=1)
            & np.all(np.isfinite(alignment_all), axis=1)
        )
        if not np.any(transform_mask):
            raise ValueError("CSV has no finite E(0)/P(0) alignment samples")

        # E(0) and P(0) estimate one persistent map-to-ECEF transform but are
        # refined over time. Use the final estimate for every point so the
        # plotted local frame is fixed and estimate/GT errors are not absorbed
        # by a different transform at each epoch.
        final_transform_index = np.flatnonzero(transform_mask)[-1]
        ecef_anchor = anchor_all[final_transform_index]
        ecef_from_local = quaternion_to_rotation_matrix(
            alignment_all[final_transform_index]
        )
        estimate_local_from_ecef = (ecef_position - ecef_anchor) @ ecef_from_local
        local_velocity_from_ecef = ecef_velocity @ ecef_from_local

        plotted_ecef = ecef_position if args.absolute_ecef else estimate_local_from_ecef
        plotted_gt = None
        plotted_rtk_pvt = None
        pvt_columns = (
            "rtk_pvt_valid", "rtk_pvt_timestamp_gpst_s",
            "rtk_pvt_ecef_x_m", "rtk_pvt_ecef_y_m", "rtk_pvt_ecef_z_m",
        )
        if set(pvt_columns).issubset(available_columns):
            pvt_timestamp_all = np.asarray(
                data["rtk_pvt_timestamp_gpst_s"], dtype=float
            )
            pvt_ecef_all = np.column_stack([
                data[f"rtk_pvt_ecef_{axis}_m"] for axis in "xyz"
            ]).astype(float)
            pvt_mask = (
                (np.asarray(data["rtk_pvt_valid"], dtype=int) == 1)
                & np.isfinite(pvt_timestamp_all)
                & np.all(np.isfinite(pvt_ecef_all), axis=1)
            )
            if np.any(pvt_mask):
                pvt_timestamp = pvt_timestamp_all[pvt_mask]
                pvt_ecef = pvt_ecef_all[pvt_mask]
                # State rows may repeat the most recent PVT measurement.
                # Retain one point per receiver epoch for a clean trajectory.
                _, unique_indices = np.unique(pvt_timestamp, return_index=True)
                pvt_ecef = pvt_ecef[np.sort(unique_indices)]
                plotted_rtk_pvt = (
                    pvt_ecef if args.absolute_ecef else
                    (pvt_ecef - ecef_anchor) @ ecef_from_local
                )
        if args.ground_truth:
            if not args.ground_truth.is_file():
                raise FileNotFoundError(f"ground-truth file does not exist: {args.ground_truth}")
            gt_timestamp, gt_position = load_inertial_explorer_gt(
                args.ground_truth, timestamp_ecef[0], timestamp_ecef[-1]
            )
            # Compare synchronized points: interpolate the dense IE truth onto
            # the estimator timestamps before applying the same rigid transform.
            matched_gt_ecef = np.column_stack([
                np.interp(timestamp_ecef, gt_timestamp, gt_position[:, component])
                for component in range(3)
            ])
            plotted_gt = (matched_gt_ecef if args.absolute_ecef else
                          (matched_gt_ecef - ecef_anchor) @ ecef_from_local)
            # A rigid rotation does not change the error norm. Express the
            # components in the same frame selected for trajectory plotting.
            position_error = plotted_ecef - plotted_gt
            error_figure, (error_component_axis, error_norm_axis) = plt.subplots(
                2, 1, figsize=(13, 9), constrained_layout=True, sharex=True
            )
            plot_position_errors(
                error_component_axis,
                error_norm_axis,
                timestamp_ecef - timestamp_ecef[0],
                position_error,
            )
            horizontal_error = np.linalg.norm(position_error[:, :2], axis=1)
            error_3d = np.linalg.norm(position_error, axis=1)
            print(
                "Position error statistics [m]: "
                f"RMSE xyz=({np.sqrt(np.mean(position_error[:, 0] ** 2)):.3f}, "
                f"{np.sqrt(np.mean(position_error[:, 1] ** 2)):.3f}, "
                f"{np.sqrt(np.mean(position_error[:, 2] ** 2)):.3f}), "
                f"horizontal={np.sqrt(np.mean(horizontal_error ** 2)):.3f}, "
                f"3D={np.sqrt(np.mean(error_3d ** 2)):.3f}, "
                f"3D max={np.max(error_3d):.3f}"
            )
        comparison_names = []
        if plotted_gt is not None:
            comparison_names.append("ground truth")
        if plotted_rtk_pvt is not None:
            comparison_names.append("RTK-PVT")
        comparison = (
            " and " + " + ".join(comparison_names) if comparison_names else ""
        )
        title = "ECEF trajectory (absolute)" if args.absolute_ecef else (
            f"ECEF estimate{comparison} expressed in the local frame\n"
            f"using final E(0) = [{ecef_anchor[0]:.3f}, "
            f"{ecef_anchor[1]:.3f}, {ecef_anchor[2]:.3f}] m"
        )
        prefix = "ECEF" if args.absolute_ecef else "local"
        plot_trajectory(
            ecef_trajectory_axis,
            plotted_ecef,
            title,
            (f"{prefix} x [m]", f"{prefix} y [m]", f"{prefix} z [m]"),
            plotted_gt,
        )
        plot_trajectory_2d(
            ecef_trajectory_2d_axis,
            plotted_ecef,
            f"{prefix} trajectory from ECEF (x-y)",
            (f"{prefix} x [m]", f"{prefix} y [m]"),
            plotted_gt,
        )
        if plotted_rtk_pvt is not None:
            overlay_rtk_pvt_trajectory(
                ecef_trajectory_axis, ecef_trajectory_2d_axis,
                plotted_rtk_pvt,
            )
            set_equal_3d_axes(
                ecef_trajectory_axis,
                np.vstack((plotted_ecef, plotted_rtk_pvt)),
            )
        plot_velocity(
            ecef_velocity_axis,
            timestamp_ecef - timestamp_ecef[0],
            ecef_velocity if args.absolute_ecef else local_velocity_from_ecef,
            "ECEF-frame velocity" if args.absolute_ecef else
            "ECEF velocity expressed in local frame",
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
        ecef_trajectory_2d_axis.set_title("ECEF trajectory (x-y) unavailable")
        ecef_trajectory_2d_axis.text(
            0.5, 0.5, "No rows have ecef_valid=1", ha="center", va="center",
            transform=ecef_trajectory_2d_axis.transAxes,
        )

    anchor_columns = tuple(f"anchor_e0_{axis}_m" for axis in "xyz")
    alignment_columns = tuple(
        f"alignment_p0_q_{component}" for component in ("w", "x", "y", "z")
    )
    available_columns = set(data.dtype.names or ())
    if set(anchor_columns + alignment_columns).issubset(available_columns):
        anchor = np.column_stack([data[name] for name in anchor_columns]).astype(float)
        alignment = np.column_stack(
            [data[name] for name in alignment_columns]
        ).astype(float)
        alignment_mask = (
            np.isfinite(timestamp)
            & np.all(np.isfinite(anchor), axis=1)
            & np.all(np.isfinite(alignment), axis=1)
        )
        if np.any(alignment_mask):
            alignment_time = timestamp[alignment_mask]
            elapsed_alignment = alignment_time - alignment_time[0]
            alignment_euler = quaternion_to_euler_degrees(
                alignment[alignment_mask]
            )
            plot_components(
                anchor_axis, elapsed_alignment, anchor[alignment_mask] - anchor[alignment_mask][0],
                ("x", "y", "z"), "E(0) ECEF anchor", "ECEF position [m]",
            )
            plot_components(
                alignment_axis, elapsed_alignment, alignment_euler,
                ("roll", "pitch", "yaw"),
                "P(0) local-to-ECEF alignment (ZYX Euler)", "angle [deg]",
            )
        else:
            for axis, title in ((anchor_axis, "E(0) unavailable"),
                                (alignment_axis, "P(0) unavailable")):
                axis.set_title(title)
                axis.text(0.5, 0.5, "No finite alignment samples", ha="center",
                          va="center", transform=axis.transAxes)
    else:
        for axis, title in ((anchor_axis, "E(0) unavailable"),
                            (alignment_axis, "P(0) unavailable")):
            axis.set_title(title)
            axis.text(0.5, 0.5, "Not recorded in this CSV", ha="center",
                      va="center", transform=axis.transAxes)

    figures = [
        (trajectory_3d_figure, "3d_trajectories", "3D trajectories"),
        (trajectory_2d_figure, "2d_trajectories", "2D trajectories"),
        (velocity_figure, "velocities", "Velocities"),
        (alignment_figure, "alignment", "ECEF anchor and alignment"),
    ]
    if error_figure is not None:
        figures.append((error_figure, "errors", "Position errors"))
    for figure, _, title in figures:
        figure.suptitle(f"LIGO {title} — {args.input.name}", fontsize=14)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        suffix = args.output.suffix or ".png"
        stem = args.output.stem if args.output.suffix else args.output.name
        for figure, label, _ in figures:
            output_path = args.output.parent / f"{stem}_{label}{suffix}"
            figure.savefig(output_path, dpi=args.dpi)
            print(f"Saved plot: {output_path}")
    if not args.no_show:
        plt.show()
    else:
        for figure, _, _ in figures:
            plt.close(figure)


if __name__ == "__main__":
    main()
