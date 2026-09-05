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
LIDAR_TO_GPST_OFFSET_SECONDS = 18.0


def configure_plot_style() -> None:
    """Apply a restrained, publication-friendly style without altering data."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFAFA",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "axes.titleweight": "semibold",
        "axes.labelsize": 10.5,
        "axes.titlesize": 11.5,
        "font.size": 10,
        "legend.fontsize": 9,
        "legend.framealpha": 0.92,
        "grid.color": "#B8B8B8",
        "grid.alpha": 0.28,
        "grid.linewidth": 0.7,
        "lines.antialiased": True,
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
    })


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
        "--rtk-pvt",
        type=Path,
        help=("independent rtk_pvt_*.csv file; by default the matching file "
              "beside state_estimate_*.csv is detected automatically"),
    )
    parser.add_argument(
        "--pvt-max-interpolation-gap",
        type=float,
        default=0.25,
        help=("maximum estimator bracket duration accepted for PVT time "
              "interpolation [s] (default: 0.25)"),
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
    parser.add_argument(
        "--lambda-success-threshold", type=float, default=0.999,
        help="success-bound threshold drawn on the LAMBDA plot (default: 0.999)",
    )
    parser.add_argument(
        "--lambda-ratio-threshold", type=float, default=3.0,
        help="ratio threshold drawn on the LAMBDA plot (default: 3.0)",
    )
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


def load_rtk_pvt_csv(
    path: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load, sort, and deduplicate the independently timestamped PVT stream."""
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        header_line = stream.readline().replace("\x00", "")
        if not header_line:
            raise ValueError(f"RTK-PVT CSV is empty: {path}")
        header = next(csv.reader([header_line]))
        expected_columns = len(header)
        valid_rows = []
        skipped_lines = []
        nul_lines = []
        for line_number, line in enumerate(stream, start=2):
            if "\x00" in line:
                nul_lines.append(line_number)
                line = line.replace("\x00", "")
            row = next(csv.reader([line]))
            if not row or all(not field.strip() for field in row):
                continue
            if len(row) != expected_columns:
                skipped_lines.append((line_number, len(row)))
                continue
            valid_rows.append(row)
    if not valid_rows:
        raise ValueError(f"RTK-PVT CSV contains no complete data rows: {path}")
    if skipped_lines:
        details = ", ".join(
            f"{line} ({count} columns)" for line, count in skipped_lines[:8]
        )
        print(
            f"Warning: skipped {len(skipped_lines)} malformed/incomplete "
            f"RTK-PVT row(s); expected {expected_columns} columns: {details}"
        )
    if nul_lines:
        print(
            f"Warning: removed NUL bytes from {len(nul_lines)} RTK-PVT "
            "line(s) before parsing"
        )
    snapshot = io.StringIO()
    writer = csv.writer(snapshot, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(valid_rows)
    snapshot.seek(0)
    data = np.genfromtxt(
        snapshot, delimiter=",", names=True, dtype=None, encoding=None
    )
    data = np.atleast_1d(data)
    required = (
        "timestamp_gpst_s", "ecef_x_m", "ecef_y_m", "ecef_z_m",
        "carr_soln", "diff_soln",
    )
    require_columns(data.dtype.names, required)
    timestamp = np.asarray(data["timestamp_gpst_s"], dtype=float)
    position = np.column_stack([data[f"ecef_{axis}_m"] for axis in "xyz"]).astype(float)
    def parse_uint8_csv_field(values: np.ndarray) -> np.ndarray:
        """Accept corrected decimal fields and legacy raw uint8 characters."""
        parsed = []
        for value in np.atleast_1d(values):
            text = str(value).strip()
            if not text:  # legacy uint8 value zero was a NUL byte
                parsed.append(0)
            elif text.lstrip("+-").isdigit():
                parsed.append(int(text))
            elif len(text) == 1:
                parsed.append(ord(text))
            else:
                raise ValueError(f"invalid uint8 CSV field: {value!r}")
        return np.asarray(parsed, dtype=int)

    carrier_solution = parse_uint8_csv_field(data["carr_soln"])
    differential_solution = parse_uint8_csv_field(data["diff_soln"])
    valid = np.isfinite(timestamp) & np.all(np.isfinite(position), axis=1)
    timestamp, position = timestamp[valid], position[valid]
    carrier_solution = carrier_solution[valid]
    differential_solution = differential_solution[valid]
    if timestamp.size == 0:
        raise ValueError(f"RTK-PVT CSV contains no finite samples: {path}")
    order = np.argsort(timestamp, kind="stable")
    timestamp, position = timestamp[order], position[order]
    carrier_solution = carrier_solution[order]
    differential_solution = differential_solution[order]
    timestamp, unique_indices = np.unique(timestamp, return_index=True)
    return (
        timestamp,
        position[unique_indices],
        carrier_solution[unique_indices],
        differential_solution[unique_indices],
    )


def xyz(data: np.ndarray, prefix: str, suffix: str) -> np.ndarray:
    return np.column_stack(
        [data[f"{prefix}_{axis}_{suffix}"] for axis in ("x", "y", "z")]
    )


def load_inertial_explorer_gt(
    path: Path, start_time: float, end_time: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Stream IE ECEF samples, converting the report's UTC column to GPST."""
    timestamps = []
    positions = []
    utc_to_gpst_seconds = 0.0
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if line.lstrip().startswith("UTC Offset:"):
                try:
                    utc_to_gpst_seconds = float(line.split(":", 1)[1].split()[0])
                except (ValueError, IndexError):
                    raise ValueError(
                        f"invalid UTC Offset metadata in ground truth: {line.strip()}"
                    )
                continue
            fields = line.split()
            if len(fields) < 9:
                continue
            try:
                timestamp = float(fields[0]) + utc_to_gpst_seconds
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
    use_x_as_horizontal: bool = True,
    component_indices: Tuple[int, int] = None,
) -> None:
    """Plot an arbitrary two-component projection of a 3-D trajectory.

    Args:
        component_indices: Columns used as horizontal and vertical coordinates.
            When omitted, retain the legacy x-y/y-x selection behavior.
    """
    if component_indices is None:
        h_idx = 0 if use_x_as_horizontal else 1
        v_idx = 1 if use_x_as_horizontal else 0
    else:
        h_idx, v_idx = component_indices

    # Plot using selected indices
    if reference is not None:
        axis.plot(reference[:, h_idx], reference[:, v_idx], color="#D55E00",
                  linewidth=1.35, label="ground truth")

    axis.plot(points[:, h_idx], points[:, v_idx], color="#0072B2", linewidth=1.35,
              label="algorithm estimate")

    axis.scatter(points[0, h_idx], points[0, v_idx], color="tab:green",
                 s=42, label="start", zorder=3)
    axis.scatter(points[-1, h_idx], points[-1, v_idx], color="tab:red",
                 s=42, label="end", zorder=3)

    axis.set_xlabel(labels[0])
    axis.set_ylabel(labels[1])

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
        linewidth=0.65, alpha=0.75, label="RTK-PVT from ECEF",
    )
    axis_3d.scatter(*points[0], color="mediumorchid", marker="^", s=38,
                    label="RTK-PVT start", depthshade=False)
    axis_3d.scatter(*points[-1], color="indigo", marker="^", s=38,
                    label="RTK-PVT end", depthshade=False)
    axis_3d.legend(loc="best")

    axis_2d.plot(
        points[:, 0], points[:, 1], color="tab:purple", linewidth=0.65,
        alpha=0.75, label="RTK-PVT from ECEF",
    )
    axis_2d.scatter(points[0, 0], points[0, 1], color="mediumorchid",
                    marker="^", s=38, label="RTK-PVT start", zorder=3)
    axis_2d.scatter(points[-1, 0], points[-1, 1], color="indigo",
                    marker="^", s=38, label="RTK-PVT end", zorder=3)
    axis_2d.legend(loc="best")


def overlay_fixed_solution_points(
    axis_3d: plt.Axes,
    axis_2d: plt.Axes,
    points: np.ndarray,
    fixed_mask: np.ndarray,
    label_prefix: str,
    marker: str,
) -> None:
    """Mark a sparse subset of fixed epochs; full status belongs on a timeline."""
    fixed_indices = np.flatnonzero(fixed_mask)
    if fixed_indices.size == 0:
        return
    # Dense receiver output otherwise turns the trajectory into a thick band.
    maximum_markers = 120
    stride = max(1, int(np.ceil(fixed_indices.size / maximum_markers)))
    selected = points[fixed_indices[::stride]]
    label = f"{label_prefix}: fixed epochs (n={fixed_indices.size})"
    marker_colors = ({"color": "#009E73"} if marker == "x" else
                     {"facecolors": "none", "edgecolors": "#009E73"})
    axis_3d.scatter(
        selected[:, 0], selected[:, 1], selected[:, 2],
        marker=marker, s=13, alpha=0.90, linewidths=0.65, label=label,
        depthshade=False, zorder=5, **marker_colors,
    )
    axis_2d.scatter(
        selected[:, 0], selected[:, 1], marker=marker, s=13,
        alpha=0.90, linewidths=0.65, label=label, zorder=5,
        **marker_colors,
    )
    axis_3d.legend(loc="best")
    axis_2d.legend(loc="best")


def plot_receiver_solution_timeline(
    timestamp: np.ndarray,
    carrier_solution: np.ndarray,
    differential_solution: np.ndarray,
    estimate_timestamp: np.ndarray,
    estimate_fixed: np.ndarray,
) -> plt.Figure:
    """Plot independent receiver and estimator RTK statuses on one time base."""
    time_origin = min(timestamp[0], estimate_timestamp[0])
    elapsed = timestamp - time_origin
    estimate_elapsed = estimate_timestamp - time_origin
    figure, (carrier_axis, estimate_axis, differential_axis) = plt.subplots(
        3, 1, figsize=(13, 7.4), constrained_layout=True, sharex=True
    )
    carrier_axis.step(elapsed, carrier_solution, where="post", color="#303030",
                      linewidth=0.75)
    for value, label, color in (
        (0, "None", "#7F7F7F"), (1, "Float", "#E69F00"),
        (2, "Fixed", "#009E73"),
    ):
        mask = carrier_solution == value
        carrier_axis.scatter(elapsed[mask], carrier_solution[mask], s=4,
                             color=color, alpha=0.65, label=label)
    carrier_axis.set_yticks((0, 1, 2), ("None", "Float", "Fixed"))
    carrier_axis.set_ylim(-0.35, 2.35)
    carrier_axis.set_ylabel("carrier solution")
    carrier_axis.set_title("Receiver PVT solution status")
    carrier_axis.grid(True, axis="x")
    carrier_axis.legend(loc="upper right", ncol=3)

    estimate_numeric = estimate_fixed.astype(int)
    estimate_axis.step(
        estimate_elapsed, estimate_numeric, where="post", color="#0072B2",
        linewidth=0.8,
    )
    estimate_axis.scatter(
        estimate_elapsed[~estimate_fixed], estimate_numeric[~estimate_fixed],
        s=3, color="#7F7F7F", alpha=0.45, label="Not fixed",
    )
    estimate_axis.scatter(
        estimate_elapsed[estimate_fixed], estimate_numeric[estimate_fixed],
        s=4, color="#009E73", alpha=0.70, label="Fixed / fixed hold",
    )
    estimate_axis.set_yticks((0, 1), ("Not fixed", "Fixed"))
    estimate_axis.set_ylim(-0.25, 1.25)
    estimate_axis.set_ylabel("estimator status")
    estimate_axis.set_title("LIGO ambiguity-resolution status (state_estimate)")
    estimate_axis.grid(True, axis="x")
    estimate_axis.legend(loc="upper right", ncol=2)

    differential_axis.step(
        elapsed, differential_solution, where="post", color="#0072B2",
        linewidth=0.8,
    )
    differential_axis.set_yticks((0, 1), ("No", "Yes"))
    differential_axis.set_ylim(-0.25, 1.25)
    differential_axis.set_xlabel("elapsed common GPST [s]")
    differential_axis.set_ylabel("differential")
    differential_axis.grid(True, axis="x")
    return figure


def shade_fixed_solution_regions(
    axes: Iterable[plt.Axes],
    elapsed: np.ndarray,
    fixed_mask: np.ndarray,
) -> None:
    """Shade contiguous estimator FIXED/FIXED_HOLD intervals on time plots."""
    elapsed = np.asarray(elapsed, dtype=float)
    fixed_mask = np.asarray(fixed_mask, dtype=bool)
    finite = np.isfinite(elapsed)
    elapsed, fixed_mask = elapsed[finite], fixed_mask[finite]
    if elapsed.size == 0 or not np.any(fixed_mask):
        return

    order = np.argsort(elapsed, kind="stable")
    elapsed, fixed_mask = elapsed[order], fixed_mask[order]
    typical_step = (
        float(np.median(np.diff(elapsed))) if elapsed.size > 1 else 0.1
    )
    typical_step = max(typical_step, 1.0e-3)
    axes = tuple(axes)
    original_limits = [axis.get_xlim() for axis in axes]
    # State status is valid from its row until the next state row. Merge
    # consecutive fixed rows into one clean background block.
    padded = np.r_[False, fixed_mask, False]
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    stops = np.flatnonzero(padded[:-1] & ~padded[1:])
    for region_index, (start, stop) in enumerate(zip(starts, stops)):
        left = elapsed[start]
        right = elapsed[stop] if stop < elapsed.size else elapsed[-1] + typical_step
        for axis, limits in zip(axes, original_limits):
            visible_left = max(left, limits[0])
            visible_right = min(right, limits[1])
            if visible_right <= visible_left:
                continue
            axis.axvspan(
                visible_left, visible_right, color="#009E73", alpha=0.12,
                linewidth=0,
                label="LIGO fixed ambiguity solution" if region_index == 0 else None,
                zorder=0,
            )
    for axis, limits in zip(axes, original_limits):
        axis.set_xlim(limits)
        handles, labels = axis.get_legend_handles_labels()
        if labels:
            axis.legend(loc="best")


def shade_estimator_rtk_status_regions(
    axes: Iterable[plt.Axes],
    elapsed: np.ndarray,
    status: np.ndarray,
) -> None:
    """Shade STANDARD/FLOAT/FIXED estimator intervals on validation plots."""
    elapsed = np.asarray(elapsed, dtype=float)
    raw_status = np.char.upper(np.asarray(status, dtype=str))
    normalized = np.full(raw_status.shape, "STANDARD", dtype="U8")
    normalized[np.char.find(raw_status, "FLOAT") >= 0] = "FLOAT"
    normalized[np.char.startswith(raw_status, "FIXED")] = "FIXED"
    finite = np.isfinite(elapsed)
    elapsed, normalized = elapsed[finite], normalized[finite]
    if elapsed.size == 0:
        return

    order = np.argsort(elapsed, kind="stable")
    elapsed, normalized = elapsed[order], normalized[order]
    typical_step = (
        float(np.median(np.diff(elapsed))) if elapsed.size > 1 else 0.1
    )
    typical_step = max(typical_step, 1.0e-3)
    axes = tuple(axes)
    original_limits = [axis.get_xlim() for axis in axes]
    styles = {
        "STANDARD": ("#7F7F7F", 0.055, "Estimator STANDARD"),
        "FLOAT": ("#E69F00", 0.11, "Estimator FLOAT"),
        "FIXED": ("#009E73", 0.14, "Estimator FIXED / FIXED_HOLD"),
    }
    label_used = set()
    boundaries = np.r_[0, np.flatnonzero(normalized[1:] != normalized[:-1]) + 1,
                       elapsed.size]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        state = normalized[start]
        color, alpha, label = styles[state]
        left = elapsed[start]
        right = elapsed[stop] if stop < elapsed.size else elapsed[-1] + typical_step
        for axis, limits in zip(axes, original_limits):
            visible_left = max(left, limits[0])
            visible_right = min(right, limits[1])
            if visible_right <= visible_left:
                continue
            axis.axvspan(
                visible_left, visible_right, color=color, alpha=alpha,
                linewidth=0, zorder=0,
                label=label if (state, id(axis)) not in label_used else None,
            )
            label_used.add((state, id(axis)))
    for axis, limits in zip(axes, original_limits):
        axis.set_xlim(limits)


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
        ((r"$e_x$", "#D55E00"), (r"$e_y$", "#009E73"),
         (r"$e_z$", "#0072B2"))
    ):
        component_axis.plot(
            elapsed, error[:, index], label=label, color=color,
            linewidth=1.0,
        )
    component_axis.axhline(0.0, color="black", linewidth=0.7, alpha=0.6)
    component_axis.set_title("Position error components (estimate − GT)")
    component_axis.set_xlabel("elapsed GNSS time [s]")
    component_axis.set_ylabel("error [m]")
    component_axis.grid(True, which="major")
    component_axis.minorticks_on()
    component_axis.grid(True, which="minor", alpha=0.10, linewidth=0.45)
    component_axis.margins(x=0.01)
    component_axis.legend(loc="best", ncol=3)

    horizontal_error = np.linalg.norm(error[:, :2], axis=1)
    error_3d = np.linalg.norm(error, axis=1)
    norm_axis.plot(elapsed, horizontal_error, label="horizontal",
                   color="#0072B2", linewidth=1.35)
    norm_axis.plot(elapsed, np.abs(error[:, 2]), label="vertical",
                   color="#E69F00", linewidth=1.15)
    norm_axis.plot(elapsed, error_3d, label="3D", color="#222222", linewidth=1.45)
    horizontal_rmse = np.sqrt(np.mean(horizontal_error ** 2))
    horizontal_p95 = np.percentile(horizontal_error, 95.0)
    norm_axis.axhline(
        horizontal_rmse, color="#0072B2", linestyle="--", linewidth=0.9,
        alpha=0.75, label="horizontal RMSE",
    )
    norm_axis.set_title("Position error magnitude")
    norm_axis.set_xlabel("elapsed GNSS time [s]")
    norm_axis.set_ylabel("error [m]")
    norm_axis.grid(True, which="major")
    norm_axis.minorticks_on()
    norm_axis.grid(True, which="minor", alpha=0.10, linewidth=0.45)
    norm_axis.margins(x=0.01)
    norm_axis.legend(loc="upper right", ncol=2)
    statistics = (
        f"Horizontal RMSE  {horizontal_rmse:.3f} m\n"
        f"Horizontal P95     {horizontal_p95:.3f} m\n"
        f"Horizontal max    {np.max(horizontal_error):.3f} m\n"
        f"3D RMSE              {np.sqrt(np.mean(error_3d ** 2)):.3f} m"
    )
    norm_axis.text(
        0.012, 0.965, statistics, transform=norm_axis.transAxes,
        ha="left", va="top", family="monospace", fontsize=9,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "white",
              "edgecolor": "#777777", "alpha": 0.90},
    )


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


def plot_frontend_covariance_eigenvalues(
    axes: Iterable[plt.Axes], elapsed: np.ndarray,
    eigenvalue_groups: Iterable[np.ndarray]
) -> None:
    """Plot ascending ESKF covariance eigenvalues on logarithmic axes."""
    styles = (("minimum", "#0072B2"), ("middle", "#E69F00"),
              ("maximum", "#D55E00"))
    metadata = (
        ("Position covariance eigenvalues", r"variance [$m^2$]"),
        ("Attitude-error covariance eigenvalues", r"variance [$rad^2$]"),
        ("Velocity covariance eigenvalues", r"variance [$(m/s)^2$]"),
    )
    for axis, values, (title, ylabel) in zip(
        axes, eigenvalue_groups, metadata
    ):
        values = np.asarray(values, dtype=float).copy()
        # A covariance should be positive semidefinite. Do not hide a negative
        # eigenvalue by taking abs(); omit it from the log plot instead.
        values[values <= 0.0] = np.nan
        for index, (label, color) in enumerate(styles):
            axis.plot(elapsed, values[:, index], label=label, color=color,
                      linewidth=1.0)
        axis.set_yscale("log")
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(loc="best", ncol=3)
    axes[-1].set_xlabel("elapsed LiDAR time [s]")


def main() -> None:
    args = parse_args()
    configure_plot_style()
    if not args.input.is_file():
        raise FileNotFoundError(f"state CSV does not exist: {args.input}")
    if args.pvt_max_interpolation_gap <= 0.0:
        raise ValueError("--pvt-max-interpolation-gap must be positive")

    rtk_pvt_path = args.rtk_pvt
    if rtk_pvt_path is None and args.input.name.startswith("state_estimate_"):
        candidate = args.input.with_name(
            "rtk_pvt_" + args.input.name[len("state_estimate_"):]
        )
        if candidate.is_file():
            rtk_pvt_path = candidate
    if rtk_pvt_path is not None and not rtk_pvt_path.is_file():
        raise FileNotFoundError(f"RTK-PVT CSV does not exist: {rtk_pvt_path}")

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
    available_columns = set(data.dtype.names or ())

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
    backend_ecef_position = np.empty((0, 3))
    backend_timestamp = np.empty(0)
    backend_columns = (
        "backend_timestamp_gpst_s", "backend_state_valid",
        "backend_ecef_pos_x_m", "backend_ecef_pos_y_m",
        "backend_ecef_pos_z_m",
    )
    if set(backend_columns).issubset(available_columns):
        backend_timestamp_all = np.asarray(
            data["backend_timestamp_gpst_s"], dtype=float
        )
        backend_ecef_position_all = xyz(data, "backend_ecef_pos", "m")
        backend_mask = (
            (np.asarray(data["backend_state_valid"], dtype=int) == 1)
            & np.isfinite(backend_timestamp_all)
            & np.all(np.isfinite(backend_ecef_position_all), axis=1)
        )
        backend_indices = np.flatnonzero(backend_mask)
        if backend_indices.size:
            # State rows are emitted at LiDAR rate and repeat the most recent
            # graph state. Plot one sample for each true backend/GNSS epoch.
            _, unique_indices = np.unique(
                backend_timestamp_all[backend_indices], return_index=True
            )
            backend_indices = backend_indices[np.sort(unique_indices)]
            backend_timestamp = backend_timestamp_all[backend_indices]
            backend_ecef_position = backend_ecef_position_all[backend_indices]

    trajectory_3d_figure = plt.figure(figsize=(15, 7), constrained_layout=True)
    local_trajectory_axis = trajectory_3d_figure.add_subplot(1, 2, 1, projection="3d")
    ecef_trajectory_axis = trajectory_3d_figure.add_subplot(1, 2, 2, projection="3d")

    trajectory_xy_figure, (local_trajectory_2d_axis,
                           ecef_trajectory_2d_axis) = plt.subplots(
        1, 2, figsize=(15, 7), constrained_layout=True
    )
    trajectory_yz_figure, (local_trajectory_yz_axis,
                           ecef_trajectory_yz_axis) = plt.subplots(
        1, 2, figsize=(15, 7), constrained_layout=True
    )
    trajectory_zx_figure, (local_trajectory_xz_axis,
                           ecef_trajectory_xz_axis) = plt.subplots(
        1, 2, figsize=(15, 7), constrained_layout=True
    )
    velocity_figure, (local_velocity_axis, ecef_velocity_axis) = plt.subplots(
        1, 2, figsize=(15, 7), constrained_layout=True
    )
    alignment_figure, (anchor_axis, alignment_axis) = plt.subplots(
        1, 2, figsize=(15, 7), constrained_layout=True
    )
    error_figure = None
    pvt_error_figure = None
    pvt_solution_figure = None
    dd_efficiency_figure = None
    lambda_success_figure = None
    frontend_covariance_figure = None

    frontend_covariance_columns = (
        tuple(f"frontend_pos_cov_eig_{rank}_m2"
              for rank in ("min", "mid", "max")),
        tuple(f"frontend_rot_cov_eig_{rank}_rad2"
              for rank in ("min", "mid", "max")),
        tuple(f"frontend_vel_cov_eig_{rank}_m2ps2"
              for rank in ("min", "mid", "max")),
    )
    flat_covariance_columns = tuple(
        column for group in frontend_covariance_columns for column in group
    )
    if set(flat_covariance_columns).issubset(available_columns):
        covariance_values = tuple(
            np.column_stack([data[column] for column in group]).astype(float)
            for group in frontend_covariance_columns
        )
        covariance_mask = np.isfinite(timestamp) & np.any(
            np.column_stack([
                np.any(np.isfinite(values), axis=1)
                for values in covariance_values
            ]), axis=1
        )
        if np.any(covariance_mask):
            covariance_elapsed = (
                timestamp[covariance_mask] - timestamp[covariance_mask][0]
            )
            frontend_covariance_figure, covariance_axes = plt.subplots(
                3, 1, figsize=(13, 10), constrained_layout=True, sharex=True
            )
            plot_frontend_covariance_eigenvalues(
                covariance_axes, covariance_elapsed,
                tuple(values[covariance_mask] for values in covariance_values),
            )
    else:
        print(
            "Info: state CSV has no frontend covariance eigenvalues "
            "(requires state_log_version >= 4); skipping covariance plot"
        )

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
        component_indices=(0, 1),
    )
    plot_trajectory_2d(
        local_trajectory_xz_axis,
        local_position,
        "Local-frame trajectory (x-z)",
        ("local x [m]", "local z [m]"),
        reference=None,
        component_indices=(0, 2),
    )
    plot_trajectory_2d(
        local_trajectory_yz_axis,
        local_position,
        "Local-frame trajectory (y-z)",
        ("local y [m]", "local z [m]"),
        reference=None,
        component_indices=(1, 2),
    )
    plot_velocity(local_velocity_axis, elapsed_local, local_velocity, "Local-frame velocity")

    if np.any(ecef_mask):
        ecef_position = ecef_position_all[ecef_mask]
        ecef_velocity = ecef_velocity_all[ecef_mask]
        timestamp_ecef = timestamp[ecef_mask]
        estimate_gpst_timestamp = (
            timestamp_ecef + LIDAR_TO_GPST_OFFSET_SECONDS
        )
        if "rtk_solution_type" in available_columns:
            estimate_rtk_status = np.asarray(
                data["rtk_solution_type"], dtype=str
            )[ecef_mask]
            estimate_fixed_mask = (
                np.char.upper(estimate_rtk_status) == "FIXED"
            )
        elif "rtk_fix_status" in available_columns:
            # Backward compatibility with logs produced before solution type
            # and ambiguity diagnostics were split into separate columns.
            estimate_rtk_status = np.asarray(
                data["rtk_fix_status"], dtype=str
            )[ecef_mask]
            estimate_fixed_mask = np.char.startswith(
                np.char.upper(estimate_rtk_status), "FIXED"
            )
        else:
            estimate_fixed_mask = np.zeros(timestamp_ecef.size, dtype=bool)
            print(
                "Warning: state CSV has no rtk_solution_type/rtk_fix_status; estimator fixed "
                "epochs cannot be marked"
            )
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
        plotted_backend = (
            backend_ecef_position if args.absolute_ecef else
            (backend_ecef_position - ecef_anchor) @ ecef_from_local
        )
        plotted_gt = None
        plotted_rtk_pvt = None
        pvt_carrier_solution = np.empty(0, dtype=int)
        pvt_differential_solution = np.empty(0, dtype=int)
        pvt_columns = (
            "rtk_pvt_valid", "rtk_pvt_timestamp_gpst_s",
            "rtk_pvt_ecef_x_m", "rtk_pvt_ecef_y_m", "rtk_pvt_ecef_z_m",
        )
        if rtk_pvt_path is not None:
            (pvt_timestamp, pvt_ecef, pvt_carrier_solution,
             pvt_differential_solution) = load_rtk_pvt_csv(rtk_pvt_path)
            # LiDAR state timestamps and receiver GPST differ by the configured
            # fixed GPS-UTC offset. Preserve continuous LiDAR time spacing;
            # timestamp_gnss_gpst_s is sample-and-hold and unsuitable as the
            # interpolation abscissa.
            estimate_timestamp = (
                timestamp[ecef_mask] + LIDAR_TO_GPST_OFFSET_SECONDS
            )
            estimate_ecef = ecef_position_all[ecef_mask]
            order = np.argsort(estimate_timestamp, kind="stable")
            estimate_timestamp = estimate_timestamp[order]
            estimate_ecef = estimate_ecef[order]
            estimate_timestamp, unique_estimate_indices = np.unique(
                estimate_timestamp, return_index=True
            )
            estimate_ecef = estimate_ecef[unique_estimate_indices]

            right = np.searchsorted(estimate_timestamp, pvt_timestamp, side="left")
            bracketed = (right > 0) & (right < estimate_timestamp.size)
            bracket_gap = np.full(pvt_timestamp.shape, np.inf)
            bracket_gap[bracketed] = (
                estimate_timestamp[right[bracketed]] -
                estimate_timestamp[right[bracketed] - 1]
            )
            interpolation_mask = (
                bracketed &
                (bracket_gap <= args.pvt_max_interpolation_gap)
            )
            rejected = int(pvt_timestamp.size - np.count_nonzero(interpolation_mask))
            pvt_timestamp = pvt_timestamp[interpolation_mask]
            pvt_ecef = pvt_ecef[interpolation_mask]
            pvt_carrier_solution = pvt_carrier_solution[interpolation_mask]
            pvt_differential_solution = pvt_differential_solution[interpolation_mask]
            if pvt_timestamp.size:
                estimate_at_pvt_ecef = np.column_stack([
                    np.interp(pvt_timestamp, estimate_timestamp,
                              estimate_ecef[:, component])
                    for component in range(3)
                ])
                print(
                    f"RTK-PVT interpolation: source={rtk_pvt_path}, "
                    f"accepted={pvt_timestamp.size}, rejected={rejected}, "
                    f"LiDAR-to-GPST offset={LIDAR_TO_GPST_OFFSET_SECONDS:.1f} s, "
                    f"max bracket={args.pvt_max_interpolation_gap:.3f} s"
                )
            else:
                print(
                    "Warning: no independent RTK-PVT samples have a valid "
                    "estimator interpolation bracket"
                )
                estimate_at_pvt_ecef = np.empty((0, 3))
        elif set(pvt_columns).issubset(available_columns):
            print(
                "Warning: matching independent rtk_pvt_*.csv was not found; "
                "using legacy same-row PVT association without interpolation"
            )
            pvt_timestamp_all = np.asarray(
                data["rtk_pvt_timestamp_gpst_s"], dtype=float
            )
            pvt_ecef_all = np.column_stack([
                data[f"rtk_pvt_ecef_{axis}_m"] for axis in "xyz"
            ]).astype(float)
            pvt_mask = (
                (np.asarray(data["rtk_pvt_valid"], dtype=int) == 1)
                & ecef_mask
                & np.isfinite(pvt_timestamp_all)
                & np.all(np.isfinite(pvt_ecef_all), axis=1)
            )
            if np.any(pvt_mask):
                pvt_row_indices = np.flatnonzero(pvt_mask)
                pvt_timestamp = pvt_timestamp_all[pvt_row_indices]
                # State rows may repeat the most recent PVT measurement.
                # Retain one point per receiver epoch for a clean trajectory.
                _, unique_indices = np.unique(pvt_timestamp, return_index=True)
                pvt_row_indices = pvt_row_indices[np.sort(unique_indices)]
                pvt_timestamp = pvt_timestamp_all[pvt_row_indices]
                pvt_ecef = pvt_ecef_all[pvt_row_indices]
                estimate_at_pvt_ecef = ecef_position_all[pvt_row_indices]
                # Legacy same-row state logs did not store receiver solution
                # flags. Only the independent rtk_pvt CSV is authoritative.
                pvt_carrier_solution = np.zeros(pvt_timestamp.size, dtype=int)
                pvt_differential_solution = np.zeros(pvt_timestamp.size, dtype=int)

        if 'pvt_ecef' in locals() and pvt_ecef.size:
            plotted_rtk_pvt = (
                pvt_ecef if args.absolute_ecef else
                (pvt_ecef - ecef_anchor) @ ecef_from_local
            )
            # Always express error components in the final fixed local frame,
            # independent of whether the trajectory itself is plotted as
            # absolute ECEF. Translation cancels in the position difference.
            pvt_error = (estimate_at_pvt_ecef - pvt_ecef) @ ecef_from_local
            pvt_elapsed = pvt_timestamp - pvt_timestamp[0]
            pvt_solution_figure = plot_receiver_solution_timeline(
                pvt_timestamp, pvt_carrier_solution,
                pvt_differential_solution,
                estimate_gpst_timestamp, estimate_fixed_mask,
            )
            pvt_error_figure, (pvt_component_axis, pvt_norm_axis) = plt.subplots(
                2, 1, figsize=(13, 9), constrained_layout=True, sharex=True
            )
            plot_position_errors(
                pvt_component_axis, pvt_norm_axis, pvt_elapsed, pvt_error
            )
            shade_fixed_solution_regions(
                (pvt_component_axis, pvt_norm_axis),
                estimate_gpst_timestamp - pvt_timestamp[0],
                estimate_fixed_mask,
            )
            pvt_component_axis.set_title(
                "Local position error components (estimate − RTK-PVT)"
            )
            pvt_component_axis.set_ylabel("local error [m]")
            pvt_norm_axis.set_title("Local position error magnitude vs RTK-PVT")
            pvt_horizontal = np.linalg.norm(pvt_error[:, :2], axis=1)
            pvt_3d = np.linalg.norm(pvt_error, axis=1)
            print(
                "PVT comparison statistics [m]: "
                f"samples={pvt_error.shape[0]}, "
                f"RMSE xyz=({np.sqrt(np.mean(pvt_error[:, 0] ** 2)):.3f}, "
                f"{np.sqrt(np.mean(pvt_error[:, 1] ** 2)):.3f}, "
                f"{np.sqrt(np.mean(pvt_error[:, 2] ** 2)):.3f}), "
                f"horizontal={np.sqrt(np.mean(pvt_horizontal ** 2)):.3f}, "
                f"horizontal max={np.max(pvt_horizontal):.3f}, "
                f"3D={np.sqrt(np.mean(pvt_3d ** 2)):.3f}, "
                f"3D max={np.max(pvt_3d):.3f}"
            )
        matched_gt_ecef = None
        estimate_for_gt_ecef = None
        gt_error_elapsed = None
        if args.ground_truth:
            if not args.ground_truth.is_file():
                raise FileNotFoundError(f"ground-truth file does not exist: {args.ground_truth}")
            gt_timestamp, gt_position = load_inertial_explorer_gt(
                args.ground_truth, estimate_gpst_timestamp[0],
                estimate_gpst_timestamp[-1]
            )
            # Compare synchronized points: interpolate the dense IE truth onto
            # the estimator timestamps before applying the same rigid transform.
            matched_gt_ecef = np.column_stack([
                np.interp(estimate_gpst_timestamp, gt_timestamp,
                          gt_position[:, component])
                for component in range(3)
            ])
            estimate_for_gt_ecef = ecef_position
            gt_error_elapsed = timestamp_ecef - timestamp_ecef[0]
            print(f"Ground truth source: external file {args.ground_truth}")
        else:
            embedded_gt_columns = (
                "gt_timestamp_gpst_s", "gt_valid",
                "gt_ecef_x_m", "gt_ecef_y_m", "gt_ecef_z_m",
            )
            if set(embedded_gt_columns).issubset(available_columns):
                embedded_gt_all = xyz(data, "gt_ecef", "m")
                embedded_gt_mask = (
                    ecef_mask
                    & (np.asarray(data["gt_valid"], dtype=int) == 1)
                    & np.isfinite(np.asarray(
                        data["gt_timestamp_gpst_s"], dtype=float
                    ))
                    & np.all(np.isfinite(embedded_gt_all), axis=1)
                )
                if np.any(embedded_gt_mask):
                    matched_gt_ecef = embedded_gt_all[embedded_gt_mask]
                    estimate_for_gt_ecef = ecef_position_all[embedded_gt_mask]
                    embedded_lidar_timestamp = timestamp[embedded_gt_mask]
                    gt_error_elapsed = (
                        embedded_lidar_timestamp - embedded_lidar_timestamp[0]
                    )
                    print(
                        "Ground truth source: timestamp-interpolated samples "
                        f"embedded in state CSV ({matched_gt_ecef.shape[0]} rows)"
                    )

        if matched_gt_ecef is not None:
            plotted_gt = (matched_gt_ecef if args.absolute_ecef else
                          (matched_gt_ecef - ecef_anchor) @ ecef_from_local)
            # Report every error component in one fixed local frame. This is
            # independent of --absolute-ecef, which affects trajectory display
            # only; the common translation cancels before rotation.
            position_error = (
                estimate_for_gt_ecef - matched_gt_ecef
            ) @ ecef_from_local
            error_figure, (error_component_axis, error_norm_axis) = plt.subplots(
                2, 1, figsize=(13, 9), constrained_layout=True, sharex=True
            )
            plot_position_errors(
                error_component_axis,
                error_norm_axis,
                gt_error_elapsed,
                position_error,
            )
            error_component_axis.set_title(
                "Local position error components (estimate − GT)"
            )
            error_component_axis.set_ylabel("local error [m]")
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

        if plotted_rtk_pvt is not None:
            overlay_rtk_pvt_trajectory(
                ecef_trajectory_axis, ecef_trajectory_2d_axis,
                plotted_rtk_pvt,
            )
            # Receiver reference and estimator use their own independent fix
            # states and timestamps. Never copy carr_soln onto the estimate.
            overlay_fixed_solution_points(
                ecef_trajectory_axis, ecef_trajectory_2d_axis,
                plotted_rtk_pvt, pvt_carrier_solution == 2,
                "RTK-PVT", "o",
            )
            overlay_fixed_solution_points(
                ecef_trajectory_axis, ecef_trajectory_2d_axis,
                plotted_ecef, estimate_fixed_mask,
                "LIGO estimate", "x",
            )
            set_equal_3d_axes(
                ecef_trajectory_axis,
                np.vstack((plotted_ecef, plotted_rtk_pvt)),
            )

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
            component_indices=(0, 1),
        )
        plot_trajectory_2d(
            ecef_trajectory_xz_axis,
            plotted_ecef,
            f"{prefix} trajectory from ECEF (x-z)",
            (f"{prefix} x [m]", f"{prefix} z [m]"),
            plotted_gt,
            component_indices=(0, 2),
        )
        plot_trajectory_2d(
            ecef_trajectory_yz_axis,
            plotted_ecef,
            f"{prefix} trajectory from ECEF (y-z)",
            (f"{prefix} y [m]", f"{prefix} z [m]"),
            plotted_gt,
            component_indices=(1, 2),
        )

        if plotted_backend.size:
            backend_style = dict(
                color="#CC79A7", linewidth=1.05, linestyle="--",
                alpha=0.9, label="GNSS backend states",
            )
            ecef_trajectory_axis.plot(
                plotted_backend[:, 0], plotted_backend[:, 1],
                plotted_backend[:, 2], **backend_style
            )
            for axis, components in (
                (ecef_trajectory_2d_axis, (0, 1)),
                (ecef_trajectory_xz_axis, (0, 2)),
                (ecef_trajectory_yz_axis, (1, 2)),
            ):
                axis.plot(
                    plotted_backend[:, components[0]],
                    plotted_backend[:, components[1]], **backend_style
                )
                axis.legend(loc="best")
            ecef_trajectory_axis.legend(loc="best")
            print(
                f"Pure backend trajectory: {backend_timestamp.size} unique "
                "GNSS graph epoch(s)"
            )

        if plotted_rtk_pvt is not None:
            ecef_trajectory_xz_axis.plot(
                plotted_rtk_pvt[:, 0], plotted_rtk_pvt[:, 2],
                color="#7A5195", linewidth=0.95, alpha=0.85,
                label="RTK-PVT",
            )
            ecef_trajectory_yz_axis.plot(
                plotted_rtk_pvt[:, 1], plotted_rtk_pvt[:, 2],
                color="#7A5195", linewidth=0.95, alpha=0.85,
                label="RTK-PVT",
            )
            ecef_trajectory_xz_axis.legend(loc="best")
            ecef_trajectory_yz_axis.legend(loc="best")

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
        for axis, projection in (
            (ecef_trajectory_xz_axis, "x-z"),
            (ecef_trajectory_yz_axis, "y-z"),
        ):
            axis.set_title(f"ECEF trajectory ({projection}) unavailable")
            axis.text(
                0.5, 0.5, "no valid ECEF samples", ha="center", va="center",
                transform=axis.transAxes,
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

    dd_columns = (
        "dd_carrier_candidates_epoch", "dd_carrier_accepted_epoch",
        "dd_carrier_prefit_rejected_epoch", "dd_carrier_health_rejected_epoch",
        "dd_carrier_delayed_epoch", "dd_mean_satellite_health_epoch",
    )
    if set(dd_columns).issubset(available_columns):
        dd_values = np.column_stack([data[name] for name in dd_columns]).astype(float)
        dd_mask = np.isfinite(timestamp) & np.all(np.isfinite(dd_values), axis=1)
        if np.any(dd_mask):
            dd_time = timestamp[dd_mask] - timestamp[dd_mask][0]
            dd = dd_values[dd_mask]
            dd_efficiency_figure, (dd_count_axis, dd_rate_axis) = plt.subplots(
                2, 1, figsize=(13, 9), constrained_layout=True, sharex=True
            )
            for index, label in enumerate(
                ("candidates", "accepted", "prefit rejected",
                 "health rejected", "delayed")
            ):
                dd_count_axis.plot(dd_time, dd[:, index], label=label, linewidth=1.0)
            dd_count_axis.set_title("DD carrier admission efficiency")
            dd_count_axis.set_ylabel("measurements / state epoch")
            dd_count_axis.grid(True, alpha=0.3)
            dd_count_axis.legend(loc="best", ncol=3)
            acceptance = np.divide(
                dd[:, 1], dd[:, 0], out=np.zeros(dd.shape[0]), where=dd[:, 0] > 0
            )
            dd_rate_axis.plot(dd_time, acceptance, label="acceptance ratio")
            dd_rate_axis.plot(dd_time, dd[:, 5], label="mean satellite health")
            dd_rate_axis.set_title("DD carrier acceptance and health")
            dd_rate_axis.set_xlabel("elapsed LiDAR time [s]")
            dd_rate_axis.set_ylabel("ratio")
            dd_rate_axis.set_ylim(-0.02, 1.02)
            dd_rate_axis.grid(True, alpha=0.3)
            dd_rate_axis.legend(loc="best")

    success_columns = (
        "lambda_gaussian_success_lb", "lambda_cn_success_lb",
        "lambda_ratio",
    )
    if set(success_columns).issubset(available_columns):
        success_values = np.column_stack(
            [data[name] for name in success_columns]
        ).astype(float)
        success_mask = np.isfinite(timestamp) & np.all(
            np.isfinite(success_values), axis=1
        )
        if np.any(success_mask):
            success_time = timestamp[success_mask] - timestamp[success_mask][0]
            success = success_values[success_mask]
            lambda_success_figure, (probability_axis, ratio_axis) = plt.subplots(
                2, 1, figsize=(13, 8), constrained_layout=True, sharex=True
            )
            probability_axis.plot(
                success_time, success[:, 0], color="#0072B2", linewidth=1.0,
                label="Gaussian ILS lower bound",
            )
            probability_axis.plot(
                success_time, success[:, 1], color="#D55E00", linewidth=1.0,
                label="CN ILS lower bound",
            )
            probability_axis.axhline(
                args.lambda_success_threshold, color="#333333", linestyle="--",
                linewidth=0.8,
                label=f"acceptance threshold ({args.lambda_success_threshold:g})",
            )
            probability_axis.set_ylim(-0.02, 1.02)
            probability_axis.set_ylabel("success-rate lower bound")
            probability_axis.set_title("LAMBDA integer success-rate bounds")
            probability_axis.grid(True, alpha=0.3)
            probability_axis.legend(loc="best")

            ratio_axis.plot(
                success_time, success[:, 2], color="#009E73", linewidth=0.9,
                label="LAMBDA ratio",
            )
            ratio_axis.axhline(
                args.lambda_ratio_threshold, color="#333333", linestyle="--",
                linewidth=0.8,
                label=f"ratio threshold ({args.lambda_ratio_threshold:g})",
            )
            ratio_axis.set_xlabel("elapsed LiDAR time [s]")
            ratio_axis.set_ylabel("second / best squared norm")
            ratio_axis.set_title("Integer validation ratio")
            ratio_axis.grid(True, alpha=0.3)
            if "rtk_solution_type" in available_columns:
                success_rtk_status = np.asarray(
                    data["rtk_solution_type"], dtype=str
                )[success_mask]
                shade_estimator_rtk_status_regions(
                    (probability_axis, ratio_axis), success_time,
                    success_rtk_status,
                )
            elif "rtk_fix_status" in available_columns:
                success_rtk_status = np.asarray(
                    data["rtk_fix_status"], dtype=str
                )[success_mask]
                shade_estimator_rtk_status_regions(
                    (probability_axis, ratio_axis), success_time,
                    success_rtk_status,
                )
            ratio_axis.legend(loc="best")
            probability_axis.legend(loc="best", ncol=2)

    figures = [
        (trajectory_3d_figure, "3d_trajectories", "3D trajectories"),
        (trajectory_xy_figure, "trajectory_xy", "XY trajectories"),
        (trajectory_yz_figure, "trajectory_yz", "YZ trajectories"),
        (trajectory_zx_figure, "trajectory_zx", "ZX trajectories"),
        (velocity_figure, "velocities", "Velocities"),
        (alignment_figure, "alignment", "ECEF anchor and alignment"),
    ]
    if error_figure is not None:
        figures.append((error_figure, "errors", "Position errors"))
    if pvt_error_figure is not None:
        figures.append((pvt_error_figure, "pvt_errors", "RTK-PVT comparison errors"))
    if pvt_solution_figure is not None:
        figures.append((pvt_solution_figure, "pvt_solution", "RTK-PVT solution status"))
    if dd_efficiency_figure is not None:
        figures.append((dd_efficiency_figure, "dd_efficiency", "DD carrier efficiency"))
    if lambda_success_figure is not None:
        figures.append((lambda_success_figure, "lambda_success", "LAMBDA success bounds"))
    if frontend_covariance_figure is not None:
        figures.append((frontend_covariance_figure, "frontend_covariance",
                        "Frontend covariance eigenvalues"))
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
