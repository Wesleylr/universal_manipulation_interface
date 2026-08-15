#!/usr/bin/env python3
"""Estimate the tracked Pika origin from fixed-tip pivot-calibration poses."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.spatial.transform import Rotation


POSE_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")


@dataclass(frozen=True)
class PivotFit:
    pika_to_pivot: np.ndarray
    pivot_in_locator: np.ndarray
    residual_vectors: np.ndarray
    rank: int
    singular_values: np.ndarray

    @property
    def residual_norms(self) -> np.ndarray:
        return np.linalg.norm(self.residual_vectors, axis=1)

    @property
    def condition_number(self) -> float:
        if len(self.singular_values) == 0 or self.singular_values[-1] <= 0:
            return math.inf
        return float(self.singular_values[0] / self.singular_values[-1])


def fit_pivot(rotations: np.ndarray, translations: np.ndarray) -> PivotFit:
    """Solve ``R_i p_pika_to_pivot + t_i = p_locator_pivot`` by least squares."""
    rotations = np.asarray(rotations, dtype=np.float64)
    translations = np.asarray(translations, dtype=np.float64)
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3):
        raise ValueError(f"rotations must have shape (N, 3, 3), got {rotations.shape}")
    if translations.shape != (len(rotations), 3):
        raise ValueError(
            f"translations must have shape ({len(rotations)}, 3), got {translations.shape}"
        )
    if len(rotations) < 3:
        raise ValueError("At least three poses are required for pivot calibration")
    if not np.all(np.isfinite(rotations)) or not np.all(np.isfinite(translations)):
        raise ValueError("Pose arrays contain non-finite values")

    identity_blocks = np.broadcast_to(-np.eye(3), rotations.shape)
    design = np.concatenate([rotations, identity_blocks], axis=2).reshape(-1, 6)
    target = -translations.reshape(-1)
    solution, _, rank, singular_values = np.linalg.lstsq(design, target, rcond=None)
    pika_to_pivot = solution[:3]
    pivot_in_locator = solution[3:]
    predicted_pivots = np.einsum("nij,j->ni", rotations, pika_to_pivot) + translations
    residual_vectors = predicted_pivots - pivot_in_locator
    return PivotFit(
        pika_to_pivot=pika_to_pivot,
        pivot_in_locator=pivot_in_locator,
        residual_vectors=residual_vectors,
        rank=int(rank),
        singular_values=singular_values,
    )


def _timestamp(path: Path) -> float:
    try:
        value = float(path.stem)
    except ValueError as exc:
        raise ValueError(f"Pose filename is not a numeric timestamp: {path.name}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Pose filename has a non-finite timestamp: {path.name}")
    return value


def discover_pose_paths(pose_dir: Path, use_sync: bool = True) -> tuple[list[Path], str]:
    pose_dir = pose_dir.expanduser().resolve()
    if not pose_dir.is_dir():
        raise ValueError(f"Pose directory does not exist: {pose_dir}")

    sync_path = pose_dir / "sync.txt"
    if use_sync and sync_path.is_file():
        paths = []
        for line in sync_path.read_text(encoding="utf-8").splitlines():
            name = line.strip()
            if not name:
                continue
            path = Path(name)
            if not path.is_absolute():
                path = pose_dir / path
            if not path.is_file():
                raise ValueError(f"sync.txt references a missing pose: {path}")
            paths.append(path)
        source = str(sync_path)
    else:
        paths = sorted(pose_dir.glob("*.json"), key=_timestamp)
        source = f"all JSON files in {pose_dir}"

    if len(paths) < 3:
        raise ValueError(f"Need at least three pose files, found {len(paths)} from {source}")
    timestamps = np.asarray([_timestamp(path) for path in paths], dtype=np.float64)
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError(f"Pose timestamps are not strictly increasing in {source}")
    return paths, source


def load_pose_matrices(paths: Sequence[Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    timestamps = []
    rotations = []
    translations = []
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            values = np.asarray([float(data[key]) for key in POSE_KEYS], dtype=np.float64)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Cannot read Pika pose {path}: {exc}") from exc
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Pose contains non-finite values: {path}")
        timestamps.append(_timestamp(path))
        translations.append(values[:3])
        rotations.append(Rotation.from_euler("xyz", values[3:]).as_matrix())
    return (
        np.asarray(timestamps, dtype=np.float64),
        np.asarray(rotations, dtype=np.float64),
        np.asarray(translations, dtype=np.float64),
    )


def _error_stats_mm(residual_norms: np.ndarray) -> dict[str, float]:
    errors_mm = np.asarray(residual_norms, dtype=np.float64) * 1000.0
    return {
        "rms": float(np.sqrt(np.mean(np.square(errors_mm)))),
        "mean": float(np.mean(errors_mm)),
        "median": float(np.median(errors_mm)),
        "p95": float(np.percentile(errors_mm, 95)),
        "max": float(np.max(errors_mm)),
    }


def result_dict(
    fit: PivotFit,
    timestamps: np.ndarray,
    rotations: np.ndarray,
    translations: np.ndarray,
    source: str,
) -> dict:
    relative_rotations = rotations[0].T @ rotations
    angles_deg = np.rad2deg(Rotation.from_matrix(relative_rotations).magnitude())
    position_span_mm = np.ptp(translations, axis=0) * 1000.0
    residual_errors_mm = fit.residual_norms * 1000.0
    worst_indices = np.argsort(residual_errors_mm)[-5:][::-1]
    return {
        "source": source,
        "sample_count": int(len(timestamps)),
        "duration_sec": float(timestamps[-1] - timestamps[0]),
        "pika_to_fixed_pivot_m": fit.pika_to_pivot.tolist(),
        "pika_origin_from_fixed_pivot_m": (-fit.pika_to_pivot).tolist(),
        "fixed_pivot_in_locator_m": fit.pivot_in_locator.tolist(),
        "offset_magnitude_m": float(np.linalg.norm(fit.pika_to_pivot)),
        "residual_error_mm": _error_stats_mm(fit.residual_norms),
        "residual_outlier_counts": {
            "above_5_mm": int(np.count_nonzero(residual_errors_mm > 5.0)),
            "above_10_mm": int(np.count_nonzero(residual_errors_mm > 10.0)),
            "above_20_mm": int(np.count_nonzero(residual_errors_mm > 20.0)),
        },
        "worst_residual_samples": [
            {
                "timestamp": float(timestamps[index]),
                "seconds_from_start": float(timestamps[index] - timestamps[0]),
                "error_mm": float(residual_errors_mm[index]),
            }
            for index in worst_indices
        ],
        "residual_axis_rms_mm": (
            np.sqrt(np.mean(np.square(fit.residual_vectors), axis=0)) * 1000.0
        ).tolist(),
        "position_span_mm": position_span_mm.tolist(),
        "rotation_from_first_deg": {
            "median": float(np.median(angles_deg)),
            "max": float(np.max(angles_deg)),
        },
        "linear_system": {
            "rank": fit.rank,
            "condition_number": fit.condition_number,
            "singular_values": fit.singular_values.tolist(),
        },
        "pose_convention": "xyz metres + scipy extrinsic xyz Euler radians",
    }


def _format_vector(values: Sequence[float], scale: float = 1.0, precision: int = 3) -> str:
    return "[" + ", ".join(f"{float(value) * scale:.{precision}f}" for value in values) + "]"


def print_result(result: dict) -> None:
    error = result["residual_error_mm"]
    system = result["linear_system"]
    print(f"Source: {result['source']}")
    print(f"Samples: {result['sample_count']}; duration={result['duration_sec']:.3f} s")
    print(
        "Pika origin -> fixed pivot, expressed in Pika frame [mm]: "
        f"{_format_vector(result['pika_to_fixed_pivot_m'], scale=1000.0)}"
    )
    print(
        "Pika origin position relative to the fixed pivot [mm]: "
        f"{_format_vector(result['pika_origin_from_fixed_pivot_m'], scale=1000.0)}"
    )
    print(
        "Fixed pivot in locator frame [m]: "
        f"{_format_vector(result['fixed_pivot_in_locator_m'], precision=6)}"
    )
    print(f"Offset magnitude: {result['offset_magnitude_m'] * 1000.0:.3f} mm")
    print(
        "Residual tip error [mm]: "
        f"RMS={error['rms']:.3f}, mean={error['mean']:.3f}, "
        f"median={error['median']:.3f}, p95={error['p95']:.3f}, max={error['max']:.3f}"
    )
    print(
        "Residual axis RMS [x, y, z] [mm]: "
        f"{_format_vector(result['residual_axis_rms_mm'])}"
    )
    outliers = result["residual_outlier_counts"]
    print(
        "Residual outliers: "
        f">5 mm={outliers['above_5_mm']}, >10 mm={outliers['above_10_mm']}, "
        f">20 mm={outliers['above_20_mm']}"
    )
    print("Worst residual samples [seconds_from_start, timestamp, error_mm]:")
    for sample in result["worst_residual_samples"]:
        print(
            f"  {sample['seconds_from_start']:.3f}, "
            f"{sample['timestamp']:.6f}, {sample['error_mm']:.3f}"
        )
    print(
        "Recorded position span [x, y, z] [mm]: "
        f"{_format_vector(result['position_span_mm'])}"
    )
    rotation = result["rotation_from_first_deg"]
    print(
        "Rotation from first pose [deg]: "
        f"median={rotation['median']:.2f}, max={rotation['max']:.2f}"
    )
    print(f"Least-squares rank={system['rank']}/6; condition={system['condition_number']:.3f}")
    if system["rank"] < 6:
        print("WARNING: rotation coverage is degenerate; the pivot offset is not fully observable.")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pose_dir", type=Path, help="Directory containing timestamped Pika pose JSON files")
    parser.add_argument(
        "--all-json",
        action="store_true",
        help="Use every JSON file instead of sync.txt when sync.txt exists",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional output JSON path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        paths, source = discover_pose_paths(args.pose_dir, use_sync=not args.all_json)
        timestamps, rotations, translations = load_pose_matrices(paths)
        fit = fit_pivot(rotations, translations)
        result = result_dict(fit, timestamps, rotations, translations, source)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc

    print_result(result)
    if args.output is not None:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Result JSON: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
