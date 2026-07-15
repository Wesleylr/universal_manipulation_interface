#!/usr/bin/env python3
"""Summarize Pika uint16 depth PNG values using the training thresholds."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


DEFAULT_BINS_M = (0.03, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00, 1.20, 1.50)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Report value ranges and percentages for Pika depth PNG files."
    )
    parser.add_argument("inputs", nargs="+", type=Path, help="Depth PNG file(s) or directories")
    parser.add_argument("--depth-scale", type=float, default=1.0e-4, help="Meters per raw depth unit")
    parser.add_argument("--depth-min-m", type=float, default=0.03, help="Minimum valid training depth")
    parser.add_argument("--depth-max-m", type=float, default=1.5, help="Maximum valid training depth")
    parser.add_argument(
        "--bins-m",
        default=",".join(str(value) for value in DEFAULT_BINS_M),
        help="Comma-separated valid-depth histogram edges in meters",
    )
    return parser.parse_args()


def collect_paths(inputs: Iterable[Path]) -> list[Path]:
    paths: list[Path] = []
    for input_path in inputs:
        if input_path.is_dir():
            paths.extend(sorted(input_path.rglob("*.png")))
        elif input_path.is_file():
            paths.append(input_path)
        else:
            raise FileNotFoundError(input_path)
    if not paths:
        raise RuntimeError("No PNG files found")
    return paths


def read_depth(path: Path) -> np.ndarray:
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise RuntimeError(f"Failed to read depth image: {path}")
    if depth.ndim == 3:
        depth = depth[..., 0]
    if depth.ndim != 2:
        raise ValueError(f"Expected a 2D depth image, got {depth.shape} from {path}")
    return depth


def format_count(count: int, denominator: int) -> str:
    percentage = 100.0 * count / denominator if denominator else 0.0
    return f"{count:12,d}  {percentage:9.4f}%"


def main() -> None:
    args = parse_args()
    if args.depth_scale <= 0:
        raise ValueError("--depth-scale must be positive")
    if args.depth_min_m >= args.depth_max_m:
        raise ValueError("--depth-min-m must be smaller than --depth-max-m")

    paths = collect_paths(args.inputs)
    images = [read_depth(path) for path in paths]
    raw = np.concatenate([image.reshape(-1) for image in images])
    depth_m = raw.astype(np.float64) * args.depth_scale
    finite = np.isfinite(depth_m)
    raw_positive = raw > 0
    raw_not_saturated = raw < 65535
    valid = (
        finite
        & raw_positive
        & raw_not_saturated
        & (depth_m >= args.depth_min_m)
        & (depth_m <= args.depth_max_m)
    )

    non_finite = ~finite
    zero_or_negative = finite & ~raw_positive
    saturated = finite & (raw >= 65535)
    below_min = finite & raw_positive & raw_not_saturated & (depth_m < args.depth_min_m)
    above_max = finite & raw_positive & raw_not_saturated & (depth_m > args.depth_max_m)

    total = int(raw.size)
    valid_count = int(valid.sum())
    first = images[0]
    print(f"files:       {len(paths)}")
    print(f"first file:  {paths[0]}")
    print(f"first image: shape={first.shape}, dtype={first.dtype}")
    print(f"all pixels:  {total:,}")
    print(f"raw range:   [{raw.min()}, {raw.max()}]")
    print(f"meter range: [{depth_m.min():.6f}, {depth_m.max():.6f}]")

    print("\nValidity categories (percentage of all pixels)")
    print(f"{'category':<28} {'count':>12}  {'percentage':>10}")
    categories = (
        ("valid", valid),
        ("raw <= 0", zero_or_negative),
        ("0 < depth < min", below_min),
        ("depth > max", above_max),
        ("raw >= 65535", saturated),
        ("non-finite", non_finite),
    )
    for label, mask in categories:
        print(f"{label:<28} {format_count(int(mask.sum()), total)}")

    valid_depth = depth_m[valid]
    if valid_count == 0:
        print("\nNo valid depth pixels; skipping histogram and quantiles.")
        return

    requested_edges = [float(value) for value in args.bins_m.split(",") if value.strip()]
    inner_edges = [value for value in requested_edges if args.depth_min_m < value < args.depth_max_m]
    edges = np.asarray([args.depth_min_m, *sorted(set(inner_edges)), args.depth_max_m], dtype=np.float64)
    counts, _ = np.histogram(valid_depth, bins=edges)

    print("\nValid-depth histogram (percentage of valid and all pixels)")
    print(f"{'interval (m)':<22} {'count':>12}  {'% valid':>10}  {'% all':>10}")
    for index, count_value in enumerate(counts):
        right_bracket = "]" if index == len(counts) - 1 else ")"
        label = f"[{edges[index]:.2f}, {edges[index + 1]:.2f}{right_bracket}"
        pct_valid = 100.0 * int(count_value) / valid_count
        pct_all = 100.0 * int(count_value) / total
        print(f"{label:<22} {int(count_value):12,d}  {pct_valid:9.4f}%  {pct_all:9.4f}%")

    quantile_levels = np.asarray([0.0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1.0])
    quantiles = np.quantile(valid_depth, quantile_levels)
    print("\nValid-depth statistics (meters)")
    print(f"mean={valid_depth.mean():.6f}, std={valid_depth.std():.6f}")
    print(", ".join(f"p{int(level * 100):02d}={value:.6f}" for level, value in zip(quantile_levels, quantiles)))


if __name__ == "__main__":
    main()
