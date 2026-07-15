#!/usr/bin/env python3
"""Back-project one Pika depth PNG into PLY files at multiple depth scales."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("depth_png", type=Path, help="16-bit Pika depth PNG")
    parser.add_argument("camera_config", type=Path, help="Camera config.json containing K and D")
    parser.add_argument(
        "--scales",
        type=float,
        nargs="+",
        default=(1.0e-3, 1.0e-4),
        help="Depth scales in meters per raw unit",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/pika_depth_scale_compare"))
    parser.add_argument("--min-depth-m", type=float, default=0.03)
    parser.add_argument("--max-depth-m", type=float, default=1.5)
    parser.add_argument(
        "--keep-all-depths",
        action="store_true",
        help="Keep every raw value in (0, 65535), ignoring metric depth limits",
    )
    parser.add_argument(
        "--ignore-distortion",
        action="store_true",
        help="Use K directly instead of correcting the config's distortion coefficients",
    )
    parser.add_argument(
        "--ascii",
        action="store_true",
        help="Write larger ASCII PLY files instead of binary little-endian PLY",
    )
    return parser.parse_args()


def load_camera_config(path: Path) -> tuple[np.ndarray, np.ndarray, str, int, int]:
    with path.open("r", encoding="utf-8") as file:
        config = json.load(file)
    camera_matrix = np.asarray(config["K"], dtype=np.float64).reshape(3, 3)
    distortion = np.asarray(config.get("D", []), dtype=np.float64)
    distortion_model = str(config.get("distortion_model", "plumb_bob"))
    return camera_matrix, distortion, distortion_model, int(config["width"]), int(config["height"])


def read_depth(path: Path) -> np.ndarray:
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise RuntimeError(f"Failed to read depth image: {path}")
    if depth.ndim == 3:
        depth = depth[..., 0]
    if depth.ndim != 2:
        raise ValueError(f"Expected a 2D depth image, got {depth.shape}")
    return depth


def make_normalized_rays(
    height: int,
    width: int,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    distortion_model: str,
    correct_distortion: bool,
) -> np.ndarray:
    pixel_x, pixel_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    pixels = np.stack((pixel_x, pixel_y), axis=-1).reshape(-1, 1, 2)

    if correct_distortion and distortion.size and np.any(distortion != 0):
        if distortion_model in {"plumb_bob", "rational_polynomial"}:
            normalized = cv2.undistortPoints(pixels, camera_matrix, distortion)
        elif distortion_model in {"equidistant", "fisheye"}:
            normalized = cv2.fisheye.undistortPoints(
                pixels,
                camera_matrix,
                distortion.reshape(-1, 1),
            )
        else:
            raise ValueError(f"Unsupported distortion model: {distortion_model}")
        return normalized.reshape(height, width, 2).astype(np.float32)

    fx = float(camera_matrix[0, 0])
    fy = float(camera_matrix[1, 1])
    cx = float(camera_matrix[0, 2])
    cy = float(camera_matrix[1, 2])
    return np.stack(((pixel_x - cx) / fx, (pixel_y - cy) / fy), axis=-1).astype(np.float32)


def back_project(
    raw_depth: np.ndarray,
    rays: np.ndarray,
    scale: float,
    min_depth_m: float,
    max_depth_m: float,
    keep_all_depths: bool,
) -> tuple[np.ndarray, np.ndarray]:
    depth_m = raw_depth.astype(np.float32) * np.float32(scale)
    mask = (raw_depth > 0) & (raw_depth < 65535) & np.isfinite(depth_m)
    if not keep_all_depths:
        mask &= (depth_m >= min_depth_m) & (depth_m <= max_depth_m)

    z = depth_m[mask]
    xy = rays[mask] * z[:, None]
    points = np.column_stack((xy, z)).astype(np.float32)
    return points, mask


def write_ply(path: Path, points: np.ndarray, ascii_format: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if ascii_format:
        header = (
            "ply\n"
            "format ascii 1.0\n"
            f"element vertex {len(points)}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "end_header\n"
        )
        with path.open("w", encoding="ascii") as file:
            file.write(header)
            np.savetxt(file, points, fmt="%.7g %.7g %.7g")
        return

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
    ).encode("ascii")
    little_endian_points = np.asarray(points, dtype="<f4", order="C")
    with path.open("wb") as file:
        file.write(header)
        little_endian_points.tofile(file)


def value_tag(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def main() -> None:
    args = parse_args()
    if any(scale <= 0 for scale in args.scales):
        raise ValueError("All --scales values must be positive")
    if not args.keep_all_depths and args.min_depth_m >= args.max_depth_m:
        raise ValueError("--min-depth-m must be smaller than --max-depth-m")

    raw_depth = read_depth(args.depth_png)
    camera_matrix, distortion, distortion_model, config_width, config_height = load_camera_config(
        args.camera_config
    )
    height, width = raw_depth.shape
    if (width, height) != (config_width, config_height):
        raise ValueError(
            f"Depth image is {width}x{height}, but camera config is {config_width}x{config_height}"
        )

    rays = make_normalized_rays(
        height=height,
        width=width,
        camera_matrix=camera_matrix,
        distortion=distortion,
        distortion_model=distortion_model,
        correct_distortion=not args.ignore_distortion,
    )
    clip_tag = "all" if args.keep_all_depths else f"{value_tag(args.min_depth_m)}-{value_tag(args.max_depth_m)}m"

    print(f"depth:       {args.depth_png}")
    print(f"intrinsics:  {args.camera_config}")
    print(f"image:       {width}x{height}, dtype={raw_depth.dtype}")
    print(f"distortion:  {distortion_model}, corrected={not args.ignore_distortion}")
    print(f"raw range:   [{raw_depth.min()}, {raw_depth.max()}]")

    for scale in args.scales:
        points, mask = back_project(
            raw_depth=raw_depth,
            rays=rays,
            scale=scale,
            min_depth_m=args.min_depth_m,
            max_depth_m=args.max_depth_m,
            keep_all_depths=args.keep_all_depths,
        )
        output_path = args.output_dir / (
            f"{args.depth_png.stem}_scale_{value_tag(scale)}_clip_{clip_tag}.ply"
        )
        write_ply(output_path, points, ascii_format=args.ascii)

        print(f"\nscale:       {scale:g} m/raw")
        print(f"points:      {len(points):,} ({100.0 * mask.mean():.4f}% of pixels)")
        if len(points):
            xyz_min = points.min(axis=0)
            xyz_max = points.max(axis=0)
            print(f"xyz min (m): {xyz_min.tolist()}")
            print(f"xyz max (m): {xyz_max.tolist()}")
        print(f"output:      {output_path.resolve()}")


if __name__ == "__main__":
    main()
