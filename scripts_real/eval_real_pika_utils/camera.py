"""Camera discovery and visualization helpers for Pika real evaluation."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import cv2
import numpy as np

if TYPE_CHECKING:
    from umi.real_world.pika_real_env import PikaRobot


def _video_index_from_path(path: Path):
    try:
        resolved = path.resolve()
    except FileNotFoundError:
        return None
    name = resolved.name
    if not name.startswith("video"):
        return None
    value = name[len("video"):]
    return int(value) if value.isdigit() else None


def _iter_fisheye_camera_candidates():
    """Return likely fisheye /dev/video indices, with non-RealSense USB cameras first."""
    seen = set()

    by_id = Path("/dev/v4l/by-id")
    if by_id.exists():
        links = sorted(by_id.iterdir(), key=lambda p: p.name)
        preferred = []
        fallback = []
        for link in links:
            lower = link.name.lower()
            if "realsense" in lower or "intel" in lower or "depth" in lower:
                continue
            idx = _video_index_from_path(link)
            if idx is None:
                continue
            item = (idx, str(link))
            if "video-index0" in lower or "index0" in lower:
                preferred.append(item)
            else:
                fallback.append(item)
        for idx, source in preferred + fallback:
            if idx not in seen:
                seen.add(idx)
                yield idx, source

    by_path = Path("/dev/v4l/by-path")
    if by_path.exists():
        for link in sorted(by_path.iterdir(), key=lambda p: p.name):
            lower = link.name.lower()
            if "video-index0" not in lower and "index0" not in lower:
                continue
            idx = _video_index_from_path(link)
            if idx is not None and idx not in seen:
                seen.add(idx)
                yield idx, str(link)

    for dev in sorted(Path("/dev").glob("video*"), key=lambda p: p.name):
        idx = _video_index_from_path(dev)
        if idx is not None and idx not in seen:
            seen.add(idx)
            yield idx, str(dev)


def detect_fisheye_camera_index(width: int, height: int, fps: int):
    errors = []
    for idx, source in _iter_fisheye_camera_candidates():
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        try:
            if not cap.isOpened():
                errors.append(f"{source} -> {idx}: open failed")
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
            cap.set(cv2.CAP_PROP_FPS, int(fps))
            ok, frame = cap.read()
            shape = None if frame is None else tuple(frame.shape)
            if ok and frame is not None:
                print(f"Auto-detected fisheye camera index {idx} from {source}, frame_shape={shape}")
                return idx
            errors.append(f"{source} -> {idx}: read failed, frame_shape={shape}")
        finally:
            cap.release()

    details = "\n".join(errors) if errors else "No /dev/video* candidates found."
    raise RuntimeError(f"Failed to auto-detect fisheye camera index. Candidates tried:\n{details}")


def _resize_vis_image(image: np.ndarray, target_width: int) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    height, width = image.shape[:2]
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image shape for visualization: {image.shape}")
    target_width = max(1, int(target_width))
    target_height = max(1, round(height * target_width / width))
    return cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_AREA)


def _draw_vis_label(image: np.ndarray, label: str) -> np.ndarray:
    image = image.copy()
    cv2.rectangle(image, (0, 0), (image.shape[1], 28), (0, 0, 0), thickness=-1)
    cv2.putText(
        image,
        label,
        (8, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        thickness=1,
        lineType=cv2.LINE_AA,
    )
    return image


def build_camera_visualization(camera_obs: dict, panel_width: int) -> np.ndarray:
    fisheye = _draw_vis_label(
        _resize_vis_image(camera_obs["images"]["fisheye"], panel_width),
        "fisheye / camera0_rgb",
    )
    realsense = _draw_vis_label(
        _resize_vis_image(camera_obs["images"]["realsense_color"], panel_width),
        "realsense color / camera1_rgb",
    )

    height = max(fisheye.shape[0], realsense.shape[0])
    width = fisheye.shape[1] + realsense.shape[1]
    vis = np.zeros((height, width, 3), dtype=np.uint8)
    vis[: fisheye.shape[0], : fisheye.shape[1]] = fisheye
    vis[: realsense.shape[0], fisheye.shape[1] :] = realsense
    return vis


def show_camera_visualization(
    camera_obs: dict,
    window_name: str,
    panel_width: int,
    key_handler: Callable[[int], bool] | None = None,
) -> bool:
    vis = build_camera_visualization(camera_obs, panel_width=panel_width)
    cv2.imshow(window_name, vis)
    key = cv2.waitKey(1) & 0xFF
    if key_handler is not None:
        key_handler(key)
        return key == 27
    return key in {ord("q"), 27}


def wait_with_camera_visualization(
    robot: PikaRobot,
    duration_sec: float,
    fisheye_timeout: float,
    window_name: str,
    panel_width: int,
    vis_fps: float,
    key_handler: Callable[[int], bool] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> bool:
    deadline = time.time() + max(0.0, float(duration_sec))
    period = 1.0 / max(1.0, float(vis_fps))
    while True:
        if should_stop is not None and should_stop():
            return False
        remaining = deadline - time.time()
        if remaining <= 0:
            return False
        if remaining < 0.02:
            time.sleep(remaining)
            return False
        camera_obs = robot.get_all_camera_observations(
            fisheye_timeout=max(0.02, min(float(fisheye_timeout), remaining))
        )
        if show_camera_visualization(
            camera_obs,
            window_name=window_name,
            panel_width=panel_width,
            key_handler=key_handler,
        ):
            return True
        remaining = deadline - time.time()
        if remaining > 0:
            time.sleep(min(period, remaining))
