#!/usr/bin/env python3
"""Real-machine evaluator for the Pika pick-place diffusion policy."""

from __future__ import annotations

import argparse
import json
import select
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import dill
import hydra
import numpy as np
import scipy.spatial.transform as st
import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parent.parent
DIFFUSION_POLICY_ROOT = REPO_ROOT / "diffusion_policy"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(DIFFUSION_POLICY_ROOT) not in sys.path:
    sys.path.insert(0, str(DIFFUSION_POLICY_ROOT))

from diffusion_policy.dataset.pika_pick_place_image_dataset import preprocess_pika_depth  # noqa: E402
from diffusion_policy.workspace.base_workspace import BaseWorkspace  # noqa: E402
from umi.real_world.pika_real_env import (  # noqa: E402
    DEFAULT_ARM_IP,
    DEFAULT_ARM_PORT,
    DEFAULT_CAMERA_FPS,
    DEFAULT_CAMERA_HEIGHT,
    DEFAULT_CAMERA_WIDTH,
    DEFAULT_FISHEYE_CAMERA_INDEX,
    DEFAULT_GRIPPER_PORT,
    DEFAULT_PIKA_SDK_ROOT,
    DEFAULT_REALSENSE_SERIAL_NUMBER,
    PikaRobot,
)


OmegaConf.register_new_resolver("eval", eval, replace=True)


DEFAULT_START_TCP_POSE = [0.269801, 0.073681, 0.350999, -2.747, 0.58, -2.567]


class InferencePauseController:
    """Handle q/r pause controls from a terminal or an OpenCV window."""

    def __init__(self):
        self._paused = threading.Event()
        self._reader_stop = threading.Event()
        self._reader_thread = None
        self._stdin_fd = None
        self._stdin_attrs = None

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    def handle_key(self, key: int | str | None) -> bool:
        """Process one key and return whether it changed the pause state."""
        if isinstance(key, int):
            if key < 0 or key > 255:
                return False
            key = chr(key)
        if not isinstance(key, str) or not key:
            return False

        key = key.lower()
        if key == "q" and not self._paused.is_set():
            self._paused.set()
            print("Inference paused. Press r to resume.", flush=True)
            return True
        if key == "r" and self._paused.is_set():
            self._paused.clear()
            print("Inference resumed.", flush=True)
            return True
        return False

    def start_terminal_listener(self):
        """Listen for q/r without requiring Enter when stdin is a terminal."""
        if not sys.stdin.isatty():
            print("Terminal q/r controls unavailable because stdin is not a TTY.")
            return

        try:
            import termios
            import tty

            self._stdin_fd = sys.stdin.fileno()
            self._stdin_attrs = termios.tcgetattr(self._stdin_fd)
            tty.setcbreak(self._stdin_fd)
        except (OSError, ValueError) as exc:
            print(f"Terminal q/r controls unavailable: {exc}")
            self._stdin_fd = None
            self._stdin_attrs = None
            return

        self._reader_thread = threading.Thread(
            target=self._read_terminal_keys,
            name="pika-eval-keyboard",
            daemon=True,
        )
        self._reader_thread.start()
        print("Keyboard controls: q pauses inference; r resumes inference.")

    def _read_terminal_keys(self):
        while not self._reader_stop.is_set():
            try:
                readable, _, _ = select.select([sys.stdin], [], [], 0.1)
            except (OSError, ValueError):
                return
            if not readable:
                continue
            try:
                key = sys.stdin.read(1)
            except (OSError, ValueError):
                return
            if not key:
                return
            self.handle_key(key)

    def wait_until_resumed(self, event_pump=None) -> tuple[float, bool]:
        """Wait while paused and return (paused_seconds, stop_requested)."""
        if not self._paused.is_set():
            return 0.0, False

        started_at = time.monotonic()
        while self._paused.is_set():
            if event_pump is not None:
                if event_pump():
                    return time.monotonic() - started_at, True
            else:
                time.sleep(0.05)
        return time.monotonic() - started_at, False

    def close(self):
        self._reader_stop.set()
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=0.2)
        if self._stdin_fd is not None and self._stdin_attrs is not None:
            try:
                import termios

                termios.tcsetattr(self._stdin_fd, termios.TCSADRAIN, self._stdin_attrs)
            except (OSError, ValueError):
                pass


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


# RealMan -> Pika frame rotation after the gripper remount:
#   Pika +x = RealMan TCP +z
#   Pika +y = RealMan TCP -y
#   Pika +z = RealMan TCP +x
# Pika origin is offset 15 cm along RealMan TCP +z from the RealMan TCP origin.
RM_TO_PIKA_ROT = np.array(
    [
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float32,
)
PIKA_TO_RM_ROT = RM_TO_PIKA_ROT.T
PIKA_ORIGIN_IN_RM = np.array([0.0, 0.0, 0.15], dtype=np.float32)


def load_policy(ckpt_path: Path, device: torch.device, output_dir: Path):
    payload = torch.load(open(ckpt_path, "rb"), pickle_module=dill, map_location="cpu")
    cfg = payload["cfg"]
    if "pretrained" in cfg.policy.obs_encoder:
        cfg.policy.obs_encoder.pretrained = False
    if "frozen" in cfg.policy.obs_encoder:
        cfg.policy.obs_encoder.frozen = False
    if "depth_pretrained" in cfg.policy.obs_encoder:
        cfg.policy.obs_encoder.depth_pretrained = False
    if "depth_frozen" in cfg.policy.obs_encoder:
        cfg.policy.obs_encoder.depth_frozen = False
    workspace_cls = hydra.utils.get_class(cfg._target_)
    workspace: BaseWorkspace = workspace_cls(cfg, output_dir=str(output_dir))
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)

    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    policy.to(device)
    policy.eval()
    return policy, cfg


def image_to_tensor(image_bgr: np.ndarray, shape) -> torch.Tensor:
    channels, height, width = [int(x) for x in shape]
    if channels != 3:
        raise ValueError(f"Only 3-channel RGB images are supported, got shape meta {shape}")
    image = cv2.resize(image_bgr, (width, height), interpolation=cv2.INTER_AREA)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = np.moveaxis(image, -1, 0).astype(np.float32) / 255.0
    return torch.from_numpy(image)


def depth_to_tensor(depth_raw: np.ndarray, meta: dict) -> torch.Tensor:
    depth_scale = float(meta.get("depth_scale", 1.0e-4))
    depth_min_m = float(meta.get("depth_min_m", 0.03))
    depth_max_m = float(meta.get("depth_max_m", 1.5))
    result = preprocess_pika_depth(
        depth_raw,
        shape=meta["shape"],
        depth_scale=depth_scale,
        depth_min_m=depth_min_m,
        depth_max_m=depth_max_m,
    )
    return torch.from_numpy(result)


def build_frame_transform(rotation: np.ndarray, target_origin_in_source: np.ndarray | None = None) -> np.ndarray:
    """Build a coordinate transform from source-frame coordinates to target-frame coordinates."""
    rotation = np.asarray(rotation, dtype=np.float32)
    tf = np.eye(4, dtype=np.float32)
    tf[:3, :3] = rotation
    if target_origin_in_source is not None:
        tf[:3, 3] = -rotation @ np.asarray(target_origin_in_source, dtype=np.float32)
    return tf


def transform_pose_mat(pose_mat: np.ndarray, frame_transform: np.ndarray) -> np.ndarray:
    frame_transform = np.asarray(frame_transform, dtype=np.float32)
    return frame_transform @ pose_mat @ np.linalg.inv(frame_transform)


def build_rm_to_pika_transform() -> np.ndarray:
    return build_frame_transform(RM_TO_PIKA_ROT, target_origin_in_source=PIKA_ORIGIN_IN_RM)


def build_pika_to_rm_transform() -> np.ndarray:
    return np.linalg.inv(build_rm_to_pika_transform()).astype(np.float32)


def mat_to_rot6d(mat: np.ndarray) -> np.ndarray:
    batch_shape = mat.shape[:-2]
    return mat[..., :2, :3].copy().reshape(batch_shape + (6,)).astype(np.float32)


def mat_to_pose10d(mat: np.ndarray) -> np.ndarray:
    return np.concatenate([mat[..., :3, 3], mat_to_rot6d(mat[..., :3, :3])], axis=-1).astype(np.float32)


def normalize_vectors(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norm, eps)


def rot6d_to_mat(rot6d: np.ndarray) -> np.ndarray:
    rot6d = np.asarray(rot6d, dtype=np.float32)
    a1 = rot6d[..., :3]
    a2 = rot6d[..., 3:6]
    b1 = normalize_vectors(a1)
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = normalize_vectors(b2)
    b3 = np.cross(b1, b2, axis=-1)
    return np.stack((b1, b2, b3), axis=-2).astype(np.float32)


def pose10d_to_mat(pose10d: np.ndarray) -> np.ndarray:
    pose10d = np.asarray(pose10d, dtype=np.float32)
    mat = np.zeros(pose10d.shape[:-1] + (4, 4), dtype=np.float32)
    mat[..., :3, :3] = rot6d_to_mat(pose10d[..., 3:9])
    mat[..., :3, 3] = pose10d[..., :3]
    mat[..., 3, 3] = 1.0
    return mat


def relative_mat_to_delta_pose(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    pose = np.zeros(6, dtype=np.float32)
    pose[:3] = mat[:3, 3]
    pose[3:6] = st.Rotation.from_matrix(mat[:3, :3]).as_rotvec()
    return pose


def model_action_to_pose7d(action: np.ndarray) -> np.ndarray:
    """Convert raw policy [xyz, rot6d, gripper] to [xyz, rotvec, gripper]."""
    action = np.asarray(action, dtype=np.float32)
    pose7d = np.zeros(7, dtype=np.float32)
    pose7d[:6] = relative_mat_to_delta_pose(pose10d_to_mat(action[:9]))
    pose7d[6] = action[9]
    return pose7d


def select_executable_action_window(
    action_pred: np.ndarray,
    n_obs_steps: int,
    n_action_steps: int,
) -> tuple[np.ndarray, int]:
    """Select future actions after the observation-aligned action prefix."""
    action_pred = np.asarray(action_pred)
    if action_pred.ndim != 2:
        raise ValueError(f"Expected action prediction with shape [T, D], got {action_pred.shape}")
    if n_obs_steps < 1:
        raise ValueError(f"n_obs_steps must be positive, got {n_obs_steps}")
    if n_action_steps < 1:
        raise ValueError(f"n_action_steps must be positive, got {n_action_steps}")

    # Dataset actions start at the first observation frame. Therefore the
    # action aligned with the latest observation is at n_obs_steps - 1, and
    # execution should start there. For n_obs_steps=2 this selects action[1:].
    start = n_obs_steps - 1
    if start >= len(action_pred):
        raise ValueError(
            f"Action prediction is too short for n_obs_steps={n_obs_steps}: "
            f"prediction length is {len(action_pred)}"
        )
    end = min(start + n_action_steps, len(action_pred))
    return action_pred[start:end], start


def select_gripper_command(
    action_seq: np.ndarray,
    action_idx: int,
    advance_steps: int,
) -> tuple[float, int]:
    """Select a gripper command from a future executable action frame.

    The final available action is reused when the requested look-ahead extends
    beyond the policy action window.
    """
    action_seq = np.asarray(action_seq)
    if action_seq.ndim != 2 or action_seq.shape[-1] != 10:
        raise ValueError(f"Expected executable actions with shape [T, 10], got {action_seq.shape}")
    if not 0 <= action_idx < len(action_seq):
        raise IndexError(f"action_idx {action_idx} is outside executable action window of length {len(action_seq)}")
    if advance_steps < 0:
        raise ValueError(f"advance_steps must be non-negative, got {advance_steps}")

    gripper_action_idx = min(action_idx + advance_steps, len(action_seq) - 1)
    return float(action_seq[gripper_action_idx, 9]), gripper_action_idx


def format_float_list(values: np.ndarray, precision: int = 5) -> str:
    return "[" + ", ".join(f"{float(value):.{precision}f}" for value in values) + "]"


def delta_pose_to_relative_mat(delta_pose: np.ndarray) -> np.ndarray:
    delta_pose = np.asarray(delta_pose, dtype=np.float32)
    mat = np.eye(4, dtype=np.float32)
    mat[:3, :3] = st.Rotation.from_rotvec(delta_pose[3:6]).as_matrix()
    mat[:3, 3] = delta_pose[:3]
    return mat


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
    pause_controller: InferencePauseController | None = None,
) -> bool:
    vis = build_camera_visualization(camera_obs, panel_width=panel_width)
    cv2.imshow(window_name, vis)
    key = cv2.waitKey(1) & 0xFF
    if pause_controller is not None:
        pause_controller.handle_key(key)
    return key == 27


def wait_with_camera_visualization(
    robot: PikaRobot,
    duration_sec: float,
    fisheye_timeout: float,
    window_name: str,
    panel_width: int,
    vis_fps: float,
    pause_controller: InferencePauseController | None = None,
) -> tuple[bool, float]:
    deadline = time.monotonic() + max(0.0, float(duration_sec))
    period = 1.0 / max(1.0, float(vis_fps))
    paused_seconds = 0.0

    def pump_camera_events() -> bool:
        key = cv2.waitKey(50) & 0xFF
        if pause_controller is not None:
            pause_controller.handle_key(key)
        return key == 27

    while True:
        if pause_controller is not None:
            paused_for, stop_requested = pause_controller.wait_until_resumed(pump_camera_events)
            paused_seconds += paused_for
            deadline += paused_for
            if stop_requested:
                return True, paused_seconds

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False, paused_seconds
        if remaining < 0.02:
            time.sleep(remaining)
            return False, paused_seconds
        camera_obs = robot.get_all_camera_observations(fisheye_timeout=max(0.02, min(float(fisheye_timeout), remaining)))
        if show_camera_visualization(
            camera_obs,
            window_name=window_name,
            panel_width=panel_width,
            pause_controller=pause_controller,
        ):
            return True, paused_seconds
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(period, remaining))


def capture_raw_observation(
    robot: PikaRobot,
    shape_meta: dict,
    fisheye_timeout: float,
    return_camera_obs: bool = False,
):
    camera_obs = robot.get_all_camera_observations(fisheye_timeout=fisheye_timeout)
    arm_pose = np.asarray(robot.get_current_arm_pose(), dtype=np.float32)
    arm_pose_mat = robot.arm_pose_to_matrix(arm_pose)
    gripper_distance = np.asarray([robot.get_gripper_distance()], dtype=np.float32)

    obs = {}
    for key, meta in shape_meta["obs"].items():
        obs_type = meta.get("type", "low_dim")
        if obs_type == "rgb":
            if key in {"fisheye_camera", "camera0_rgb"}:
                image = camera_obs["images"]["fisheye"]
            elif key in {"front_camera", "camera1_rgb"}:
                image = camera_obs["images"]["realsense_color"]
            else:
                raise ValueError(f"Unsupported rgb obs key: {key}")
            obs[key] = image_to_tensor(image, meta["shape"])
        elif obs_type == "depth":
            if key in {"camera1_depth", "front_depth", "realsense_depth"}:
                depth = camera_obs["depth"]["realsense"]
            else:
                raise ValueError(f"Unsupported depth obs key: {key}")
            obs[key] = depth_to_tensor(depth, meta)
        elif obs_type != "low_dim":
            raise ValueError(f"Unsupported obs type for {key}: {obs_type}")
    obs["_rm_tcp_pose"] = torch.from_numpy(arm_pose)
    obs["_rm_tcp_pose_mat"] = torch.from_numpy(arm_pose_mat.astype(np.float32))
    obs["_gripper_distance"] = torch.from_numpy(gripper_distance)
    if return_camera_obs:
        return obs, camera_obs
    return obs


def build_policy_obs_batch(
    history: dict[str, deque],
    shape_meta: dict,
    device: torch.device,
    rm_to_pika_transform: np.ndarray,
    start_rm_tcp_pose_mat: np.ndarray | None = None,
):
    rm_tcp_pose_mats = torch.stack(list(history["_rm_tcp_pose_mat"]), dim=0).numpy().astype(np.float32)
    gripper_distances = torch.stack(list(history["_gripper_distance"]), dim=0).numpy().astype(np.float32).reshape(-1, 1)
    rm_rel_pose_mat = np.linalg.inv(rm_tcp_pose_mats[-1]) @ rm_tcp_pose_mats
    pika_rel_pose_mat = transform_pose_mat(rm_rel_pose_mat, rm_to_pika_transform)
    pose10d = mat_to_pose10d(pika_rel_pose_mat)
    wrt_start_pose10d = None
    if start_rm_tcp_pose_mat is not None:
        rm_wrt_start_pose_mat = np.linalg.inv(np.asarray(start_rm_tcp_pose_mat, dtype=np.float32)) @ rm_tcp_pose_mats
        pika_wrt_start_pose_mat = transform_pose_mat(rm_wrt_start_pose_mat, rm_to_pika_transform)
        wrt_start_pose10d = mat_to_pose10d(pika_wrt_start_pose_mat)

    obs_batch = {}
    for key, meta in shape_meta["obs"].items():
        obs_type = meta.get("type", "low_dim")
        if obs_type in {"rgb", "depth"}:
            obs_batch[key] = torch.stack(list(history[key]), dim=0).unsqueeze(0).to(device)
        elif obs_type == "low_dim":
            if key in {"robot_eef_pos", "robot0_eef_pos"}:
                value = pose10d[:, :3]
            elif key in {"robot_eef_rot_axis_angle", "robot0_eef_rot_axis_angle"}:
                value = pose10d[:, 3:9]
            elif key in {"robot_eef_rot_axis_angle_wrt_start", "robot0_eef_rot_axis_angle_wrt_start"}:
                if wrt_start_pose10d is None:
                    raise ValueError(f"{key} requires start_rm_tcp_pose_mat")
                value = wrt_start_pose10d[:, 3:9]
            elif key in {"gripper_width", "gripper_distance", "robot0_gripper_width"}:
                value = gripper_distances
            else:
                raise ValueError(f"Unsupported low_dim obs key: {key}")
            obs_batch[key] = torch.from_numpy(value.astype(np.float32)).unsqueeze(0).to(device)
        else:
            raise ValueError(f"Unsupported obs type for {key}: {obs_type}")
    return obs_batch


def clip_pika_relative_action_mat(
    rel_action_mat: np.ndarray,
    max_translation: float,
    max_rotation: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pika_delta_pose = relative_mat_to_delta_pose(rel_action_mat)
    clipped_delta_pose = pika_delta_pose.copy()
    clipped_delta_pose[:3] = np.clip(clipped_delta_pose[:3], -max_translation, max_translation)
    clipped_delta_pose[3:6] = np.clip(clipped_delta_pose[3:6], -max_rotation, max_rotation)
    clipped_rel_action_mat = delta_pose_to_relative_mat(clipped_delta_pose)
    return clipped_rel_action_mat, pika_delta_pose, clipped_delta_pose


def relative_action_to_target_pose(
    action: np.ndarray,
    base_rm_pose: np.ndarray,
    robot: PikaRobot,
    max_translation: float,
    max_rotation: float,
    pika_to_rm_transform: np.ndarray,
) -> tuple[np.ndarray, float, dict]:
    action = np.asarray(action, dtype=np.float32)
    if action.shape[-1] != 10:
        raise ValueError(f"Expected UMI-style 10D action, got shape {action.shape}")
    pika_rel_action_mat = pose10d_to_mat(action[:9])
    clipped_pika_rel_action_mat, pika_delta_pose, clipped_pika_delta_pose = clip_pika_relative_action_mat(
        pika_rel_action_mat,
        max_translation=max_translation,
        max_rotation=max_rotation,
    )
    rm_rel_action_mat = transform_pose_mat(clipped_pika_rel_action_mat, pika_to_rm_transform)
    rm_delta_pose = robot.arm_matrix_to_pose(rm_rel_action_mat)
    target_pose = robot.apply_arm_delta_pose(base_rm_pose, rm_delta_pose)
    debug = {
        "pika_delta_pose": pika_delta_pose.astype(np.float32),
        "clipped_pika_delta_pose": clipped_pika_delta_pose.astype(np.float32),
        "rm_delta_pose": rm_delta_pose.astype(np.float32),
    }
    return target_pose.astype(np.float32), float(action[9]), debug


def append_obs(history: dict[str, deque], obs: dict, n_obs_steps: int):
    for key, value in obs.items():
        if key not in history:
            history[key] = deque(maxlen=n_obs_steps)
        history[key].append(value)


def obs_history_length(history: dict[str, deque]) -> int:
    if not history:
        return 0
    lengths = {len(values) for values in history.values()}
    if len(lengths) != 1:
        raise RuntimeError(f"Observation history keys have inconsistent lengths: {sorted(lengths)}")
    return lengths.pop()


def execute_target_pose(
    robot: PikaRobot,
    target_pose: np.ndarray,
    gripper_distance_m: float,
    arm_speed: int,
    arm_blocking: bool,
    arm_command_mode: str,
):
    robot.set_gripper_distance(float(gripper_distance_m))
    target_pose_list = target_pose.astype(float).tolist()
    if arm_command_mode == "movel":
        robot.move_arm_to_pose(target_pose_list, speed=arm_speed, block=arm_blocking)
    elif arm_command_mode == "follow":
        result = robot.follow_arm_to_pose(target_pose_list)
        if result != 0:
            raise RuntimeError(f"rm_movep_follow failed with return code {result}")
    else:
        raise ValueError(f"Unsupported arm command mode: {arm_command_mode}")


def tcp_pose_error(robot: PikaRobot, current_pose: np.ndarray, target_pose: np.ndarray) -> tuple[float, float]:
    current_pose = np.asarray(current_pose, dtype=np.float32)
    target_pose = np.asarray(target_pose, dtype=np.float32)
    pos_error = float(np.linalg.norm(current_pose[:3] - target_pose[:3]))

    current_mat = robot.arm_pose_to_matrix(current_pose)
    target_mat = robot.arm_pose_to_matrix(target_pose)
    rot_delta = target_mat[:3, :3].T @ current_mat[:3, :3]
    rot_error = float(st.Rotation.from_matrix(rot_delta).magnitude())
    return pos_error, rot_error


def wait_until_tcp_near_target(
    robot: PikaRobot,
    target_pose: np.ndarray,
    pos_tol_m: float,
    rot_tol_rad: float,
    timeout_sec: float,
    poll_sec: float,
    arm_command_mode: str,
) -> dict:
    target_pose = np.asarray(target_pose, dtype=np.float32)
    deadline = time.time() + max(0.0, float(timeout_sec))
    poll_sec = max(0.01, float(poll_sec))
    attempts = 0
    last_pose = None
    last_pos_error = None
    last_rot_error = None

    while True:
        attempts += 1
        if arm_command_mode == "follow":
            result = robot.follow_arm_to_pose(target_pose.astype(float).tolist(), verbose=False)
            if result != 0:
                raise RuntimeError(f"rm_movep_follow failed while waiting for TCP target, return code {result}")

        current_pose = np.asarray(robot.get_current_arm_pose(verbose=False), dtype=np.float32)
        pos_error, rot_error = tcp_pose_error(robot, current_pose, target_pose)
        last_pose = current_pose
        last_pos_error = pos_error
        last_rot_error = rot_error

        if pos_error <= pos_tol_m and rot_error <= rot_tol_rad:
            return {
                "reached": True,
                "attempts": attempts,
                "pos_error_m": pos_error,
                "rot_error_rad": rot_error,
                "current_pose": current_pose.tolist(),
            }
        if time.time() >= deadline:
            return {
                "reached": False,
                "attempts": attempts,
                "pos_error_m": last_pos_error,
                "rot_error_rad": last_rot_error,
                "current_pose": None if last_pose is None else last_pose.tolist(),
            }
        time.sleep(poll_sec)


def _is_clipped(original: np.ndarray, clipped: np.ndarray) -> bool:
    return not np.allclose(original, clipped, rtol=1e-5, atol=1e-6)


def execute_pika_axis_test(
    robot: PikaRobot,
    axis: str,
    distance_m: float,
    arm_speed: int,
    pika_to_rm_transform: np.ndarray,
    arm_blocking: bool,
):
    current_pose = np.asarray(robot.get_current_arm_pose(), dtype=np.float32)
    pika_delta_pose = np.zeros(6, dtype=np.float32)
    axis_to_index = {"x": 0, "y": 1, "z": 2}
    pika_delta_pose[axis_to_index[axis]] = float(distance_m)

    pika_rel_mat = delta_pose_to_relative_mat(pika_delta_pose)
    rm_rel_mat = transform_pose_mat(pika_rel_mat, pika_to_rm_transform)
    rm_delta_pose = robot.arm_matrix_to_pose(rm_rel_mat)
    target_pose = robot.apply_arm_delta_pose(current_pose, rm_delta_pose)

    direction = "+" if distance_m >= 0 else "-"
    print(f"Test mode: moving along Pika {direction}{axis} by {abs(distance_m):.4f} m")
    print(f"Current RM TCP pose: {current_pose.tolist()}")
    print(f"Pika delta pose: {pika_delta_pose.tolist()}")
    print(f"RM relative xyz from Pika {direction}{axis}: {rm_rel_mat[:3, 3].astype(np.float32).tolist()}")
    print(f"RM delta pose for rm_algo_pose_move: {rm_delta_pose.tolist()}")
    print(f"Target RM TCP pose: {target_pose.tolist()}")
    robot.move_arm_to_pose(target_pose.astype(float).tolist(), speed=arm_speed, block=arm_blocking)


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Evaluate a trained Pika real-robot checkpoint.")
    parser.add_argument("--checkpoint", "-c", type=Path, default=None, help="Path to diffusion_policy .ckpt")
    parser.add_argument("--output-dir", type=Path, default=Path("pika_real_eval_output"))
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--load-only", action="store_true", help="Only load the checkpoint/policy; do not initialize hardware")
    parser.add_argument(
        "--test-pika-x",
        action="store_true",
        help="Move the arm once by +1 cm along the Pika +x axis, then exit. Does not load a checkpoint.",
    )
    parser.add_argument(
        "--test-pika-y",
        action="store_true",
        help="Move the arm once by +1 cm along the Pika +y axis, then exit. Does not load a checkpoint.",
    )
    parser.add_argument(
        "--test-pika-z",
        action="store_true",
        help="Move the arm once by +1 cm along the Pika +z axis, then exit. Does not load a checkpoint.",
    )
    parser.add_argument("--test-distance", type=float, default=0.01, help="Pika axis test distance in meters")
    parser.add_argument("--num-inference-steps", type=int, default=None, help="Override policy diffusion inference steps")
    parser.add_argument("--execute", action="store_true", help="Actually execute arm/gripper actions. Default is dry-run.")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--control-hz", type=float, default=5.0)
    parser.add_argument(
        "--exec-action-steps",
        type=int,
        default=8,
        help="How many future actions to execute per policy call after skipping the observation-aligned prefix",
    )
    parser.add_argument(
        "--gripper-advance-steps",
        type=int,
        default=0,
        help=(
            "Use the gripper target from this many future executable action frames. "
            "0 preserves synchronized arm/gripper commands; the final target is reused at the window end."
        ),
    )
    parser.add_argument("--arm-ip", default=DEFAULT_ARM_IP)
    parser.add_argument("--arm-port", type=int, default=DEFAULT_ARM_PORT)
    parser.add_argument("--arm-speed", type=int, default=15)
    parser.add_argument(
        "--arm-command-mode",
        choices=["movel", "follow"],
        default="movel",
        help="Arm command API for policy actions. 'movel' keeps the existing rm_movel path; 'follow' uses rm_movep_follow.",
    )
    parser.add_argument(
        "--arm-blocking",
        action="store_true",
        help="Use blocking rm_movel calls for policy/test actions. Ignored when --arm-command-mode=follow.",
    )
    parser.add_argument(
        "--wait-before-obs",
        dest="wait_before_obs",
        action="store_true",
        default=False,
        help="After each 5 Hz action tick, wait until TCP is near the target before adding the next observation.",
    )
    parser.add_argument(
        "--no-wait-before-obs",
        dest="wait_before_obs",
        action="store_false",
        help="Do not add an extra TCP wait after each 5 Hz action tick (default).",
    )
    parser.add_argument("--tcp-pos-tol", type=float, default=0.005, help="TCP wait position tolerance in meters.")
    parser.add_argument("--tcp-rot-tol", type=float, default=0.0872665, help="TCP wait rotation tolerance in radians.")
    parser.add_argument("--tcp-wait-timeout-sec", type=float, default=2.0, help="Max TCP wait time before sampling obs anyway.")
    parser.add_argument("--tcp-wait-poll-sec", type=float, default=0.05, help="TCP wait polling interval in seconds.")
    parser.add_argument(
        "--start-tcp-pose",
        type=float,
        nargs=6,
        default=DEFAULT_START_TCP_POSE,
        metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
        help="Absolute TCP pose used by --move-to-start before eval.",
    )
    parser.add_argument("--move-to-start", action="store_true", help="Move to --start-tcp-pose before eval.")
    parser.add_argument("--gripper-port", default=DEFAULT_GRIPPER_PORT)
    parser.add_argument("--camera-width", type=int, default=DEFAULT_CAMERA_WIDTH)
    parser.add_argument("--camera-height", type=int, default=DEFAULT_CAMERA_HEIGHT)
    parser.add_argument("--camera-fps", type=int, default=DEFAULT_CAMERA_FPS)
    parser.add_argument("--fisheye-index", type=int, default=None, help=f"Fisheye OpenCV camera index. Auto-detect if omitted; legacy default is {DEFAULT_FISHEYE_CAMERA_INDEX}.")
    parser.add_argument("--realsense-serial", default=DEFAULT_REALSENSE_SERIAL_NUMBER)
    parser.add_argument("--camera-warmup-frames", type=int, default=10)
    parser.add_argument("--fisheye-timeout", type=float, default=5.0)
    parser.add_argument("--visualize-cameras", action="store_true", help="Show live fisheye and RealSense color frames during inference.")
    parser.add_argument("--camera-vis-panel-width", type=int, default=480, help="Display width for each camera panel.")
    parser.add_argument("--camera-vis-fps", type=float, default=15.0, help="Camera visualization refresh rate while waiting between actions.")
    parser.add_argument("--camera-vis-window", default="Pika real eval cameras")
    parser.add_argument("--pika-sdk-root", type=Path, default=DEFAULT_PIKA_SDK_ROOT)
    parser.add_argument("--max-translation", type=float, default=0.5, help="Per-step Pika local xyz clip in meters")
    parser.add_argument("--max-rotation", type=float, default=0.5, help="Per-step Pika local rotvec component clip in radians")
    parser.add_argument("--gripper-min", type=float, default=0.0, help="Gripper lower clip in meters")
    parser.add_argument("--gripper-max", type=float, default=0.10, help="Gripper upper clip in meters")
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.gripper_advance_steps < 0:
        parser.error("--gripper-advance-steps must be non-negative")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rm_to_pika_transform = build_rm_to_pika_transform()
    pika_to_rm_transform = build_pika_to_rm_transform()

    test_axes = [axis for axis, enabled in (("x", args.test_pika_x), ("y", args.test_pika_y), ("z", args.test_pika_z)) if enabled]
    if len(test_axes) > 1:
        parser.error("Use only one of --test-pika-x, --test-pika-y, or --test-pika-z")
    if test_axes:
        robot = PikaRobot(
            arm_ip=args.arm_ip,
            arm_port=args.arm_port,
            gripper_port=args.gripper_port,
            pika_sdk_root=args.pika_sdk_root,
            arm_speed=args.arm_speed,
        )
        try:
            robot.start(connect_arm=True, connect_gripper=False, connect_cameras=False)
            execute_pika_axis_test(
                robot,
                axis=test_axes[0],
                distance_m=args.test_distance,
                arm_speed=args.arm_speed,
                pika_to_rm_transform=pika_to_rm_transform,
                arm_blocking=args.arm_blocking,
            )
        finally:
            robot.close()
        return 0

    if args.checkpoint is None:
        parser.error("--checkpoint is required unless an axis test mode is used")

    device = torch.device(args.device)
    policy, cfg = load_policy(args.checkpoint, device=device, output_dir=args.output_dir)
    if args.num_inference_steps is not None:
        policy.num_inference_steps = int(args.num_inference_steps)
    shape_meta = OmegaConf.to_container(cfg.task.shape_meta, resolve=True)
    n_obs_steps = int(
        getattr(
            cfg,
            "n_obs_steps",
            max(int(meta.get("horizon", 1)) for meta in shape_meta["obs"].values()),
        )
    )
    dt = 1.0 / float(args.control_hz)

    if args.load_only:
        print(f"Loaded checkpoint: {args.checkpoint}")
        print(f"device: {device}")
        print(f"n_obs_steps: {n_obs_steps}")
        print(f"shape_meta: {json.dumps(shape_meta, indent=2)}")
        return 0

    log_path = args.output_dir / f"real_eval_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    history: dict[str, deque] = {}

    if args.fisheye_index is None:
        args.fisheye_index = detect_fisheye_camera_index(
            width=args.camera_width,
            height=args.camera_height,
            fps=args.camera_fps,
        )
    else:
        print(f"Using fisheye camera index {args.fisheye_index}")

    robot = PikaRobot(
        arm_ip=args.arm_ip,
        arm_port=args.arm_port,
        gripper_port=args.gripper_port,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        camera_fps=args.camera_fps,
        fisheye_camera_index=args.fisheye_index,
        realsense_serial_number=args.realsense_serial,
        pika_sdk_root=args.pika_sdk_root,
        arm_speed=args.arm_speed,
    )
    pause_controller = InferencePauseController()

    try:
        robot.start(
            connect_arm=True,
            connect_gripper=True,
            connect_cameras=True,
            enable_gripper=True,
            camera_warmup_frames=args.camera_warmup_frames,
            fisheye_timeout=args.fisheye_timeout,
        )
        pause_controller.start_terminal_listener()
        if args.execute and args.move_to_start:
            print(f"Move to start TCP pose before eval: {args.start_tcp_pose}")
            robot.move_arm_to_pose(args.start_tcp_pose, speed=args.arm_speed, block=True)
        start_rm_tcp_pose = np.asarray(robot.get_current_arm_pose(verbose=False), dtype=np.float32)
        start_rm_tcp_pose_mat = robot.arm_pose_to_matrix(start_rm_tcp_pose)

        mode = "EXECUTE" if args.execute else "DRY-RUN"
        arm_mode = args.arm_command_mode
        if args.arm_command_mode == "movel":
            arm_mode += "/BLOCKING" if args.arm_blocking else "/NON-BLOCKING"
        elif args.arm_blocking:
            print("WARNING: --arm-blocking is ignored when --arm-command-mode=follow")
        print(f"Starting real eval in {mode} mode ({arm_mode} arm commands). Log: {log_path}")

        camera_window_created = False

        def pump_camera_events() -> bool:
            if not camera_window_created:
                time.sleep(0.05)
                return False
            key = cv2.waitKey(50) & 0xFF
            pause_controller.handle_key(key)
            return key == 27

        def wait_if_paused() -> tuple[float, bool]:
            return pause_controller.wait_until_resumed(
                pump_camera_events if args.visualize_cameras else None
            )

        def capture_history_observation() -> tuple[bool, float]:
            nonlocal camera_window_created
            paused_seconds = 0.0
            while True:
                paused_for, stop = wait_if_paused()
                paused_seconds += paused_for
                if stop:
                    return True, paused_seconds

                if args.visualize_cameras:
                    obs, camera_obs = capture_raw_observation(
                        robot,
                        shape_meta,
                        args.fisheye_timeout,
                        return_camera_obs=True,
                    )
                    if not camera_window_created:
                        cv2.namedWindow(args.camera_vis_window, cv2.WINDOW_NORMAL)
                        camera_window_created = True
                    stop = show_camera_visualization(
                        camera_obs,
                        window_name=args.camera_vis_window,
                        panel_width=args.camera_vis_panel_width,
                        pause_controller=pause_controller,
                    )
                else:
                    obs = capture_raw_observation(robot, shape_meta, args.fisheye_timeout)
                    stop = False
                if stop:
                    return True, paused_seconds

                paused_for, stop = wait_if_paused()
                paused_seconds += paused_for
                if stop:
                    return True, paused_seconds
                # A pause that began while the observation was being captured means
                # the frame is stale after resume, so capture a fresh one instead.
                if paused_for > 0.0 or pause_controller.paused:
                    continue
                append_obs(history, obs, n_obs_steps=n_obs_steps)
                return False, paused_seconds

        def wait_until_control_deadline(deadline: float) -> tuple[bool, float]:
            while True:
                paused_for, stop = wait_if_paused()
                deadline += paused_for
                if stop:
                    return True, deadline

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False, deadline
                if args.visualize_cameras:
                    stop, paused_for = wait_with_camera_visualization(
                        robot,
                        duration_sec=remaining,
                        fisheye_timeout=args.fisheye_timeout,
                        window_name=args.camera_vis_window,
                        panel_width=args.camera_vis_panel_width,
                        vis_fps=args.camera_vis_fps,
                        pause_controller=pause_controller,
                    )
                    return stop, deadline + paused_for
                # Poll at 20 Hz so a terminal q press takes effect promptly.
                time.sleep(min(0.05, remaining))

        print(f"Filling observation history with {n_obs_steps} real samples at {args.control_hz:.3f} Hz")
        history_deadline = time.monotonic()
        for history_idx in range(n_obs_steps):
            stop_requested, paused_for = capture_history_observation()
            history_deadline += paused_for
            if stop_requested:
                print("Camera visualization exit requested while filling observation history.")
                return 0
            if history_idx < n_obs_steps - 1:
                history_deadline += dt
                stop_requested, history_deadline = wait_until_control_deadline(history_deadline)
                if stop_requested:
                    print("Camera visualization exit requested while filling observation history.")
                    return 0
        if obs_history_length(history) != n_obs_steps:
            raise RuntimeError(
                f"Failed to fill observation history: expected {n_obs_steps}, "
                f"got {obs_history_length(history)}"
            )

        with log_path.open("w", encoding="utf-8") as f:
            for step_idx in range(args.max_steps):
                stop_requested = False
                _, stop_requested = wait_if_paused()
                if stop_requested:
                    print("Camera visualization exit requested; stopping eval loop.")
                    break
                obs_batch = build_policy_obs_batch(
                    history,
                    shape_meta,
                    device=device,
                    rm_to_pika_transform=rm_to_pika_transform,
                    start_rm_tcp_pose_mat=start_rm_tcp_pose_mat,
                )

                with torch.no_grad():
                    result = policy.predict_action(obs_batch)
                full_action_seq = result.get("action_pred", result["action"])[0].detach().cpu().numpy()
                action_seq, model_action_start_idx = select_executable_action_window(
                    full_action_seq,
                    n_obs_steps=n_obs_steps,
                    n_action_steps=args.exec_action_steps,
                )
                n_exec = len(action_seq)
                base_rm_pose = history["_rm_tcp_pose"][-1].numpy().astype(np.float32)

                executed = []
                action_deadline = time.monotonic()
                for action_idx in range(n_exec):
                    paused_for, stop_requested = wait_if_paused()
                    action_deadline += paused_for
                    if stop_requested:
                        print("Camera visualization exit requested; stopping eval loop.")
                        break
                    raw_action = action_seq[action_idx]
                    model_action_idx = model_action_start_idx + action_idx
                    gripper_distance, gripper_action_idx = select_gripper_command(
                        action_seq,
                        action_idx=action_idx,
                        advance_steps=args.gripper_advance_steps,
                    )
                    gripper_model_action_idx = model_action_start_idx + gripper_action_idx
                    model_pose7d = model_action_to_pose7d(raw_action)
                    print(
                        f"step={step_idx} action_idx={action_idx} model_action_idx={model_action_idx} "
                        f"model_output_xyz_rotvec_gripper={format_float_list(model_pose7d)} "
                        f"gripper_source_model_action_idx={gripper_model_action_idx} "
                        f"gripper_command={gripper_distance:.5f}"
                    )
                    target_pose, _, action_debug = relative_action_to_target_pose(
                        raw_action,
                        base_rm_pose,
                        robot=robot,
                        max_translation=args.max_translation,
                        max_rotation=args.max_rotation,
                        pika_to_rm_transform=pika_to_rm_transform,
                    )
                    clipped_gripper = float(np.clip(gripper_distance, args.gripper_min, args.gripper_max))
                    if _is_clipped(action_debug["pika_delta_pose"], action_debug["clipped_pika_delta_pose"]):
                        print(
                            f"WARNING: step={step_idx} action_idx={action_idx} "
                            f"pika_delta clipped from {action_debug['pika_delta_pose'].tolist()} "
                            f"to {action_debug['clipped_pika_delta_pose'].tolist()}"
                        )
                    if not np.isclose(gripper_distance, clipped_gripper, rtol=1e-5, atol=1e-6):
                        print(
                            f"WARNING: step={step_idx} action_idx={action_idx} "
                            f"gripper clipped from {gripper_distance:.4f} to {clipped_gripper:.4f}"
                        )

                    # Do not issue an arm/gripper command if q was pressed while
                    # the target was being prepared.
                    paused_for, stop_requested = wait_if_paused()
                    action_deadline += paused_for
                    if stop_requested:
                        print("Camera visualization exit requested; stopping eval loop.")
                        break
                    if args.execute:
                        execute_target_pose(
                            robot,
                            target_pose,
                            clipped_gripper,
                            arm_speed=args.arm_speed,
                            arm_blocking=args.arm_blocking,
                            arm_command_mode=args.arm_command_mode,
                        )
                    action_record = {
                        "model_action_idx": model_action_idx,
                        "raw_action": raw_action.tolist(),
                        "target_pose": target_pose.tolist(),
                        "pika_delta_pose": action_debug["pika_delta_pose"].tolist(),
                        "clipped_pika_delta_pose": action_debug["clipped_pika_delta_pose"].tolist(),
                        "rm_delta_pose": action_debug["rm_delta_pose"].tolist(),
                        "gripper_source_model_action_idx": gripper_model_action_idx,
                        "gripper_advance_steps": args.gripper_advance_steps,
                        "gripper_raw": gripper_distance,
                        "gripper": clipped_gripper,
                    }

                    action_deadline += dt
                    stop_requested, action_deadline = wait_until_control_deadline(action_deadline)
                    if stop_requested:
                        print("Camera visualization exit requested; stopping eval loop.")
                        stop_requested = True
                        executed.append(action_record)
                        break

                    if args.execute and args.wait_before_obs:
                        tcp_wait = wait_until_tcp_near_target(
                            robot,
                            target_pose,
                            pos_tol_m=args.tcp_pos_tol,
                            rot_tol_rad=args.tcp_rot_tol,
                            timeout_sec=args.tcp_wait_timeout_sec,
                            poll_sec=args.tcp_wait_poll_sec,
                            arm_command_mode=args.arm_command_mode,
                        )
                        action_record["tcp_wait"] = tcp_wait
                        print(
                            f"[tcp-wait] step={step_idx} action_idx={action_idx} "
                            f"reached={tcp_wait['reached']} "
                            f"pos_err_mm={tcp_wait['pos_error_m'] * 1000.0:.2f} "
                            f"rot_err_deg={np.rad2deg(tcp_wait['rot_error_rad']):.2f} "
                            f"attempts={tcp_wait['attempts']}"
                        )

                    stop_requested, paused_for = capture_history_observation()
                    action_deadline += paused_for
                    if stop_requested:
                        print("Camera visualization exit requested; stopping eval loop.")
                    action_record["history_length"] = obs_history_length(history)
                    executed.append(action_record)
                    if stop_requested:
                        break

                record = {
                    "step": step_idx,
                    "timestamp": time.time(),
                    "execute": bool(args.execute),
                    "arm_blocking": bool(args.arm_blocking),
                    "arm_command_mode": args.arm_command_mode,
                    "wait_before_obs": bool(args.wait_before_obs),
                    "actions": executed,
                }
                f.write(json.dumps(record) + "\n")
                f.flush()

                if stop_requested:
                    break
    finally:
        pause_controller.close()
        if args.visualize_cameras:
            try:
                cv2.destroyWindow(args.camera_vis_window)
            except cv2.error:
                pass
        robot.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
