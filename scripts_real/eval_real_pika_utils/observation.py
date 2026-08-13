"""Policy loading and observation preprocessing for Pika real evaluation."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import dill
import hydra
import numpy as np
import torch

from diffusion_policy.dataset.pika_pick_place_image_dataset import preprocess_pika_depth
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from scripts_real.eval_real_pika_utils.geometry import mat_to_pose10d, transform_pose_mat

if TYPE_CHECKING:
    from umi.real_world.pika_real_env import PikaRobot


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
    gripper_distances = (
        torch.stack(list(history["_gripper_distance"]), dim=0).numpy().astype(np.float32).reshape(-1, 1)
    )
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
