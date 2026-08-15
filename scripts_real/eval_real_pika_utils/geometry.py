"""Coordinate transforms and action conversion for Pika real evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.spatial.transform as st

if TYPE_CHECKING:
    from umi.real_world.pika_real_env import PikaRobot


# RealMan -> Pika frame rotation, calibrated to match pika_manip's current
# PikaRealManInterpolationController mounting convention:
#   Pika +x = RealMan TCP +z
#   Pika +y = RealMan TCP -y
#   Pika +z = RealMan TCP +x
# Pivot calibration from episode25, using a fixed pivot at
# [0, 0, 188] mm in the RealMan TCP frame, places the tracked Pika origin at
# [6.40483, -17.96124, 171.87513] mm in that frame.
RM_TO_PIKA_ROT = np.array(
    [
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float32,
)
PIKA_TO_RM_ROT = RM_TO_PIKA_ROT.T
PIKA_ORIGIN_IN_RM = np.array(
    [0.00640483, 0.055, 0.17187513],
    dtype=np.float32,
)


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


def format_float_list(values: np.ndarray, precision: int = 5) -> str:
    return "[" + ", ".join(f"{float(value):.{precision}f}" for value in values) + "]"


def delta_pose_to_relative_mat(delta_pose: np.ndarray) -> np.ndarray:
    delta_pose = np.asarray(delta_pose, dtype=np.float32)
    mat = np.eye(4, dtype=np.float32)
    mat[:3, :3] = st.Rotation.from_rotvec(delta_pose[3:6]).as_matrix()
    mat[:3, 3] = delta_pose[:3]
    return mat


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
