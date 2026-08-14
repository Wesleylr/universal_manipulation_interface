"""Robot command and target-wait helpers for Pika real evaluation."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import scipy.spatial.transform as st

from scripts_real.eval_real_pika_utils.geometry import delta_pose_to_relative_mat, transform_pose_mat
from scripts_real.eval_real_pika_utils.trajectory import PoseTrajectoryExecutor, TrajectoryExecution
from umi.real_world.pika_real_env import PikaRobot


def execute_target_pose(
    robot: PikaRobot,
    trajectory_executor: PoseTrajectoryExecutor,
    target_pose: np.ndarray,
    gripper_distance_m: float,
    target_time: float,
    should_stop: Callable[[], bool] | None = None,
) -> TrajectoryExecution:
    robot.set_gripper_distance(float(gripper_distance_m))
    return trajectory_executor.execute_waypoint(
        target_pose,
        target_time=target_time,
        should_stop=should_stop,
    )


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
    should_stop: Callable[[], bool] | None = None,
) -> dict:
    target_pose = np.asarray(target_pose, dtype=np.float32)
    deadline = time.time() + max(0.0, float(timeout_sec))
    poll_sec = max(0.01, float(poll_sec))
    attempts = 0
    last_pose = None
    last_pos_error = None
    last_rot_error = None

    while True:
        if should_stop is not None and should_stop():
            return {
                "reached": False,
                "interrupted": True,
                "attempts": attempts,
                "pos_error_m": float("nan") if last_pos_error is None else last_pos_error,
                "rot_error_rad": float("nan") if last_rot_error is None else last_rot_error,
                "current_pose": None if last_pose is None else last_pose.tolist(),
            }
        attempts += 1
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
                "interrupted": False,
                "attempts": attempts,
                "pos_error_m": pos_error,
                "rot_error_rad": rot_error,
                "current_pose": current_pose.tolist(),
            }
        if time.time() >= deadline:
            return {
                "reached": False,
                "interrupted": False,
                "attempts": attempts,
                "pos_error_m": last_pos_error,
                "rot_error_rad": last_rot_error,
                "current_pose": None if last_pose is None else last_pose.tolist(),
            }
        time.sleep(poll_sec)


def is_clipped(original: np.ndarray, clipped: np.ndarray) -> bool:
    return not np.allclose(original, clipped, rtol=1e-5, atol=1e-6)


def execute_pika_axis_test(
    robot: PikaRobot,
    trajectory_executor: PoseTrajectoryExecutor,
    axis: str,
    distance_m: float,
    pika_to_rm_transform: np.ndarray,
    duration: float,
) -> TrajectoryExecution:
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
    trajectory_executor.reset(current_pose)
    return trajectory_executor.execute_waypoint(target_pose, duration=duration)
