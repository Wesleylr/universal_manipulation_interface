"""Shared Cartesian trajectory interpolation for Pika real-robot scripts."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np
import scipy.spatial.transform as st

from umi.common.pose_trajectory_interpolator import PoseTrajectoryInterpolator
from umi.common.precise_sleep import precise_wait

if TYPE_CHECKING:
    from umi.real_world.pika_real_env import PikaRobot


def _euler_pose_to_rotvec_pose(pose: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (6,):
        raise ValueError(f"Expected a 6D RealMan TCP pose, got {pose.shape}")
    result = pose.copy()
    result[3:] = st.Rotation.from_euler("xyz", pose[3:]).as_rotvec()
    return result


def _rotvec_pose_to_euler_pose(pose: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64)
    result = pose.copy()
    result[3:] = st.Rotation.from_rotvec(pose[3:]).as_euler("xyz")
    return result


@dataclass(frozen=True)
class TrajectoryExecution:
    requested_duration_sec: float
    actual_duration_sec: float
    command_count: int
    completed: bool = True


class PoseTrajectoryExecutor:
    """Interpolate waypoints and stream them through ``rm_movep_canfd``.

    Translation is piecewise linear and orientation uses quaternion Slerp,
    matching the interpolation controller used by the reference Pika env.
    """

    def __init__(
        self,
        robot: PikaRobot,
        command_hz: float = 125.0,
        max_pos_speed: float = 0.25,
        max_rot_speed: float = 0.6,
    ) -> None:
        if command_hz <= 0:
            raise ValueError(f"command_hz must be positive, got {command_hz}")
        if max_pos_speed <= 0:
            raise ValueError(f"max_pos_speed must be positive, got {max_pos_speed}")
        if max_rot_speed <= 0:
            raise ValueError(f"max_rot_speed must be positive, got {max_rot_speed}")
        self.robot = robot
        self.command_hz = float(command_hz)
        self.max_pos_speed = float(max_pos_speed)
        self.max_rot_speed = float(max_rot_speed)
        self._last_command_pose: np.ndarray | None = None

    @property
    def control_period(self) -> float:
        return 1.0 / self.command_hz

    def reset(self, pose: np.ndarray | None = None) -> np.ndarray:
        if pose is None:
            pose = self.robot.get_current_arm_pose(verbose=False)
        pose = np.asarray(pose, dtype=np.float64)
        if pose.shape != (6,):
            raise ValueError(f"Expected a 6D RealMan TCP pose, got {pose.shape}")
        self._last_command_pose = pose.copy()
        return self._last_command_pose.copy()

    def execute_waypoint(
        self,
        target_pose: np.ndarray,
        *,
        target_time: float | None = None,
        duration: float | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> TrajectoryExecution:
        """Synchronously stream one waypoint.

        ``target_time`` uses the ``time.monotonic()`` clock. Exactly one of
        ``target_time`` and ``duration`` is required. Speed limits can extend
        the requested duration, so the target pose is never truncated.
        """
        if (target_time is None) == (duration is None):
            raise ValueError("Supply exactly one of target_time or duration")
        target_pose = np.asarray(target_pose, dtype=np.float64)
        if target_pose.shape != (6,):
            raise ValueError(f"Expected a 6D RealMan TCP pose, got {target_pose.shape}")
        if self._last_command_pose is None:
            self.reset()

        start_time = time.monotonic()
        if duration is not None:
            if duration < 0:
                raise ValueError(f"duration must be non-negative, got {duration}")
            requested_end_time = start_time + float(duration)
        else:
            requested_end_time = float(target_time)
        requested_duration = max(0.0, requested_end_time - start_time)

        start_pose = _euler_pose_to_rotvec_pose(self._last_command_pose)
        target_interp_pose = _euler_pose_to_rotvec_pose(target_pose)
        trajectory = PoseTrajectoryInterpolator(
            times=np.asarray([start_time]),
            poses=np.asarray([start_pose]),
        ).drive_to_waypoint(
            pose=target_interp_pose,
            time=max(requested_end_time, start_time + self.control_period),
            curr_time=start_time,
            max_pos_speed=self.max_pos_speed,
            max_rot_speed=self.max_rot_speed,
        )
        actual_end_time = float(trajectory.times[-1])

        command_count = 0
        completed = False
        last_command_pose = self._last_command_pose.copy()
        tick = start_time
        while True:
            if should_stop is not None and should_stop():
                break
            now = time.monotonic()
            sample_time = min(now, actual_end_time)
            command_pose = _rotvec_pose_to_euler_pose(trajectory(sample_time))
            result = self.robot.stream_arm_to_pose(command_pose.tolist(), verbose=False)
            if result != 0:
                raise RuntimeError(f"rm_movep_canfd failed with return code {result}")
            command_count += 1
            last_command_pose = command_pose
            if sample_time >= actual_end_time:
                completed = True
                break
            tick += self.control_period
            precise_wait(min(tick, actual_end_time), time_func=time.monotonic)

        self._last_command_pose = target_pose.copy() if completed else last_command_pose.copy()
        return TrajectoryExecution(
            requested_duration_sec=requested_duration,
            actual_duration_sec=actual_end_time - start_time,
            command_count=command_count,
            completed=completed,
        )
