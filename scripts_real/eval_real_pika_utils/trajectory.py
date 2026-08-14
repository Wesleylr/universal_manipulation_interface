"""Shared Cartesian trajectory interpolation for Pika real-robot scripts."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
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
    """Interpolate waypoints and stream them through ``rm_movep_follow``.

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
            result = self.robot.follow_arm_to_pose(command_pose.tolist(), verbose=False)
            if result != 0:
                raise RuntimeError(f"rm_movep_follow failed with return code {result}")
            command_count += 1
            last_command_pose = command_pose
            if sample_time >= actual_end_time:
                completed = True
                break
            tick += self.control_period
            now = time.monotonic()
            if tick <= now:
                tick = now + self.control_period
            precise_wait(min(tick, actual_end_time), time_func=time.monotonic)

        self._last_command_pose = target_pose.copy() if completed else last_command_pose.copy()
        return TrajectoryExecution(
            requested_duration_sec=requested_duration,
            actual_duration_sec=actual_end_time - start_time,
            command_count=command_count,
            completed=completed,
        )


@dataclass
class _ThreadedTrajectoryRequest:
    kind: str
    pose: np.ndarray
    target_time: float | None = None
    duration: float | None = None
    done: threading.Event = field(default_factory=threading.Event)
    result: TrajectoryExecution | np.ndarray | None = None
    error: BaseException | None = None


class ThreadedPoseTrajectoryExecutor:
    """Run Cartesian interpolation in one fixed-rate arm command thread.

    The worker keeps resending the last commanded pose while idle, so logging,
    gripper I/O, and chunk-boundary work cannot interrupt ``rm_movep_follow``.
    """

    def __init__(
        self,
        robot: PikaRobot,
        command_hz: float = 125.0,
        max_pos_speed: float = 0.25,
        max_rot_speed: float = 0.6,
    ) -> None:
        self._executor = PoseTrajectoryExecutor(
            robot,
            command_hz=command_hz,
            max_pos_speed=max_pos_speed,
            max_rot_speed=max_rot_speed,
        )
        self._robot = robot
        self._requests: queue.Queue[_ThreadedTrajectoryRequest] = queue.Queue()
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._worker_error: BaseException | None = None
        self._active_request: _ThreadedTrajectoryRequest | None = None

    @property
    def command_hz(self) -> float:
        return self._executor.command_hz

    def start(self, pose: np.ndarray | None = None) -> np.ndarray:
        if self._thread is not None:
            raise RuntimeError("Arm follow thread has already been started")
        initial_pose = self._executor.reset(pose)
        self._thread = threading.Thread(
            target=self._run,
            name="realman-follow-thread",
            daemon=True,
        )
        self._thread.start()
        if not self._ready_event.wait(timeout=5.0):
            raise RuntimeError("Timed out starting the arm follow thread")
        self.raise_if_failed()
        return initial_pose

    def raise_if_failed(self) -> None:
        if self._worker_error is not None:
            raise RuntimeError("Arm follow thread failed") from self._worker_error

    def reset(self, pose: np.ndarray) -> np.ndarray:
        request = _ThreadedTrajectoryRequest(kind="reset", pose=np.asarray(pose, dtype=np.float64))
        return self._submit_and_wait(request)  # type: ignore[return-value]

    def execute_waypoint(
        self,
        target_pose: np.ndarray,
        *,
        target_time: float | None = None,
        duration: float | None = None,
    ) -> TrajectoryExecution:
        if (target_time is None) == (duration is None):
            raise ValueError("Supply exactly one of target_time or duration")
        request = _ThreadedTrajectoryRequest(
            kind="waypoint",
            pose=np.asarray(target_pose, dtype=np.float64),
            target_time=target_time,
            duration=duration,
        )
        return self._submit_and_wait(request)  # type: ignore[return-value]

    def close(self) -> None:
        if self._thread is None:
            return
        self._stop_event.set()
        self._thread.join()
        self._thread = None
        self.raise_if_failed()

    def _submit_and_wait(
        self,
        request: _ThreadedTrajectoryRequest,
    ) -> TrajectoryExecution | np.ndarray:
        if self._thread is None:
            raise RuntimeError("Arm follow thread has not been started")
        self.raise_if_failed()
        self._requests.put(request)
        while not request.done.wait(timeout=0.1):
            self.raise_if_failed()
        if request.error is not None:
            raise RuntimeError(f"Arm follow {request.kind} request failed") from request.error
        self.raise_if_failed()
        if request.result is None:
            raise RuntimeError(f"Arm follow {request.kind} request returned no result")
        return request.result

    def _run(self) -> None:
        next_tick = time.monotonic()
        first_command = True
        try:
            while not self._stop_event.is_set():
                try:
                    request = self._requests.get_nowait()
                except queue.Empty:
                    request = None

                if request is not None:
                    self._active_request = request
                    try:
                        if request.kind == "reset":
                            request.result = self._executor.reset(request.pose)
                        elif request.kind == "waypoint":
                            request.result = self._executor.execute_waypoint(
                                request.pose,
                                target_time=request.target_time,
                                duration=request.duration,
                            )
                        else:
                            raise RuntimeError(f"Unknown arm follow request: {request.kind}")
                    except BaseException as exc:
                        request.error = exc
                        raise
                    finally:
                        request.done.set()
                        self._active_request = None
                    next_tick = time.monotonic() + self._executor.control_period
                    precise_wait(next_tick, time_func=time.monotonic)
                    continue

                hold_pose = self._executor._last_command_pose
                if hold_pose is None:
                    raise RuntimeError("Arm follow thread has no hold pose")
                result = self._robot.follow_arm_to_pose(hold_pose.tolist(), verbose=False)
                if result != 0:
                    raise RuntimeError(f"rm_movep_follow failed with return code {result}")
                if first_command:
                    self._ready_event.set()
                    first_command = False

                next_tick += self._executor.control_period
                now = time.monotonic()
                if next_tick <= now:
                    next_tick = now + self._executor.control_period
                precise_wait(next_tick, time_func=time.monotonic)
        except BaseException as exc:
            self._worker_error = exc
            if self._active_request is not None:
                self._active_request.error = exc
                self._active_request.done.set()
            while True:
                try:
                    request = self._requests.get_nowait()
                except queue.Empty:
                    break
                request.error = exc
                request.done.set()
            self._ready_event.set()
