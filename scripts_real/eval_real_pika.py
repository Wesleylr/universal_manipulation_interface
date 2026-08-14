#!/usr/bin/env python3
"""Real-machine evaluator for the Pika pick-place diffusion policy."""

from __future__ import annotations

import argparse
import json
import logging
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
from umi.common.pose_trajectory_interpolator import PoseTrajectoryInterpolator  # noqa: E402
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


def _realman_euler_pose_to_interp_pose(pose: np.ndarray) -> np.ndarray:
    """Convert RealMan xyz-Euler TCP pose to xyz-rotation-vector form."""
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (6,):
        raise ValueError(f"Expected RealMan TCP pose with shape (6,), got {pose.shape}")
    interp_pose = pose.copy()
    interp_pose[3:] = st.Rotation.from_euler("xyz", pose[3:]).as_rotvec()
    return interp_pose


def _interp_pose_to_realman_euler_pose(pose: np.ndarray) -> np.ndarray:
    """Convert xyz-rotation-vector interpolation pose back to RealMan format."""
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (6,):
        raise ValueError(f"Expected interpolation pose with shape (6,), got {pose.shape}")
    realman_pose = pose.copy()
    realman_pose[3:] = st.Rotation.from_rotvec(pose[3:]).as_euler("xyz")
    return realman_pose


class RealmanFollowTrajectoryController:
    """Stream linear-position/SLERP-orientation targets through movep-follow."""

    def __init__(
        self,
        robot: PikaRobot,
        frequency: float = 125.0,
        max_pos_speed: float = 0.25,
        max_rot_speed: float = 0.6,
    ):
        if frequency <= 0:
            raise ValueError(f"frequency must be positive, got {frequency}")
        if max_pos_speed <= 0:
            raise ValueError(f"max_pos_speed must be positive, got {max_pos_speed}")
        if max_rot_speed <= 0:
            raise ValueError(f"max_rot_speed must be positive, got {max_rot_speed}")
        self.robot = robot
        self.frequency = float(frequency)
        self.max_pos_speed = float(max_pos_speed)
        self.max_rot_speed = float(max_rot_speed)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = None
        self._pose_interp = None
        self._last_waypoint_time = None
        self._failure = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_running:
            return
        current_pose = np.asarray(self.robot.get_current_arm_pose(verbose=False), dtype=np.float64)
        current_time = time.monotonic()
        with self._lock:
            self._pose_interp = PoseTrajectoryInterpolator(
                times=np.asarray([current_time], dtype=np.float64),
                poses=np.asarray([_realman_euler_pose_to_interp_pose(current_pose)]),
            )
            self._last_waypoint_time = current_time
            self._failure = None
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="RealmanFollowTrajectoryController",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)
        self._thread = None

    def raise_if_failed(self) -> None:
        with self._lock:
            failure = self._failure
        if failure is not None:
            raise RuntimeError("RealMan follow trajectory thread failed") from failure

    def schedule_waypoint(self, pose: np.ndarray, target_time: float) -> float:
        """Add a RealMan TCP waypoint and return its speed-limited arrival time."""
        self.raise_if_failed()
        if not self.is_running:
            raise RuntimeError("RealMan follow trajectory controller is not running")
        target_pose = _realman_euler_pose_to_interp_pose(pose)
        target_time = float(target_time)
        if not np.isfinite(target_time):
            raise ValueError(f"target_time must be finite, got {target_time}")

        current_time = time.monotonic() + 1.0 / self.frequency
        # Unlike the batched UMI environment, this script must still execute a
        # target if Python-side preparation made its nominal deadline stale.
        target_time = max(target_time, current_time + 1.0 / self.frequency)
        with self._lock:
            self._pose_interp = self._pose_interp.schedule_waypoint(
                pose=target_pose,
                time=target_time,
                max_pos_speed=self.max_pos_speed,
                max_rot_speed=self.max_rot_speed,
                curr_time=current_time,
                last_waypoint_time=self._last_waypoint_time,
            )
            # Keep the requested timestamp, matching the original UMI controller.
            self._last_waypoint_time = target_time
            return float(self._pose_interp.times[-1])

    def drive_to_waypoint(self, pose: np.ndarray, duration: float = 0.0) -> float:
        """Replace the future trajectory with a speed-limited move from now."""
        self.raise_if_failed()
        if not self.is_running:
            raise RuntimeError("RealMan follow trajectory controller is not running")
        if duration < 0 or not np.isfinite(duration):
            raise ValueError(f"duration must be a non-negative finite number, got {duration}")
        target_pose = _realman_euler_pose_to_interp_pose(pose)
        current_time = time.monotonic() + 1.0 / self.frequency
        requested_time = current_time + max(float(duration), 1.0 / self.frequency)
        with self._lock:
            self._pose_interp = self._pose_interp.drive_to_waypoint(
                pose=target_pose,
                time=requested_time,
                curr_time=current_time,
                max_pos_speed=self.max_pos_speed,
                max_rot_speed=self.max_rot_speed,
            )
            self._last_waypoint_time = requested_time
            return float(self._pose_interp.times[-1])

    def _run(self) -> None:
        period = 1.0 / self.frequency
        next_time = time.monotonic()
        try:
            while not self._stop_event.is_set():
                now = time.monotonic()
                with self._lock:
                    command_interp_pose = self._pose_interp(now)
                command_pose = _interp_pose_to_realman_euler_pose(command_interp_pose)
                result = self.robot.follow_arm_to_pose(command_pose.tolist(), verbose=False)
                if result != 0:
                    raise RuntimeError(f"rm_movep_follow failed with return code {result}")

                next_time += period
                remaining = next_time - time.monotonic()
                if remaining > 0:
                    self._stop_event.wait(remaining)
                elif remaining < -period:
                    next_time = time.monotonic()
        except BaseException as exc:
            with self._lock:
                self._failure = exc
            self._stop_event.set()


class GraspPositiveXRule:
    """Drop positive Pika-x arm motions for a fixed window after grasp detection."""

    def __init__(
        self,
        block_steps: int = 20,
        min_grasp_width: float = 0.005,
        max_grasp_width: float = 0.04,
    ):
        if block_steps < 0:
            raise ValueError(f"block_steps must be non-negative, got {block_steps}")
        if min_grasp_width < 0 or not np.isfinite(min_grasp_width):
            raise ValueError(
                f"min_grasp_width must be a non-negative finite number, got {min_grasp_width}"
            )
        if max_grasp_width <= min_grasp_width or not np.isfinite(max_grasp_width):
            raise ValueError(
                "max_grasp_width must be finite and greater than min_grasp_width, "
                f"got {max_grasp_width} <= {min_grasp_width}"
            )
        self.block_steps = int(block_steps)
        self.min_grasp_width = float(min_grasp_width)
        self.max_grasp_width = float(max_grasp_width)
        self.reset()

    def reset(self) -> None:
        self._was_grasping = False
        self._remaining_steps = 0

    @property
    def remaining_steps(self) -> int:
        return self._remaining_steps

    def evaluate(
        self,
        measured_gripper_width: float,
        pika_delta_x: float,
        enabled: bool,
    ) -> dict:
        measured_gripper_width = float(measured_gripper_width)
        pika_delta_x = float(pika_delta_x)
        if not np.isfinite(measured_gripper_width):
            raise ValueError(
                f"measured_gripper_width must be finite, got {measured_gripper_width}"
            )
        if not np.isfinite(pika_delta_x):
            raise ValueError(f"pika_delta_x must be finite, got {pika_delta_x}")

        grasping = (
            self.min_grasp_width
            <= measured_gripper_width
            < self.max_grasp_width
        )
        grasp_started = bool(enabled and grasping and not self._was_grasping)
        if grasp_started:
            self._remaining_steps = self.block_steps

        remaining_before = self._remaining_steps if enabled else 0
        dropped = bool(enabled and remaining_before > 0 and pika_delta_x > 0.0)
        if enabled and self._remaining_steps > 0:
            # Dropped actions still consume one protected policy action step.
            self._remaining_steps -= 1
        elif not enabled:
            self._remaining_steps = 0

        self._was_grasping = bool(grasping) if enabled else False
        return {
            "enabled": bool(enabled),
            "measured_gripper_width": measured_gripper_width,
            "grasping": grasping,
            "grasp_started": grasp_started,
            "pika_delta_x": pika_delta_x,
            "remaining_steps_before": remaining_before,
            "remaining_steps_after": self._remaining_steps,
            "dropped": dropped,
            "reason": (
                "grasp_positive_pika_x_blocked"
                if dropped
                else None
            ),
        }


class CurrentYZSafetyRule:
    """Remove negative RealMan-z motion from lower-y/lower-z targets."""

    @staticmethod
    def evaluate(
        current_tcp_pose: np.ndarray,
        target_tcp_pose: np.ndarray,
        enabled: bool,
    ) -> dict:
        current_tcp_pose = np.asarray(current_tcp_pose, dtype=np.float64)
        target_tcp_pose = np.asarray(target_tcp_pose, dtype=np.float64)
        if current_tcp_pose.shape != (6,):
            raise ValueError(
                f"current_tcp_pose must have shape (6,), got {current_tcp_pose.shape}"
            )
        if target_tcp_pose.shape != (6,):
            raise ValueError(
                f"target_tcp_pose must have shape (6,), got {target_tcp_pose.shape}"
            )
        if not np.all(np.isfinite(current_tcp_pose)):
            raise ValueError("current_tcp_pose must contain only finite values")
        if not np.all(np.isfinite(target_tcp_pose)):
            raise ValueError("target_tcp_pose must contain only finite values")

        y_below_current = bool(target_tcp_pose[1] < current_tcp_pose[1])
        z_below_current = bool(target_tcp_pose[2] < current_tcp_pose[2])
        dropped = bool(enabled and y_below_current and z_below_current)
        return {
            "enabled": bool(enabled),
            "current_y": float(current_tcp_pose[1]),
            "current_z": float(current_tcp_pose[2]),
            "target_y": float(target_tcp_pose[1]),
            "target_z": float(target_tcp_pose[2]),
            "y_below_current": y_below_current,
            "z_below_current": z_below_current,
            "dropped": dropped,
            "reason": "lower_y_target_below_current_z" if dropped else None,
        }

    @classmethod
    def apply(
        cls,
        current_tcp_pose: np.ndarray,
        target_tcp_pose: np.ndarray,
        enabled: bool,
    ) -> tuple[np.ndarray, dict]:
        """Return a target with only the unsafe RealMan-z component removed."""
        decision = cls.evaluate(current_tcp_pose, target_tcp_pose, enabled)
        filtered_target = np.asarray(target_tcp_pose).copy()
        if decision["dropped"]:
            filtered_target[2] = np.asarray(current_tcp_pose)[2]
        return filtered_target, decision


class LowGripperNoDownwardZRule:
    """Remove RealMan-z motion from low-gripper targets below a z limit."""

    def __init__(
        self,
        gripper_threshold: float = 0.02,
        min_realman_z: float = 0.36,
    ):
        if gripper_threshold < 0 or not np.isfinite(gripper_threshold):
            raise ValueError(
                "gripper_threshold must be a non-negative finite number, "
                f"got {gripper_threshold}"
            )
        if not np.isfinite(min_realman_z):
            raise ValueError(
                f"min_realman_z must be finite, got {min_realman_z}"
            )
        self.gripper_threshold = float(gripper_threshold)
        self.min_realman_z = float(min_realman_z)

    def evaluate(
        self,
        gripper_action: float,
        target_realman_z: float,
        enabled: bool,
    ) -> dict:
        gripper_action = float(gripper_action)
        target_realman_z = float(target_realman_z)
        if not np.isfinite(gripper_action):
            raise ValueError(f"gripper_action must be finite, got {gripper_action}")
        if not np.isfinite(target_realman_z):
            raise ValueError(f"target_realman_z must be finite, got {target_realman_z}")

        gripper_below_threshold = bool(gripper_action < self.gripper_threshold)
        target_below_min_realman_z = bool(target_realman_z < self.min_realman_z)
        dropped = bool(
            enabled and gripper_below_threshold and target_below_min_realman_z
        )
        return {
            "enabled": bool(enabled),
            "gripper_action": gripper_action,
            "gripper_threshold": self.gripper_threshold,
            "gripper_below_threshold": gripper_below_threshold,
            "target_realman_z": target_realman_z,
            "min_realman_z": self.min_realman_z,
            "target_below_min_realman_z": target_below_min_realman_z,
            "dropped": dropped,
            "reason": (
                "low_gripper_target_below_min_realman_z_blocked"
                if dropped
                else None
            ),
        }

    def apply(
        self,
        current_tcp_pose: np.ndarray,
        target_tcp_pose: np.ndarray,
        gripper_action: float,
        enabled: bool,
    ) -> tuple[np.ndarray, dict]:
        """Return a target with only the unsafe RealMan-z component removed."""
        current_tcp_pose = np.asarray(current_tcp_pose)
        filtered_target = np.asarray(target_tcp_pose).copy()
        if current_tcp_pose.shape != (6,):
            raise ValueError(
                f"current_tcp_pose must have shape (6,), got {current_tcp_pose.shape}"
            )
        if filtered_target.shape != (6,):
            raise ValueError(
                f"target_tcp_pose must have shape (6,), got {filtered_target.shape}"
            )
        if not np.all(np.isfinite(current_tcp_pose)):
            raise ValueError("current_tcp_pose must contain only finite values")

        decision = self.evaluate(
            gripper_action=gripper_action,
            target_realman_z=float(filtered_target[2]),
            enabled=enabled,
        )
        if decision["dropped"]:
            filtered_target[2] = current_tcp_pose[2]
        return filtered_target, decision


class InferencePauseController:
    """Handle pause controls, runtime settings, and queued Cartesian jogs."""

    def __init__(
        self,
        gripper_advance_steps: int = 0,
        grasp_rule_enabled: bool = False,
        current_yz_rule_enabled: bool = False,
        low_gripper_z_rule_enabled: bool = False,
        arrow_jog_mm: float = 2.0,
    ):
        if gripper_advance_steps < 0:
            raise ValueError("gripper_advance_steps must be non-negative")
        if arrow_jog_mm <= 0 or not np.isfinite(arrow_jog_mm):
            raise ValueError("arrow_jog_mm must be a positive finite number")
        self._paused = threading.Event()
        self._observation_refresh_requested = threading.Event()
        self._reader_stop = threading.Event()
        self._settings_lock = threading.Lock()
        self._gripper_advance_steps = int(gripper_advance_steps)
        self._grasp_rule_enabled = bool(grasp_rule_enabled)
        self._grasp_rule_revision = 0
        self._current_yz_rule_enabled = bool(current_yz_rule_enabled)
        self._low_gripper_z_rule_enabled = bool(low_gripper_z_rule_enabled)
        self._arrow_jog_mm = float(arrow_jog_mm)
        self._pause_jog_requests = deque()
        self._pending_arrow_jog_request = None
        self._pause_jog_axis = None
        self._pause_jog_input = ""
        self._reader_thread = None
        self._stdin_fd = None
        self._stdin_attrs = None

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    @property
    def gripper_advance_steps(self) -> int:
        with self._settings_lock:
            return self._gripper_advance_steps

    @property
    def grasp_rule_state(self) -> tuple[bool, int]:
        with self._settings_lock:
            return self._grasp_rule_enabled, self._grasp_rule_revision

    @property
    def current_yz_rule_enabled(self) -> bool:
        with self._settings_lock:
            return self._current_yz_rule_enabled

    @property
    def low_gripper_z_rule_enabled(self) -> bool:
        with self._settings_lock:
            return self._low_gripper_z_rule_enabled

    def consume_observation_refresh_request(self) -> bool:
        if not self._observation_refresh_requested.is_set():
            return False
        self._observation_refresh_requested.clear()
        return True

    def pop_pause_jog_request(self) -> tuple[str, str, float] | None:
        """Return the next paused Pika- or RealMan-axis jog request."""
        with self._settings_lock:
            if self._pause_jog_requests:
                return self._pause_jog_requests.popleft()
            request = self._pending_arrow_jog_request
            self._pending_arrow_jog_request = None
            return request

    def _clear_pause_jog_input(self, clear_requests: bool = False) -> None:
        with self._settings_lock:
            self._pause_jog_axis = None
            self._pause_jog_input = ""
            if clear_requests:
                self._pause_jog_requests.clear()
                self._pending_arrow_jog_request = None

    def _start_pause_jog_input(self, axis: str) -> None:
        with self._settings_lock:
            self._pause_jog_axis = axis
            self._pause_jog_input = ""
        print(
            f"Paused jog: enter signed Pika {axis.upper()} distance in mm, "
            "then press Enter (Esc cancels).",
            flush=True,
        )

    def _handle_pause_jog_input(self, key: str) -> bool:
        with self._settings_lock:
            axis = self._pause_jog_axis
        if axis is None:
            return False

        if key in {"\x1b"}:
            self._clear_pause_jog_input()
            print("Paused jog input cancelled.", flush=True)
            return True
        if key in {"\x08", "\x7f"}:
            with self._settings_lock:
                self._pause_jog_input = self._pause_jog_input[:-1]
            return True
        if key in {"\r", "\n"}:
            with self._settings_lock:
                value_text = self._pause_jog_input
                self._pause_jog_axis = None
                self._pause_jog_input = ""
            try:
                distance_mm = float(value_text)
            except ValueError:
                print(f"Invalid jog distance {value_text!r}; request cancelled.", flush=True)
                return True
            if not np.isfinite(distance_mm):
                print(f"Invalid jog distance {value_text!r}; request cancelled.", flush=True)
                return True
            with self._settings_lock:
                if not self._paused.is_set():
                    return True
                self._pause_jog_requests.append(("pika", axis, distance_mm))
            print(f"Queued paused jog: Pika {axis.upper()} {distance_mm:+g} mm.", flush=True)
            return True
        if key in "0123456789.+-":
            with self._settings_lock:
                self._pause_jog_input += key
            return True
        return False

    def _queue_arrow_jog(self, direction: str) -> None:
        direction_map = {
            "up": ("x", self._arrow_jog_mm),
            "down": ("x", -self._arrow_jog_mm),
            "left": ("y", self._arrow_jog_mm),
            "right": ("y", -self._arrow_jog_mm),
        }
        axis, distance_mm = direction_map[direction]
        with self._settings_lock:
            if self._paused.is_set():
                # Keep at most one arrow event pending. Terminal key repeat then
                # behaves like continuous control without building a movement
                # backlog that would continue after the key is released.
                self._pending_arrow_jog_request = ("realman", axis, distance_mm)

    def _adjust_gripper_advance_steps(self, delta: int) -> None:
        with self._settings_lock:
            self._gripper_advance_steps = max(0, self._gripper_advance_steps + int(delta))
            value = self._gripper_advance_steps
        print(f"gripper-advance-steps={value}", flush=True)

    def _toggle_grasp_rule(self) -> None:
        with self._settings_lock:
            self._grasp_rule_enabled = not self._grasp_rule_enabled
            self._grasp_rule_revision += 1
            enabled = self._grasp_rule_enabled
        print(
            f"grasp-positive-pika-x-rule={'ENABLED' if enabled else 'DISABLED'}; "
            "rule state will reset on resume.",
            flush=True,
        )

    def _toggle_current_yz_rule(self) -> None:
        with self._settings_lock:
            self._current_yz_rule_enabled = not self._current_yz_rule_enabled
            enabled = self._current_yz_rule_enabled
        print(
            f"current-yz-safety-rule={'ENABLED' if enabled else 'DISABLED'}",
            flush=True,
        )

    def _toggle_low_gripper_z_rule(self) -> None:
        with self._settings_lock:
            self._low_gripper_z_rule_enabled = not self._low_gripper_z_rule_enabled
            enabled = self._low_gripper_z_rule_enabled
        print(
            f"low-gripper-no-downward-z-rule={'ENABLED' if enabled else 'DISABLED'}",
            flush=True,
        )

    def handle_key(self, key: int | str | None) -> bool:
        """Process one key and return whether it was handled."""
        if isinstance(key, int):
            opencv_arrow_keys = {
                65362: "up",
                65364: "down",
                65361: "left",
                65363: "right",
                16777235: "up",
                16777237: "down",
                16777234: "left",
                16777236: "right",
                2490368: "up",
                2621440: "down",
                2424832: "left",
                2555904: "right",
            }
            if key in opencv_arrow_keys:
                key = opencv_arrow_keys[key]
            elif 0 <= key <= 255:
                key = chr(key)
            else:
                return False
        if not isinstance(key, str) or not key:
            return False

        key = key.lower()
        if key == "q" and not self._paused.is_set():
            self._clear_pause_jog_input(clear_requests=True)
            self._paused.set()
            print(
                "Inference paused. Use [/- to decrease or ]/+ to increase "
                f"gripper-advance-steps (current={self.gripper_advance_steps}); "
                f"press g to toggle the grasp positive-Pika-x rule "
                f"(currently {'ENABLED' if self.grasp_rule_state[0] else 'DISABLED'}); "
                f"press h to toggle the current-y/z safety rule "
                f"(currently {'ENABLED' if self.current_yz_rule_enabled else 'DISABLED'}); "
                f"press j to toggle the low-gripper/no-downward-z rule "
                f"(currently {'ENABLED' if self.low_gripper_z_rule_enabled else 'DISABLED'}); "
                f"hold arrow keys to jog RealMan X/Y by {self._arrow_jog_mm:g} mm per repeat "
                "(up/down: +X/-X, left/right: +Y/-Y); "
                "press x/y/z and enter a signed distance in mm to jog; "
                "press p to refresh observations and resume, or r to resume with existing history.",
                flush=True,
            )
            return True
        if self._paused.is_set() and key in {"up", "down", "left", "right"}:
            self._queue_arrow_jog(key)
            return True
        if self._paused.is_set() and key in {"x", "y", "z"}:
            self._start_pause_jog_input(key)
            return True
        if self._paused.is_set() and self._handle_pause_jog_input(key):
            return True
        if self._paused.is_set() and key in {"[", "-", "_"}:
            self._adjust_gripper_advance_steps(-1)
            return True
        if self._paused.is_set() and key in {"]", "+", "="}:
            self._adjust_gripper_advance_steps(1)
            return True
        if self._paused.is_set() and key == "g":
            self._toggle_grasp_rule()
            return True
        if self._paused.is_set() and key == "h":
            self._toggle_current_yz_rule()
            return True
        if self._paused.is_set() and key == "j":
            self._toggle_low_gripper_z_rule()
            return True
        if key == "p" and self._paused.is_set():
            self._observation_refresh_requested.set()
            self._paused.clear()
            self._clear_pause_jog_input(clear_requests=True)
            print(
                "Observation refresh requested. Rebuilding time-aligned history before inference.",
                flush=True,
            )
            return True
        if key == "r" and self._paused.is_set():
            self._paused.clear()
            self._clear_pause_jog_input(clear_requests=True)
            print(
                f"Inference resumed with gripper-advance-steps={self.gripper_advance_steps}, "
                f"grasp-positive-pika-x-rule="
                f"{'ENABLED' if self.grasp_rule_state[0] else 'DISABLED'}, "
                f"current-yz-safety-rule="
                f"{'ENABLED' if self.current_yz_rule_enabled else 'DISABLED'}, "
                f"low-gripper-no-downward-z-rule="
                f"{'ENABLED' if self.low_gripper_z_rule_enabled else 'DISABLED'}.",
                flush=True,
            )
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
        print(
            "Keyboard controls: q pauses inference; while paused, [/- decreases and ]/+ increases "
            "gripper-advance-steps, g toggles the grasp positive-Pika-x rule, "
            "h toggles the current-y/z safety rule, "
            "j toggles the low-gripper/no-downward-z rule, "
            "arrow-key hold continuously jogs RealMan X/Y, "
            "and x/y/z accepts a signed jog distance in mm; "
            "p refreshes observation history and resumes; "
            "r resumes with existing history."
        )

    def _read_terminal_keys(self):
        terminal_arrow_keys = {
            "\x1b[A": "up",
            "\x1b[B": "down",
            "\x1b[D": "left",
            "\x1b[C": "right",
            "\x1bOA": "up",
            "\x1bOB": "down",
            "\x1bOD": "left",
            "\x1bOC": "right",
        }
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
            if key == "\x1b":
                sequence = key
                deadline = time.monotonic() + 0.02
                while len(sequence) < 3 and time.monotonic() < deadline:
                    try:
                        readable, _, _ = select.select(
                            [sys.stdin], [], [], max(0.0, deadline - time.monotonic())
                        )
                    except (OSError, ValueError):
                        return
                    if not readable:
                        break
                    try:
                        next_char = sys.stdin.read(1)
                    except (OSError, ValueError):
                        return
                    if not next_char:
                        break
                    sequence += next_char
                key = terminal_arrow_keys.get(sequence, "\x1b")
            self.handle_key(key)

    def wait_until_resumed(self, event_pump=None, paused_action_pump=None) -> tuple[float, bool]:
        """Wait while paused and return (paused_seconds, stop_requested)."""
        if not self._paused.is_set():
            return 0.0, False

        started_at = time.monotonic()
        while self._paused.is_set():
            if paused_action_pump is not None:
                paused_action_pump()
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
PIKA_ORIGIN_IN_RM = np.array([0.0, 0.0, 0.1],dtype=np.float32)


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
    action_pred: np.ndarray,
    model_action_idx: int,
    advance_steps: int,
) -> tuple[float, int]:
    """Select a gripper command from the full model prediction horizon.

    The final predicted action is reused only when the requested look-ahead
    extends beyond the complete model prediction, not merely beyond the arm's
    shorter execution window.
    """
    action_pred = np.asarray(action_pred)
    if action_pred.ndim != 2 or action_pred.shape[-1] != 10:
        raise ValueError(f"Expected predicted actions with shape [T, 10], got {action_pred.shape}")
    if not 0 <= model_action_idx < len(action_pred):
        raise IndexError(
            f"model_action_idx {model_action_idx} is outside prediction horizon of length {len(action_pred)}"
        )
    if advance_steps < 0:
        raise ValueError(f"advance_steps must be non-negative, got {advance_steps}")

    gripper_model_action_idx = min(model_action_idx + advance_steps, len(action_pred) - 1)
    return float(action_pred[gripper_model_action_idx, 9]), gripper_model_action_idx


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
    key = cv2.waitKeyEx(1)
    if pause_controller is not None:
        pause_controller.handle_key(key)
    return key >= 0 and (key & 0xFF) == 27


def wait_with_camera_visualization(
    robot: PikaRobot,
    duration_sec: float,
    fisheye_timeout: float,
    window_name: str,
    panel_width: int,
    vis_fps: float,
    pause_controller: InferencePauseController | None = None,
    paused_action_pump=None,
) -> tuple[bool, float, bool]:
    deadline = time.monotonic() + max(0.0, float(duration_sec))
    period = 1.0 / max(1.0, float(vis_fps))
    paused_seconds = 0.0

    def pump_camera_events() -> bool:
        key = cv2.waitKeyEx(50)
        if pause_controller is not None:
            pause_controller.handle_key(key)
        return key >= 0 and (key & 0xFF) == 27

    while True:
        if pause_controller is not None:
            paused_for, stop_requested = pause_controller.wait_until_resumed(
                pump_camera_events,
                paused_action_pump=paused_action_pump,
            )
            paused_seconds += paused_for
            deadline += paused_for
            if stop_requested:
                return True, paused_seconds, False
            if pause_controller.consume_observation_refresh_request():
                return False, paused_seconds, True

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False, paused_seconds, False
        if remaining < 0.02:
            time.sleep(remaining)
            if pause_controller is not None and pause_controller.consume_observation_refresh_request():
                return False, paused_seconds, True
            return False, paused_seconds, False
        camera_obs = robot.get_all_camera_observations(
            fisheye_timeout=max(0.02, min(float(fisheye_timeout), remaining)),
            verbose=False,
        )
        if show_camera_visualization(
            camera_obs,
            window_name=window_name,
            panel_width=panel_width,
            pause_controller=pause_controller,
        ):
            return True, paused_seconds, False
        if pause_controller is not None and pause_controller.consume_observation_refresh_request():
            return False, paused_seconds, True
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(period, remaining))


def capture_raw_observation(
    robot: PikaRobot,
    shape_meta: dict,
    fisheye_timeout: float,
    return_camera_obs: bool = False,
):
    camera_obs = robot.get_all_camera_observations(fisheye_timeout=fisheye_timeout, verbose=False)
    arm_pose = np.asarray(robot.get_current_arm_pose(verbose=False), dtype=np.float32)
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
    arm_controller: RealmanFollowTrajectoryController,
    target_pose: np.ndarray,
    gripper_distance_m: float,
    target_time: float,
    execute_arm: bool = True,
    execute_gripper: bool = True,
) -> float | None:
    """Execute the independently enabled arm and gripper parts of an action."""
    if execute_gripper:
        robot.set_gripper_distance(float(gripper_distance_m), verbose=False)
    if execute_arm:
        return arm_controller.schedule_waypoint(target_pose, target_time=target_time)
    return None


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
    arm_controller: RealmanFollowTrajectoryController,
    target_pose: np.ndarray,
    pos_tol_m: float,
    rot_tol_rad: float,
    timeout_sec: float,
    poll_sec: float,
    pause_check=None,
) -> dict:
    target_pose = np.asarray(target_pose, dtype=np.float32)
    deadline = time.time() + max(0.0, float(timeout_sec))
    poll_sec = max(0.01, float(poll_sec))
    attempts = 0
    last_pose = None
    last_pos_error = None
    last_rot_error = None
    paused_seconds = 0.0

    while True:
        if pause_check is not None:
            paused_for, stop_requested, refresh_requested = pause_check()
            paused_seconds += paused_for
            if stop_requested or refresh_requested:
                return {
                    "reached": False,
                    "interrupted": True,
                    "stop_requested": bool(stop_requested),
                    "refresh_requested": bool(refresh_requested),
                    "paused_seconds": paused_seconds,
                    "attempts": attempts,
                    "pos_error_m": last_pos_error,
                    "rot_error_rad": last_rot_error,
                    "current_pose": None if last_pose is None else last_pose.tolist(),
                }
        attempts += 1
        arm_controller.raise_if_failed()

        current_pose = np.asarray(robot.get_current_arm_pose(verbose=False), dtype=np.float32)
        pos_error, rot_error = tcp_pose_error(robot, current_pose, target_pose)
        last_pose = current_pose
        last_pos_error = pos_error
        last_rot_error = rot_error

        if pos_error <= pos_tol_m and rot_error <= rot_tol_rad:
            return {
                "reached": True,
                "interrupted": False,
                "stop_requested": False,
                "refresh_requested": False,
                "paused_seconds": paused_seconds,
                "attempts": attempts,
                "pos_error_m": pos_error,
                "rot_error_rad": rot_error,
                "current_pose": current_pose.tolist(),
            }
        if time.time() >= deadline:
            return {
                "reached": False,
                "interrupted": False,
                "stop_requested": False,
                "refresh_requested": False,
                "paused_seconds": paused_seconds,
                "attempts": attempts,
                "pos_error_m": last_pos_error,
                "rot_error_rad": last_rot_error,
                "current_pose": None if last_pose is None else last_pose.tolist(),
            }
        time.sleep(poll_sec)


def _is_clipped(original: np.ndarray, clipped: np.ndarray) -> bool:
    return not np.allclose(original, clipped, rtol=1e-5, atol=1e-6)


def build_pika_axis_jog_target(
    robot: PikaRobot,
    current_pose: np.ndarray,
    axis: str,
    distance_m: float,
    pika_to_rm_transform: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a RealMan TCP target for a translation along one Pika-frame axis."""
    axis_to_index = {"x": 0, "y": 1, "z": 2}
    if axis not in axis_to_index:
        raise ValueError(f"Unsupported Pika jog axis: {axis!r}")

    pika_delta_pose = np.zeros(6, dtype=np.float32)
    pika_delta_pose[axis_to_index[axis]] = float(distance_m)
    pika_rel_mat = delta_pose_to_relative_mat(pika_delta_pose)
    rm_rel_mat = transform_pose_mat(pika_rel_mat, pika_to_rm_transform)
    rm_delta_pose = robot.arm_matrix_to_pose(rm_rel_mat)
    target_pose = robot.apply_arm_delta_pose(current_pose, rm_delta_pose)
    return target_pose.astype(np.float32), pika_delta_pose, rm_delta_pose


def build_realman_axis_jog_target(
    current_pose: np.ndarray,
    axis: str,
    distance_m: float,
) -> np.ndarray:
    """Build a TCP target translated along a RealMan base-frame axis."""
    axis_to_index = {"x": 0, "y": 1}
    if axis not in axis_to_index:
        raise ValueError(f"Unsupported RealMan jog axis: {axis!r}")
    current_pose = np.asarray(current_pose, dtype=np.float32)
    if current_pose.shape != (6,) or not np.all(np.isfinite(current_pose)):
        raise ValueError("current_pose must be a finite shape=(6,) pose")
    if not np.isfinite(distance_m):
        raise ValueError(f"distance_m must be finite, got {distance_m}")
    target_pose = current_pose.copy()
    target_pose[axis_to_index[axis]] += float(distance_m)
    return target_pose


def execute_pika_axis_test(
    robot: PikaRobot,
    arm_controller: RealmanFollowTrajectoryController,
    axis: str,
    distance_m: float,
    pika_to_rm_transform: np.ndarray,
    pos_tol_m: float,
    rot_tol_rad: float,
    timeout_sec: float,
    poll_sec: float,
):
    current_pose = np.asarray(robot.get_current_arm_pose(), dtype=np.float32)
    target_pose, pika_delta_pose, rm_delta_pose = build_pika_axis_jog_target(
        robot,
        current_pose=current_pose,
        axis=axis,
        distance_m=distance_m,
        pika_to_rm_transform=pika_to_rm_transform,
    )

    direction = "+" if distance_m >= 0 else "-"
    print(f"Test mode: moving along Pika {direction}{axis} by {abs(distance_m):.4f} m")
    print(f"Current RM TCP pose: {current_pose.tolist()}")
    print(f"Pika delta pose: {pika_delta_pose.tolist()}")
    print(f"RM delta pose for rm_algo_pose_move: {rm_delta_pose.tolist()}")
    print(f"Target RM TCP pose: {target_pose.tolist()}")
    now = time.monotonic()
    arrival_time = arm_controller.drive_to_waypoint(target_pose)
    wait_result = wait_until_tcp_near_target(
        robot,
        arm_controller,
        target_pose,
        pos_tol_m=pos_tol_m,
        rot_tol_rad=rot_tol_rad,
        timeout_sec=max(timeout_sec, arrival_time - now + timeout_sec),
        poll_sec=poll_sec,
    )
    if not wait_result["reached"]:
        raise RuntimeError(
            "Pika axis test follow trajectory did not reach its target: "
            f"pos_error_m={wait_result['pos_error_m']}, "
            f"rot_error_rad={wait_result['rot_error_rad']}"
        )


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
    parser.add_argument("--max-steps", type=int, default=200)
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
            "Use the gripper target from this many future frames in the full model prediction. "
            "0 preserves synchronized arm/gripper commands; the final predicted target is reused at the horizon end. "
            "While inference is paused, adjust this value with [/- and ]/+."
        ),
    )
    parser.add_argument(
        "--pause-jog-max-mm",
        type=float,
        default=50.0,
        help="Maximum absolute paused x/y/z jog distance per command, in millimeters.",
    )
    parser.add_argument(
        "--pause-arrow-jog-mm",
        type=float,
        default=2.0,
        help=(
            "RealMan X/Y distance per repeated arrow-key event while paused, "
            "in millimeters."
        ),
    )
    grasp_rule_group = parser.add_mutually_exclusive_group()
    grasp_rule_group.add_argument(
        "--enable-grasp-positive-x-rule",
        dest="grasp_positive_x_rule_enabled",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    grasp_rule_group.add_argument(
        "--disable-grasp-positive-x-rule",
        dest="grasp_positive_x_rule_enabled",
        action="store_false",
        help=(
            "Start with the post-grasp positive-Pika-x action filter disabled. "
            "It is enabled by default and can be toggled with g while paused."
        ),
    )
    parser.set_defaults(grasp_positive_x_rule_enabled=True)
    current_yz_rule_group = parser.add_mutually_exclusive_group()
    current_yz_rule_group.add_argument(
        "--enable-current-yz-rule",
        dest="current_yz_rule_enabled",
        action="store_true",
        help=(
            "Start with the rule that removes negative RealMan-z motion from "
            "lower-y/lower-z targets enabled. "
            "It is disabled by default and can be toggled with h while paused."
        ),
    )
    current_yz_rule_group.add_argument(
        "--disable-current-yz-rule",
        dest="current_yz_rule_enabled",
        action="store_false",
        help=argparse.SUPPRESS,
    )
    parser.set_defaults(current_yz_rule_enabled=False)
    low_gripper_z_rule_group = parser.add_mutually_exclusive_group()
    low_gripper_z_rule_group.add_argument(
        "--enable-low-gripper-no-downward-z-rule",
        dest="low_gripper_z_rule_enabled",
        action="store_true",
        help=(
            "Remove only the RealMan-z motion when the gripper command is below "
            "its threshold and the target z position is below its minimum. "
            "It is disabled by default and can be toggled with j while paused."
        ),
    )
    low_gripper_z_rule_group.add_argument(
        "--disable-low-gripper-no-downward-z-rule",
        dest="low_gripper_z_rule_enabled",
        action="store_false",
        help=argparse.SUPPRESS,
    )
    parser.set_defaults(low_gripper_z_rule_enabled=False)
    parser.add_argument(
        "--low-gripper-threshold",
        type=float,
        default=0.02,
        help="Gripper command threshold in meters for the low-gripper RealMan-z rule.",
    )
    parser.add_argument(
        "--low-gripper-min-realman-z",
        type=float,
        default=0.36,
        help="Minimum target RealMan z position in meters for the low-gripper rule.",
    )
    parser.add_argument(
        "--grasp-positive-x-block-steps",
        type=int,
        default=60,
        help="Number of policy action steps that reject positive Pika-x after grasp detection.",
    )
    parser.add_argument(
        "--grasp-min-width",
        type=float,
        default=0.005,
        help="Minimum measured gripper width in meters considered to contain an object.",
    )
    parser.add_argument(
        "--grasp-max-width",
        type=float,
        default=0.04,
        help="Measured widths below this value in meters can be considered grasping.",
    )
    parser.add_argument("--arm-ip", default=DEFAULT_ARM_IP)
    parser.add_argument("--arm-port", type=int, default=DEFAULT_ARM_PORT)
    parser.add_argument(
        "--arm-follow-hz",
        type=float,
        default=125.0,
        help="Frequency used to stream interpolated rm_movep_follow targets.",
    )
    parser.add_argument(
        "--max-pos-speed",
        type=float,
        default=0.25,
        help="Maximum Cartesian interpolation speed in m/s.",
    )
    parser.add_argument(
        "--max-rot-speed",
        type=float,
        default=0.6,
        help="Maximum SLERP angular speed in rad/s.",
    )
    parser.add_argument(
        "--wait-before-obs",
        dest="wait_before_obs",
        action="store_true",
        default=True,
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
    logging.getLogger("pika.gripper").setLevel(logging.WARNING)
    if args.gripper_advance_steps < 0:
        parser.error("--gripper-advance-steps must be non-negative")
    if not np.isfinite(args.pause_jog_max_mm) or args.pause_jog_max_mm <= 0:
        parser.error("--pause-jog-max-mm must be a positive finite number")
    if not np.isfinite(args.pause_arrow_jog_mm) or args.pause_arrow_jog_mm <= 0:
        parser.error("--pause-arrow-jog-mm must be a positive finite number")
    if args.pause_arrow_jog_mm > args.pause_jog_max_mm:
        parser.error("--pause-arrow-jog-mm cannot exceed --pause-jog-max-mm")
    if args.grasp_positive_x_block_steps < 0:
        parser.error("--grasp-positive-x-block-steps must be non-negative")
    if not np.isfinite(args.grasp_min_width) or args.grasp_min_width < 0:
        parser.error("--grasp-min-width must be a non-negative finite number")
    if (
        not np.isfinite(args.grasp_max_width)
        or args.grasp_max_width <= args.grasp_min_width
    ):
        parser.error("--grasp-max-width must be finite and greater than --grasp-min-width")
    if not np.isfinite(args.low_gripper_threshold) or args.low_gripper_threshold < 0:
        parser.error("--low-gripper-threshold must be a non-negative finite number")
    if not np.isfinite(args.low_gripper_min_realman_z):
        parser.error("--low-gripper-min-realman-z must be finite")
    if not np.isfinite(args.arm_follow_hz) or args.arm_follow_hz <= 0:
        parser.error("--arm-follow-hz must be a positive finite number")
    if not np.isfinite(args.max_pos_speed) or args.max_pos_speed <= 0:
        parser.error("--max-pos-speed must be a positive finite number")
    if not np.isfinite(args.max_rot_speed) or args.max_rot_speed <= 0:
        parser.error("--max-rot-speed must be a positive finite number")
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
        )
        arm_controller = None
        try:
            robot.start(connect_arm=True, connect_gripper=False, connect_cameras=False)
            arm_controller = RealmanFollowTrajectoryController(
                robot,
                frequency=args.arm_follow_hz,
                max_pos_speed=args.max_pos_speed,
                max_rot_speed=args.max_rot_speed,
            )
            arm_controller.start()
            execute_pika_axis_test(
                robot,
                arm_controller,
                axis=test_axes[0],
                distance_m=args.test_distance,
                pika_to_rm_transform=pika_to_rm_transform,
                pos_tol_m=args.tcp_pos_tol,
                rot_tol_rad=args.tcp_rot_tol,
                timeout_sec=args.tcp_wait_timeout_sec,
                poll_sec=args.tcp_wait_poll_sec,
            )
        finally:
            if arm_controller is not None:
                arm_controller.stop()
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
    )
    pause_controller = InferencePauseController(
        args.gripper_advance_steps,
        grasp_rule_enabled=args.grasp_positive_x_rule_enabled,
        current_yz_rule_enabled=args.current_yz_rule_enabled,
        low_gripper_z_rule_enabled=args.low_gripper_z_rule_enabled,
        arrow_jog_mm=args.pause_arrow_jog_mm,
    )
    grasp_positive_x_rule = GraspPositiveXRule(
        block_steps=args.grasp_positive_x_block_steps,
        min_grasp_width=args.grasp_min_width,
        max_grasp_width=args.grasp_max_width,
    )
    low_gripper_z_rule = LowGripperNoDownwardZRule(
        gripper_threshold=args.low_gripper_threshold,
        min_realman_z=args.low_gripper_min_realman_z,
    )
    grasp_rule_revision = -1
    arm_controller = None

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
        if args.execute:
            arm_controller = RealmanFollowTrajectoryController(
                robot,
                frequency=args.arm_follow_hz,
                max_pos_speed=args.max_pos_speed,
                max_rot_speed=args.max_rot_speed,
            )
            arm_controller.start()
        if args.execute and args.move_to_start:
            print(f"Move to start TCP pose before eval: {args.start_tcp_pose}")
            move_start_time = time.monotonic()
            move_arrival_time = arm_controller.drive_to_waypoint(
                np.asarray(args.start_tcp_pose, dtype=np.float64)
            )
            move_result = wait_until_tcp_near_target(
                robot,
                arm_controller,
                np.asarray(args.start_tcp_pose, dtype=np.float64),
                pos_tol_m=args.tcp_pos_tol,
                rot_tol_rad=args.tcp_rot_tol,
                timeout_sec=max(
                    args.tcp_wait_timeout_sec,
                    move_arrival_time - move_start_time + args.tcp_wait_timeout_sec,
                ),
                poll_sec=args.tcp_wait_poll_sec,
            )
            if not move_result["reached"]:
                raise RuntimeError(
                    "Follow trajectory did not reach --start-tcp-pose: "
                    f"pos_error_m={move_result['pos_error_m']}, "
                    f"rot_error_rad={move_result['rot_error_rad']}"
                )
        start_rm_tcp_pose = np.asarray(robot.get_current_arm_pose(verbose=False), dtype=np.float32)
        start_rm_tcp_pose_mat = robot.arm_pose_to_matrix(start_rm_tcp_pose)

        mode = "EXECUTE" if args.execute else "DRY-RUN"
        print(
            f"Starting real eval in {mode} mode "
            f"(follow trajectory at {args.arm_follow_hz:g} Hz). Log: {log_path}"
        )

        camera_window_created = False

        def pump_camera_events() -> bool:
            if not camera_window_created:
                time.sleep(0.05)
                return False
            key = cv2.waitKeyEx(50)
            pause_controller.handle_key(key)
            return key >= 0 and (key & 0xFF) == 27

        def execute_pending_pause_jogs() -> None:
            """Execute queued manual jogs on the main control thread while paused."""
            while pause_controller.paused:
                request = pause_controller.pop_pause_jog_request()
                if request is None:
                    return
                frame, axis, distance_mm = request
                if abs(distance_mm) > args.pause_jog_max_mm:
                    print(
                        f"Rejected paused jog: {distance_mm:+g} mm exceeds "
                        f"--pause-jog-max-mm={args.pause_jog_max_mm:g}.",
                        flush=True,
                    )
                    continue
                if not args.execute:
                    print(
                        f"Dry-run: skipped paused {frame.title()} {axis.upper()} jog "
                        f"{distance_mm:+g} mm. "
                        "Start with --execute to enable motion.",
                        flush=True,
                    )
                    continue

                # Always base a manual jog on the pose measured immediately
                # before this command, never on an observation or policy target.
                current_pose = np.asarray(robot.get_current_arm_pose(verbose=False), dtype=np.float32)
                if frame == "pika":
                    target_pose, _, rm_delta_pose = build_pika_axis_jog_target(
                        robot,
                        current_pose=current_pose,
                        axis=axis,
                        distance_m=distance_mm / 1000.0,
                        pika_to_rm_transform=pika_to_rm_transform,
                    )
                elif frame == "realman":
                    target_pose = build_realman_axis_jog_target(
                        current_pose=current_pose,
                        axis=axis,
                        distance_m=distance_mm / 1000.0,
                    )
                    rm_delta_pose = target_pose - current_pose
                else:
                    raise ValueError(f"Unsupported paused jog frame: {frame!r}")
                print(
                    f"Executing paused jog: {frame.title()} {axis.upper()} "
                    f"{distance_mm:+g} mm; "
                    f"current RM TCP={current_pose.tolist()}, target RM TCP={target_pose.tolist()}",
                    flush=True,
                )
                jog_start_time = time.monotonic()
                jog_arrival_time = arm_controller.drive_to_waypoint(target_pose)
                jog_result = wait_until_tcp_near_target(
                    robot,
                    arm_controller,
                    target_pose,
                    pos_tol_m=args.tcp_pos_tol,
                    rot_tol_rad=args.tcp_rot_tol,
                    timeout_sec=max(
                        args.tcp_wait_timeout_sec,
                        jog_arrival_time - jog_start_time + args.tcp_wait_timeout_sec,
                    ),
                    poll_sec=args.tcp_wait_poll_sec,
                )
                if not jog_result["reached"]:
                    raise RuntimeError(
                        f"Paused {frame.title()} {axis.upper()} follow jog did not reach "
                        "its target; "
                        f"RM delta pose was {rm_delta_pose.tolist()}, "
                        f"pos_error_m={jog_result['pos_error_m']}, "
                        f"rot_error_rad={jog_result['rot_error_rad']}"
                    )
                if pause_controller.paused:
                    print(
                        "Paused jog complete; inference remains paused. "
                        "Press p to refresh observations and resume, or enter another jog.",
                        flush=True,
                    )

        def wait_if_paused() -> tuple[float, bool, bool]:
            paused_for, stop = pause_controller.wait_until_resumed(
                pump_camera_events if args.visualize_cameras else None,
                paused_action_pump=execute_pending_pause_jogs,
            )
            refresh_requested = pause_controller.consume_observation_refresh_request()
            return paused_for, stop, refresh_requested

        def capture_history_observation() -> tuple[bool, float, bool]:
            nonlocal camera_window_created
            paused_seconds = 0.0
            while True:
                paused_for, stop, refresh_requested = wait_if_paused()
                paused_seconds += paused_for
                if stop:
                    return True, paused_seconds, False
                if refresh_requested:
                    return False, paused_seconds, True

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
                    return True, paused_seconds, False

                paused_for, stop, refresh_requested = wait_if_paused()
                paused_seconds += paused_for
                if stop:
                    return True, paused_seconds, False
                if refresh_requested:
                    return False, paused_seconds, True
                # A pause that began while the observation was being captured means
                # the frame is stale after resume, so capture a fresh one instead.
                if paused_for > 0.0 or pause_controller.paused:
                    continue
                append_obs(history, obs, n_obs_steps=n_obs_steps)
                return False, paused_seconds, False

        def wait_until_control_deadline(deadline: float) -> tuple[bool, float, bool]:
            while True:
                paused_for, stop, refresh_requested = wait_if_paused()
                deadline += paused_for
                if stop:
                    return True, deadline, False
                if refresh_requested:
                    return False, deadline, True

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False, deadline, False
                if args.visualize_cameras:
                    stop, paused_for, refresh_requested = wait_with_camera_visualization(
                        robot,
                        duration_sec=remaining,
                        fisheye_timeout=args.fisheye_timeout,
                        window_name=args.camera_vis_window,
                        panel_width=args.camera_vis_panel_width,
                        vis_fps=args.camera_vis_fps,
                        pause_controller=pause_controller,
                        paused_action_pump=execute_pending_pause_jogs,
                    )
                    return stop, deadline + paused_for, refresh_requested
                # Poll at 20 Hz so a terminal q press takes effect promptly.
                time.sleep(min(0.05, remaining))

        def refill_observation_history(reason: str) -> bool:
            """Replace history with real samples captured at the configured cadence."""
            print(
                f"{reason}: collecting {n_obs_steps} fresh observations at "
                f"{args.control_hz:.3f} Hz before inference."
            )
            history.clear()
            history_deadline = time.monotonic()
            history_idx = 0
            while history_idx < n_obs_steps:
                stop, paused_for, refresh_requested = capture_history_observation()
                history_deadline += paused_for
                if stop:
                    return True
                if refresh_requested:
                    print("Observation refresh requested again; restarting history collection.")
                    history.clear()
                    history_deadline = time.monotonic()
                    history_idx = 0
                    continue
                if paused_for > 0.0 and history_idx > 0:
                    print("Pause interrupted history collection; discarding stale past observations.")
                    history.clear()
                    history_deadline = time.monotonic()
                    history_idx = 0
                    continue

                history_idx += 1
                if history_idx >= n_obs_steps:
                    break

                scheduled_deadline = history_deadline + dt
                history_deadline = scheduled_deadline
                stop, history_deadline, refresh_requested = wait_until_control_deadline(history_deadline)
                if stop:
                    return True
                if refresh_requested:
                    print("Observation refresh requested again; restarting history collection.")
                    history.clear()
                    history_deadline = time.monotonic()
                    history_idx = 0
                elif history_deadline > scheduled_deadline + 1e-6:
                    print("Pause interrupted history collection; discarding stale past observations.")
                    history.clear()
                    history_deadline = time.monotonic()
                    history_idx = 0

            if obs_history_length(history) != n_obs_steps:
                raise RuntimeError(
                    f"Failed to fill observation history: expected {n_obs_steps}, "
                    f"got {obs_history_length(history)}"
                )
            return False

        if refill_observation_history("Initializing observation history"):
            print("Camera visualization exit requested while filling observation history.")
            return 0

        with log_path.open("w", encoding="utf-8") as f:
            step_idx = 0
            while step_idx < args.max_steps:
                stop_requested = False
                refresh_requested = False
                _, stop_requested, refresh_requested = wait_if_paused()
                if stop_requested:
                    print("Camera visualization exit requested; stopping eval loop.")
                    break
                if refresh_requested:
                    if refill_observation_history("Refreshing observation history"):
                        print("Camera visualization exit requested while refreshing observation history.")
                        break
                    continue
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
                    paused_for, stop_requested, refresh_requested = wait_if_paused()
                    action_deadline += paused_for
                    if stop_requested:
                        print("Camera visualization exit requested; stopping eval loop.")
                        break
                    if refresh_requested:
                        break
                    raw_action = action_seq[action_idx]
                    model_action_idx = model_action_start_idx + action_idx
                    model_pose7d = model_action_to_pose7d(raw_action)
                    target_pose, _, action_debug = relative_action_to_target_pose(
                        raw_action,
                        base_rm_pose,
                        robot=robot,
                        max_translation=args.max_translation,
                        max_rotation=args.max_rotation,
                        pika_to_rm_transform=pika_to_rm_transform,
                    )
                    if _is_clipped(action_debug["pika_delta_pose"], action_debug["clipped_pika_delta_pose"]):
                        print(
                            f"WARNING: step={step_idx} action_idx={action_idx} "
                            f"pika_delta clipped from {action_debug['pika_delta_pose'].tolist()} "
                            f"to {action_debug['clipped_pika_delta_pose'].tolist()}"
                        )

                    # Do not issue an arm/gripper command if q was pressed while
                    # the target was being prepared. Read the runtime setting
                    # after this wait so a paused adjustment affects this action.
                    paused_for, stop_requested, refresh_requested = wait_if_paused()
                    action_deadline += paused_for
                    if stop_requested:
                        print("Camera visualization exit requested; stopping eval loop.")
                        break
                    if refresh_requested:
                        break
                    gripper_advance_steps = pause_controller.gripper_advance_steps
                    gripper_distance, gripper_model_action_idx = select_gripper_command(
                        full_action_seq,
                        model_action_idx=model_action_idx,
                        advance_steps=gripper_advance_steps,
                    )
                    clipped_gripper = float(np.clip(gripper_distance, args.gripper_min, args.gripper_max))
                    print(
                        f"step={step_idx} action_idx={action_idx} model_action_idx={model_action_idx} "
                        f"model_output_xyz_rotvec_gripper={format_float_list(model_pose7d)} "
                        f"gripper_source_model_action_idx={gripper_model_action_idx} "
                        f"gripper_advance_steps={gripper_advance_steps} "
                        f"gripper_command={gripper_distance:.5f}"
                    )
                    if not np.isclose(gripper_distance, clipped_gripper, rtol=1e-5, atol=1e-6):
                        print(
                            f"WARNING: step={step_idx} action_idx={action_idx} "
                            f"gripper clipped from {gripper_distance:.4f} to {clipped_gripper:.4f}"
                        )
                    measured_gripper_width = float(
                        history["_gripper_distance"][-1].reshape(-1)[0].item()
                    )
                    current_tcp_pose = np.asarray(
                        robot.get_current_arm_pose(verbose=False),
                        dtype=np.float64,
                    )
                    grasp_rule_enabled, current_grasp_rule_revision = (
                        pause_controller.grasp_rule_state
                    )
                    if current_grasp_rule_revision != grasp_rule_revision:
                        grasp_positive_x_rule.reset()
                        grasp_rule_revision = current_grasp_rule_revision
                    grasp_rule_decision = grasp_positive_x_rule.evaluate(
                        measured_gripper_width=measured_gripper_width,
                        pika_delta_x=float(action_debug["clipped_pika_delta_pose"][0]),
                        enabled=grasp_rule_enabled,
                    )
                    command_target_pose, current_yz_rule_decision = CurrentYZSafetyRule.apply(
                        current_tcp_pose=current_tcp_pose,
                        target_tcp_pose=target_pose,
                        enabled=pause_controller.current_yz_rule_enabled,
                    )
                    command_target_pose, low_gripper_z_rule_decision = low_gripper_z_rule.apply(
                        current_tcp_pose=current_tcp_pose,
                        target_tcp_pose=command_target_pose,
                        gripper_action=clipped_gripper,
                        enabled=pause_controller.low_gripper_z_rule_enabled,
                    )
                    if grasp_rule_decision["grasp_started"]:
                        print(
                            f"[grasp-rule] grasp detected at width="
                            f"{measured_gripper_width:.5f} m; blocking positive Pika-x for "
                            f"{args.grasp_positive_x_block_steps} action steps."
                        )
                    if grasp_rule_decision["dropped"]:
                        print(
                            f"[grasp-rule] ARM DROPPED (gripper preserved) "
                            f"step={step_idx} action_idx={action_idx}: "
                            f"Pika dx={grasp_rule_decision['pika_delta_x']:+.6f} m, "
                            f"measured gripper width={measured_gripper_width:.5f} m, "
                            f"protected step "
                            f"{args.grasp_positive_x_block_steps - grasp_rule_decision['remaining_steps_before'] + 1}/"
                            f"{args.grasp_positive_x_block_steps}."
                        )
                    if current_yz_rule_decision["dropped"]:
                        print(
                            f"[current-yz-rule] REALMAN Z COMPONENT DROPPED "
                            f"(other arm axes and gripper preserved) "
                            f"step={step_idx} action_idx={action_idx}: "
                            f"target y={current_yz_rule_decision['target_y']:.6f} < "
                            f"current y={current_yz_rule_decision['current_y']:.6f} and "
                            f"target z={current_yz_rule_decision['target_z']:.6f} < "
                            f"current z={current_yz_rule_decision['current_z']:.6f}."
                        )
                    if low_gripper_z_rule_decision["dropped"]:
                        print(
                            f"[low-gripper-z-rule] REALMAN Z COMPONENT DROPPED "
                            f"(other arm axes and gripper preserved) "
                            f"step={step_idx} action_idx={action_idx}: gripper action="
                            f"{low_gripper_z_rule_decision['gripper_action']:.5f} m < "
                            f"{low_gripper_z_rule_decision['gripper_threshold']:.5f} m and "
                            f"target RealMan z="
                            f"{low_gripper_z_rule_decision['target_realman_z']:.6f} m < "
                            f"{low_gripper_z_rule_decision['min_realman_z']:.6f} m."
                        )
                    arm_drop_reasons = [
                        reason
                        for reason in (
                            grasp_rule_decision["reason"],
                        )
                        if reason is not None
                    ]
                    # The grasp-positive-x rule blocks only arm motion, and the
                    # other two rules remove only the RealMan-z component.
                    gripper_drop_reasons = []
                    arm_dropped = bool(arm_drop_reasons)
                    gripper_dropped = bool(gripper_drop_reasons)
                    if args.execute and (not arm_dropped or not gripper_dropped):
                        interpolated_arrival_time = execute_target_pose(
                            robot,
                            arm_controller,
                            command_target_pose,
                            clipped_gripper,
                            target_time=action_deadline + dt,
                            execute_arm=not arm_dropped,
                            execute_gripper=not gripper_dropped,
                        )
                    else:
                        interpolated_arrival_time = None
                    action_record = {
                        "model_action_idx": model_action_idx,
                        "raw_action": raw_action.tolist(),
                        "target_pose": target_pose.tolist(),
                        "command_target_pose": command_target_pose.tolist(),
                        "pika_delta_pose": action_debug["pika_delta_pose"].tolist(),
                        "clipped_pika_delta_pose": action_debug["clipped_pika_delta_pose"].tolist(),
                        "rm_delta_pose": action_debug["rm_delta_pose"].tolist(),
                        "gripper_source_model_action_idx": gripper_model_action_idx,
                        "gripper_advance_steps": gripper_advance_steps,
                        "gripper_raw": gripper_distance,
                        "gripper": clipped_gripper,
                        "measured_gripper_width": measured_gripper_width,
                        "current_tcp_pose": current_tcp_pose.tolist(),
                        # Legacy drop fields describe whole-arm suppression;
                        # component-only filtering is recorded separately.
                        "dropped": arm_dropped,
                        "drop_reason": arm_drop_reasons[0] if arm_drop_reasons else None,
                        "drop_reasons": arm_drop_reasons,
                        "arm_dropped": arm_dropped,
                        "arm_drop_reasons": arm_drop_reasons,
                        "gripper_dropped": gripper_dropped,
                        "gripper_drop_reasons": gripper_drop_reasons,
                        "realman_z_component_dropped": bool(
                            current_yz_rule_decision["dropped"]
                            or low_gripper_z_rule_decision["dropped"]
                        ),
                        "current_yz_realman_z_component_dropped": (
                            current_yz_rule_decision["dropped"]
                        ),
                        "low_gripper_realman_z_component_dropped": (
                            low_gripper_z_rule_decision["dropped"]
                        ),
                        "grasp_positive_x_rule": grasp_rule_decision,
                        "current_yz_rule": current_yz_rule_decision,
                        "low_gripper_no_downward_z_rule": low_gripper_z_rule_decision,
                        "interpolated_arrival_time": interpolated_arrival_time,
                    }

                    action_deadline += dt
                    stop_requested, action_deadline, refresh_requested = wait_until_control_deadline(action_deadline)
                    if stop_requested:
                        print("Camera visualization exit requested; stopping eval loop.")
                        stop_requested = True
                        executed.append(action_record)
                        break
                    if refresh_requested:
                        executed.append(action_record)
                        break

                    if args.execute and args.wait_before_obs and not arm_dropped:
                        tcp_wait = wait_until_tcp_near_target(
                            robot,
                            arm_controller,
                            command_target_pose,
                            pos_tol_m=args.tcp_pos_tol,
                            rot_tol_rad=args.tcp_rot_tol,
                            timeout_sec=max(
                                args.tcp_wait_timeout_sec,
                                interpolated_arrival_time - time.monotonic()
                                + args.tcp_wait_timeout_sec,
                            ),
                            poll_sec=args.tcp_wait_poll_sec,
                            pause_check=wait_if_paused,
                        )
                        action_record["tcp_wait"] = tcp_wait
                        action_deadline += tcp_wait["paused_seconds"]
                        if tcp_wait["interrupted"]:
                            stop_requested = tcp_wait["stop_requested"]
                            refresh_requested = tcp_wait["refresh_requested"]
                            executed.append(action_record)
                            if stop_requested:
                                print("Camera visualization exit requested; stopping eval loop.")
                            break
                        print(
                            f"[tcp-wait] step={step_idx} action_idx={action_idx} "
                            f"reached={tcp_wait['reached']} "
                            f"pos_err_mm={tcp_wait['pos_error_m'] * 1000.0:.2f} "
                            f"rot_err_deg={np.rad2deg(tcp_wait['rot_error_rad']):.2f} "
                            f"attempts={tcp_wait['attempts']}"
                        )

                    stop_requested, paused_for, refresh_requested = capture_history_observation()
                    action_deadline += paused_for
                    if stop_requested:
                        print("Camera visualization exit requested; stopping eval loop.")
                    if not refresh_requested:
                        action_record["history_length"] = obs_history_length(history)
                    executed.append(action_record)
                    if stop_requested or refresh_requested:
                        break

                if refresh_requested and not executed:
                    if refill_observation_history("Refreshing observation history"):
                        print("Camera visualization exit requested while refreshing observation history.")
                        break
                    continue

                record = {
                    "step": step_idx,
                    "timestamp": time.time(),
                    "execute": bool(args.execute),
                    "arm_command_mode": "follow",
                    "arm_follow_hz": args.arm_follow_hz,
                    "max_pos_speed": args.max_pos_speed,
                    "max_rot_speed": args.max_rot_speed,
                    "grasp_positive_x_rule_enabled": pause_controller.grasp_rule_state[0],
                    "current_yz_rule_enabled": pause_controller.current_yz_rule_enabled,
                    "low_gripper_z_rule_enabled": pause_controller.low_gripper_z_rule_enabled,
                    "low_gripper_threshold": args.low_gripper_threshold,
                    "low_gripper_min_realman_z": args.low_gripper_min_realman_z,
                    "grasp_positive_x_block_steps": args.grasp_positive_x_block_steps,
                    "grasp_min_width": args.grasp_min_width,
                    "grasp_max_width": args.grasp_max_width,
                    "wait_before_obs": bool(args.wait_before_obs),
                    "observation_refresh_requested": bool(refresh_requested),
                    "actions": executed,
                }
                f.write(json.dumps(record) + "\n")
                f.flush()

                if stop_requested:
                    break
                if refresh_requested:
                    if refill_observation_history("Refreshing observation history"):
                        print("Camera visualization exit requested while refreshing observation history.")
                        break
                step_idx += 1
    finally:
        pause_controller.close()
        if arm_controller is not None:
            arm_controller.stop()
        if args.visualize_cameras:
            try:
                cv2.destroyWindow(args.camera_vis_window)
            except cv2.error:
                pass
        robot.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
