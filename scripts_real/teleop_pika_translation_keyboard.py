#!/usr/bin/env python3
"""Translate the RealMan TCP continuously with keys expressed in Pika axes."""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
from typing import Iterable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts_real.eval_real_pika_utils.geometry import (  # noqa: E402
    build_pika_to_rm_transform,
    delta_pose_to_relative_mat,
    transform_pose_mat,
)
from umi.real_world.pika_real_env import (  # noqa: E402
    DEFAULT_ARM_IP,
    DEFAULT_ARM_PORT,
    DEFAULT_GRIPPER_PORT,
    DEFAULT_PIKA_SDK_ROOT,
    PikaRobot,
)


KEY_TO_PIKA_DIRECTION = {
    "up": np.array([1.0, 0.0, 0.0], dtype=np.float32),
    "down": np.array([-1.0, 0.0, 0.0], dtype=np.float32),
    "left": np.array([0.0, 1.0, 0.0], dtype=np.float32),
    "right": np.array([0.0, -1.0, 0.0], dtype=np.float32),
    "a": np.array([0.0, 0.0, 1.0], dtype=np.float32),
    "d": np.array([0.0, 0.0, -1.0], dtype=np.float32),
}
KEY_TO_GRIPPER_DIRECTION = {
    "w": 1.0,
    "s": -1.0,
}


def key_name(key: object) -> str | None:
    """Return a stable name for either a pynput special key or character key."""
    char = getattr(key, "char", None)
    if isinstance(char, str):
        return char.lower()
    name = getattr(key, "name", None)
    if isinstance(name, str):
        return name.lower()
    return None


def pika_direction_for_keys(keys: Iterable[str]) -> np.ndarray:
    """Combine held keys into a unit Pika-frame translation direction."""
    direction = np.zeros(3, dtype=np.float32)
    for key in set(keys):
        key_direction = KEY_TO_PIKA_DIRECTION.get(key)
        if key_direction is not None:
            direction += key_direction
    norm = float(np.linalg.norm(direction))
    if norm > 1.0:
        direction /= norm
    return direction


def gripper_direction_for_keys(keys: Iterable[str]) -> float:
    """Return +1 for opening, -1 for closing, or 0 for no command."""
    return float(sum(KEY_TO_GRIPPER_DIRECTION.get(key, 0.0) for key in set(keys)))


def infer_gripper_target_from_command(command_distance_m: float) -> float:
    """Invert the gripper's piecewise offset for a current SDK distance reading."""
    command_distance_m = max(0.0, float(command_distance_m))
    if command_distance_m <= 0.054:
        return min(command_distance_m + 0.008, 0.060)
    if command_distance_m < 0.083:
        return min(max(command_distance_m + 0.004, 0.060), 0.085)
    return max(command_distance_m, 0.085)


def next_gripper_target(
    target_distance_m: float,
    direction: float,
    speed_m_per_sec: float,
    command_hz: float,
    min_distance_m: float,
    max_distance_m: float,
) -> float:
    step_m = float(direction) * float(speed_m_per_sec) / float(command_hz)
    return float(np.clip(target_distance_m + step_m, min_distance_m, max_distance_m))


class KeyboardState:
    """Thread-safe pressed-key state shared by pynput and the command loop."""

    def __init__(self) -> None:
        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self._pressed: set[str] = set()

    def on_press(self, key: object) -> bool | None:
        name = key_name(key)
        if name in {"esc", "q"}:
            self.stop_event.set()
            return False
        if name in KEY_TO_PIKA_DIRECTION or name in KEY_TO_GRIPPER_DIRECTION:
            with self._lock:
                self._pressed.add(name)
        return None

    def on_release(self, key: object) -> None:
        name = key_name(key)
        if name is not None:
            with self._lock:
                self._pressed.discard(name)

    def direction(self) -> np.ndarray:
        with self._lock:
            pressed = self._pressed.copy()
        return pika_direction_for_keys(pressed)

    def gripper_direction(self) -> float:
        with self._lock:
            pressed = self._pressed.copy()
        return gripper_direction_for_keys(pressed)


class GripperControlWorker:
    """Send continuous gripper targets without blocking the arm follow stream."""

    def __init__(
        self,
        robot: PikaRobot,
        keyboard_state: KeyboardState,
        initial_target_m: float,
        speed_m_per_sec: float,
        command_hz: float,
        min_distance_m: float,
        max_distance_m: float,
    ) -> None:
        self.robot = robot
        self.keyboard_state = keyboard_state
        self.target_distance_m = float(np.clip(initial_target_m, min_distance_m, max_distance_m))
        self.speed_m_per_sec = float(speed_m_per_sec)
        self.command_hz = float(command_hz)
        self.min_distance_m = float(min_distance_m)
        self.max_distance_m = float(max_distance_m)
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("Gripper control worker has already been started")
        self._thread = threading.Thread(target=self._run, name="keyboard-gripper-control", daemon=True)
        self._thread.start()

    def join(self) -> None:
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def raise_if_failed(self) -> None:
        if self._error is not None:
            raise RuntimeError("Keyboard gripper control failed") from self._error

    def _run(self) -> None:
        period = 1.0 / self.command_hz
        next_tick = time.monotonic()
        try:
            while not self.keyboard_state.stop_event.is_set():
                direction = self.keyboard_state.gripper_direction()
                if direction != 0.0:
                    self.target_distance_m = next_gripper_target(
                        target_distance_m=self.target_distance_m,
                        direction=direction,
                        speed_m_per_sec=self.speed_m_per_sec,
                        command_hz=self.command_hz,
                        min_distance_m=self.min_distance_m,
                        max_distance_m=self.max_distance_m,
                    )
                    self.robot.set_gripper_distance(
                        self.target_distance_m,
                        label="Keyboard gripper",
                    )

                next_tick += period
                now = time.monotonic()
                if next_tick <= now:
                    next_tick = now + period
                self.keyboard_state.stop_event.wait(max(0.0, next_tick - now))
        except BaseException as exc:
            self._error = exc
            self.keyboard_state.stop_event.set()


def advance_translation_target(
    robot: PikaRobot,
    target_pose: np.ndarray,
    initial_pose: np.ndarray,
    fixed_orientation: np.ndarray,
    pika_direction: np.ndarray,
    distance_m: float,
    pika_to_rm_transform: np.ndarray,
    max_displacement_m: float,
) -> tuple[np.ndarray, bool]:
    """Apply one Pika-frame translation step while preserving TCP orientation."""
    target_pose = np.asarray(target_pose, dtype=np.float32)
    initial_pose = np.asarray(initial_pose, dtype=np.float32)
    fixed_orientation = np.asarray(fixed_orientation, dtype=np.float32)
    pika_direction = np.asarray(pika_direction, dtype=np.float32)
    if target_pose.shape != (6,) or initial_pose.shape != (6,):
        raise ValueError("target_pose and initial_pose must both contain 6 values")
    if fixed_orientation.shape != (3,) or pika_direction.shape != (3,):
        raise ValueError("fixed_orientation and pika_direction must both contain 3 values")

    direction_norm = float(np.linalg.norm(pika_direction))
    if direction_norm == 0.0 or distance_m == 0.0:
        held_pose = target_pose.copy()
        held_pose[3:] = fixed_orientation
        return held_pose, False
    pika_direction = pika_direction / max(1.0, direction_norm)

    pika_delta_pose = np.zeros(6, dtype=np.float32)
    pika_delta_pose[:3] = pika_direction * float(distance_m)
    pika_relative_mat = delta_pose_to_relative_mat(pika_delta_pose)
    rm_relative_mat = transform_pose_mat(pika_relative_mat, pika_to_rm_transform)
    rm_delta_pose = robot.arm_matrix_to_pose(rm_relative_mat)
    next_pose = np.asarray(robot.apply_arm_delta_pose(target_pose, rm_delta_pose), dtype=np.float32)
    next_pose[3:] = fixed_orientation

    clipped = False
    displacement = next_pose[:3] - initial_pose[:3]
    displacement_norm = float(np.linalg.norm(displacement))
    if max_displacement_m > 0.0 and displacement_norm > max_displacement_m:
        next_pose[:3] = initial_pose[:3] + displacement * (max_displacement_m / displacement_norm)
        clipped = True
    return next_pose, clipped


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Connect to the RealMan arm and enable keyboard motion. Default is dry-run.",
    )
    parser.add_argument("--yes", action="store_true", help="Skip the typed confirmation in execute mode.")
    parser.add_argument("--arm-ip", default=DEFAULT_ARM_IP)
    parser.add_argument("--arm-port", type=int, default=DEFAULT_ARM_PORT)
    parser.add_argument("--gripper-port", default=DEFAULT_GRIPPER_PORT)
    parser.add_argument("--pika-sdk-root", type=Path, default=DEFAULT_PIKA_SDK_ROOT)
    parser.add_argument("--speed", type=float, default=0.02, help="Translation speed in m/s (default: 0.02).")
    parser.add_argument(
        "--command-hz",
        type=float,
        default=125.0,
        help="rm_movep_follow command frequency (default: 125 Hz).",
    )
    parser.add_argument(
        "--max-displacement",
        type=float,
        default=0.10,
        help="Maximum distance from the startup TCP position in metres; 0 disables it (default: 0.10).",
    )
    parser.add_argument(
        "--gripper-speed",
        type=float,
        default=0.02,
        help="Continuous gripper opening/closing speed in m/s (default: 0.02).",
    )
    parser.add_argument(
        "--gripper-hz",
        type=float,
        default=4.0,
        help="Gripper command frequency (default: 4 Hz).",
    )
    parser.add_argument("--gripper-min", type=float, default=0.0, help="Minimum logical opening in metres.")
    parser.add_argument("--gripper-max", type=float, default=0.10, help="Maximum logical opening in metres.")
    return parser


def print_controls() -> None:
    print("Keyboard controls (Pika frame, translation only):")
    print("  Up / Down    : Pika +X / -X")
    print("  Left / Right : Pika +Y / -Y")
    print("  A / D        : Pika +Z / -Z")
    print("  W / S        : gripper open / close (continuous at 4 Hz by default)")
    print("  Q or Esc     : stop and exit")


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not 0.0 < args.speed <= 0.25:
        parser.error("--speed must be in (0, 0.25] m/s")
    if not 1.0 <= args.command_hz <= 500.0:
        parser.error("--command-hz must be in [1, 500]")
    if args.max_displacement < 0.0:
        parser.error("--max-displacement must be non-negative")
    if args.gripper_speed <= 0.0:
        parser.error("--gripper-speed must be positive")
    if args.gripper_hz <= 0.0:
        parser.error("--gripper-hz must be positive")
    if not 0.0 <= args.gripper_min < args.gripper_max:
        parser.error("gripper limits must satisfy 0 <= --gripper-min < --gripper-max")

    print_controls()
    print(
        f"Speed: {args.speed:.4f} m/s, command rate: {args.command_hz:.1f} Hz, "
        f"max displacement: {args.max_displacement:.4f} m"
    )
    print(
        f"Gripper speed: {args.gripper_speed:.4f} m/s, command rate: {args.gripper_hz:.1f} Hz, "
        f"range: [{args.gripper_min:.4f}, {args.gripper_max:.4f}] m"
    )
    if not args.execute:
        print("Dry-run only. Re-run with --execute to connect to and move the arm.")
        return 0
    if not args.yes:
        response = input("Type MOVE to enable keyboard control: ").strip()
        if response != "MOVE":
            print("Keyboard control cancelled.")
            return 1

    try:
        from pynput import keyboard
    except ImportError as exc:
        raise RuntimeError(
            "Could not initialize pynput keyboard input. Run in the pika environment "
            "from a desktop session with access to DISPLAY."
        ) from exc

    robot = PikaRobot(
        arm_ip=args.arm_ip,
        arm_port=args.arm_port,
        gripper_port=args.gripper_port,
        pika_sdk_root=args.pika_sdk_root,
    )
    listener = None
    gripper_worker = None
    state = KeyboardState()
    command_period = 1.0 / float(args.command_hz)
    pika_to_rm_transform = build_pika_to_rm_transform()
    try:
        robot.start(
            connect_arm=True,
            connect_gripper=True,
            connect_cameras=False,
            enable_gripper=True,
        )
        initial_pose = np.asarray(robot.get_current_arm_pose(verbose=False), dtype=np.float32)
        current_gripper_command_m = robot.get_gripper_distance()
        initial_gripper_target_m = infer_gripper_target_from_command(current_gripper_command_m)
        target_pose = initial_pose.copy()
        fixed_orientation = initial_pose[3:].copy()
        print(f"Startup RM TCP pose: {initial_pose.tolist()}")
        print(
            f"Startup gripper SDK reading: {current_gripper_command_m * 1000.0:.1f} mm; "
            f"inferred logical target: {initial_gripper_target_m * 1000.0:.1f} mm"
        )
        print("Keyboard control active. Hold a movement key; release it to stop.")

        listener = keyboard.Listener(on_press=state.on_press, on_release=state.on_release)
        listener.start()
        gripper_worker = GripperControlWorker(
            robot=robot,
            keyboard_state=state,
            initial_target_m=initial_gripper_target_m,
            speed_m_per_sec=args.gripper_speed,
            command_hz=args.gripper_hz,
            min_distance_m=args.gripper_min,
            max_distance_m=args.gripper_max,
        )
        gripper_worker.start()
        next_tick = time.monotonic()
        limit_was_reported = False
        while not state.stop_event.is_set():
            direction = state.direction()
            target_pose, clipped = advance_translation_target(
                robot=robot,
                target_pose=target_pose,
                initial_pose=initial_pose,
                fixed_orientation=fixed_orientation,
                pika_direction=direction,
                distance_m=args.speed * command_period,
                pika_to_rm_transform=pika_to_rm_transform,
                max_displacement_m=args.max_displacement,
            )
            result = robot.follow_arm_to_pose(target_pose.astype(float).tolist(), verbose=False)
            if result != 0:
                raise RuntimeError(f"rm_movep_follow failed with return code {result}")
            if clipped and not limit_was_reported:
                print("Maximum startup displacement reached; motion is being clipped.")
            limit_was_reported = clipped

            next_tick += command_period
            now = time.monotonic()
            if next_tick <= now:
                next_tick = now + command_period
            state.stop_event.wait(max(0.0, next_tick - now))
        gripper_worker.raise_if_failed()
    except KeyboardInterrupt:
        print("Interrupted by Ctrl-C.")
    finally:
        state.stop_event.set()
        if listener is not None:
            listener.stop()
            listener.join(timeout=1.0)
        if gripper_worker is not None:
            gripper_worker.join()
        robot.close()
    print("Keyboard control stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
