#!/usr/bin/env python3
"""Replay one synchronized Pika sensor episode on a RealMan arm and gripper.

The script is dry-run by default. With ``--execute``, the first chunk is
anchored to the initial actual TCP pose and later chunks continue from the
previous commanded target. Recorded Pika relative targets are converted with
the same geometry used by ``eval_real_pika.py`` and streamed to the robot.
Use ``--reverse-from-timestamp`` to replay backward from a synchronized data
timestamp through the beginning of the episode.
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.spatial.transform as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts_real.eval_real_pika_utils.geometry import (  # noqa: E402
    build_pika_to_rm_transform,
    format_float_list,
    model_action_to_pose7d,
    relative_action_to_target_pose,
)
from scripts_real.eval_real_pika_utils.replay import (  # noqa: E402
    build_pika_relative_actions,
    find_nearest_frame_for_timestamp,
    iter_replay_chunks,
    iter_reverse_replay_chunks,
    load_pika_episode,
)
from scripts_real.eval_real_pika_utils.trajectory import ThreadedPoseTrajectoryExecutor  # noqa: E402
from umi.real_world.pika_real_env import (  # noqa: E402
    DEFAULT_ARM_IP,
    DEFAULT_ARM_PORT,
    DEFAULT_GRIPPER_PORT,
    DEFAULT_PIKA_SDK_ROOT,
    PikaRobot,
)


DEFAULT_DATASET = Path(
    "/inspire/hdd/project/robot-dna/baojiachun-CZXS25130063/lirui/place_tissue_merged"
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--episode", default="0", help="Episode id, e.g. 0 or episode0")
    parser.add_argument("--pose-source", default="localization/pose/pika")
    parser.add_argument("--gripper-source", default="gripper/encoder/pika")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=None, help="Exclusive; defaults to the episode end")
    parser.add_argument(
        "--reverse-from-timestamp",
        type=float,
        default=None,
        metavar="TIMESTAMP",
        help=(
            "Replay backward from the synchronized frame nearest this dataset timestamp "
            "through frame 0. Cannot be combined with --start-frame/--end-frame."
        ),
    )
    parser.add_argument("--chunk-size", "--chunk", type=int, default=16)
    parser.add_argument(
        "--control-hz",
        type=float,
        default=0.0,
        help="Replay rate. <=0 uses the median synchronized pose rate.",
    )
    parser.add_argument("--execute", action="store_true", help="Connect hardware and execute. Default is dry-run.")
    parser.add_argument("--yes", action="store_true", help="Skip the typed confirmation in execute mode.")
    parser.add_argument("--no-keyboard", action="store_true", help="Disable the global q-to-stop listener.")
    parser.add_argument("--skip-initial-gripper", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("pika_sensor_replay_output"))

    parser.add_argument("--arm-ip", default=DEFAULT_ARM_IP)
    parser.add_argument("--arm-port", type=int, default=DEFAULT_ARM_PORT)
    parser.add_argument("--gripper-port", default=DEFAULT_GRIPPER_PORT)
    parser.add_argument("--pika-sdk-root", type=Path, default=DEFAULT_PIKA_SDK_ROOT)
    parser.add_argument("--arm-command-hz", type=float, default=125.0)
    parser.add_argument("--max-pos-speed", type=float, default=0.25, help="Interpolated TCP translation limit in m/s.")
    parser.add_argument("--max-rot-speed", type=float, default=0.6, help="Interpolated TCP rotation limit in rad/s.")

    parser.add_argument("--max-translation", type=float, default=0.5, help="Maximum chunk-relative Pika component (m).")
    parser.add_argument("--max-rotation", type=float, default=0.5, help="Maximum chunk-relative Pika rotvec component (rad).")
    parser.add_argument("--max-step-translation", type=float, default=0.08, help="Abort above this consecutive RM target distance (m).")
    parser.add_argument("--max-step-rotation", type=float, default=0.35, help="Abort above this consecutive RM target rotation (rad).")
    parser.add_argument("--gripper-min", type=float, default=0.0)
    parser.add_argument("--gripper-max", type=float, default=0.10)
    parser.add_argument(
        "--gripper-command-threshold",
        type=float,
        default=0.0005,
        help="Only resend the gripper after this much target change (m); use 0 to send every frame.",
    )
    parser.add_argument("--print-every", type=int, default=1)
    return parser


def _validate_common_args(args, parser: argparse.ArgumentParser) -> None:
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    if args.print_every < 1:
        parser.error("--print-every must be positive")
    if args.max_translation <= 0 or args.max_rotation <= 0:
        parser.error("--max-translation and --max-rotation must be positive")
    if args.max_step_translation <= 0 or args.max_step_rotation <= 0:
        parser.error("--max-step-translation and --max-step-rotation must be positive")
    if args.arm_command_hz <= 0 or args.max_pos_speed <= 0 or args.max_rot_speed <= 0:
        parser.error("--arm-command-hz, --max-pos-speed and --max-rot-speed must be positive")
    if args.gripper_command_threshold < 0:
        parser.error("--gripper-command-threshold must be non-negative")


def _resolve_replay_range(args, trajectory, parser: argparse.ArgumentParser) -> tuple[int, int, bool]:
    _validate_common_args(args, parser)
    num_frames = trajectory.num_frames
    if args.reverse_from_timestamp is not None:
        if args.start_frame != 0 or args.end_frame is not None:
            parser.error("--reverse-from-timestamp cannot be combined with --start-frame/--end-frame")
        try:
            start_frame = find_nearest_frame_for_timestamp(
                trajectory,
                args.reverse_from_timestamp,
            )
        except ValueError as exc:
            parser.error(str(exc))
        if start_frame == 0:
            parser.error("--reverse-from-timestamp resolves to frame 0; there are no earlier frames to replay")
        return start_frame, 0, True

    end_frame = num_frames if args.end_frame is None else args.end_frame
    if args.start_frame < 0 or args.start_frame >= num_frames - 1:
        parser.error(f"--start-frame must be in [0, {num_frames - 2}]")
    if end_frame <= args.start_frame + 1 or end_frame > num_frames:
        parser.error(f"--end-frame must be in [{args.start_frame + 2}, {num_frames}]")
    return args.start_frame, end_frame, False


def _iter_selected_chunks(start_frame: int, end_frame: int, chunk_size: int, reverse: bool):
    if reverse:
        return iter_reverse_replay_chunks(start_frame, chunk_size, stop_frame=end_frame)
    return iter_replay_chunks(start_frame, end_frame, chunk_size)


def _pose_distance(robot: PikaRobot, pose_a: np.ndarray, pose_b: np.ndarray) -> tuple[float, float]:
    pos_distance = float(np.linalg.norm(pose_b[:3] - pose_a[:3]))
    mat_a = robot.arm_pose_to_matrix(pose_a)
    mat_b = robot.arm_pose_to_matrix(pose_b)
    rot_distance = float(st.Rotation.from_matrix(mat_a[:3, :3].T @ mat_b[:3, :3]).magnitude())
    return pos_distance, rot_distance



def _q_requested(key_counter, key_code_cls) -> bool:
    if key_counter is None:
        return False
    return any(event == key_code_cls(char="q") for event in key_counter.get_press_events())


@dataclass
class _GripperRequest:
    distance_m: float
    label: str
    done: threading.Event = field(default_factory=threading.Event)
    error: BaseException | None = None


class _AsyncGripperWorker:
    """Execute Pika serial commands without blocking the arm follow thread."""

    def __init__(self, robot: PikaRobot) -> None:
        self._robot = robot
        self._requests: queue.Queue[_GripperRequest | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._worker_error: BaseException | None = None

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("Gripper worker has already been started")
        self._thread = threading.Thread(
            target=self._run,
            name="pika-gripper-worker",
            daemon=True,
        )
        self._thread.start()
        if not self._ready.wait(timeout=5.0):
            raise RuntimeError("Timed out starting the gripper worker")
        self.raise_if_failed()

    def submit(self, distance_m: float, label: str, *, wait: bool = False) -> _GripperRequest:
        if self._thread is None:
            raise RuntimeError("Gripper worker has not been started")
        self.raise_if_failed()
        request = _GripperRequest(distance_m=float(distance_m), label=label)
        self._requests.put(request)
        if wait:
            while not request.done.wait(timeout=0.1):
                self.raise_if_failed()
            if request.error is not None:
                raise RuntimeError(f"{label} failed") from request.error
            self.raise_if_failed()
        return request

    def raise_if_failed(self) -> None:
        if self._worker_error is not None:
            raise RuntimeError("Gripper worker failed") from self._worker_error

    def close(self) -> None:
        if self._thread is None:
            return
        self._requests.put(None)
        self._thread.join()
        self._thread = None
        self.raise_if_failed()

    def _run(self) -> None:
        active_request = None
        self._ready.set()
        try:
            while True:
                request = self._requests.get()
                if request is None:
                    break
                active_request = request
                try:
                    self._robot.set_gripper_distance(request.distance_m, label=request.label)
                except BaseException as exc:
                    request.error = exc
                    raise
                finally:
                    request.done.set()
                    active_request = None
        except BaseException as exc:
            self._worker_error = exc
            if active_request is not None:
                active_request.error = exc
                active_request.done.set()
            while True:
                try:
                    request = self._requests.get_nowait()
                except queue.Empty:
                    break
                if request is not None:
                    request.error = exc
                    request.done.set()



def _dry_run(trajectory, start_frame: int, end_frame: int, reverse: bool, args) -> None:
    print("DRY-RUN: hardware will not be initialized. Add --execute to move the robot.")
    for chunk_idx, (base_frame, target_frames) in enumerate(
        _iter_selected_chunks(start_frame, end_frame, args.chunk_size, reverse)
    ):
        actions = build_pika_relative_actions(trajectory, base_frame, target_frames)
        print(
            f"chunk={chunk_idx} base_frame={base_frame} "
            f"target_frames={target_frames[0]}..{target_frames[-1]} steps={len(actions)}"
        )
        for local_idx, (frame_idx, action) in enumerate(zip(target_frames, actions)):
            pose7d = model_action_to_pose7d(action)
            if np.any(np.abs(pose7d[:3]) > args.max_translation):
                raise RuntimeError(
                    f"Frame {frame_idx} exceeds --max-translation in dry-run: {pose7d[:3].tolist()}"
                )
            if np.any(np.abs(pose7d[3:6]) > args.max_rotation):
                raise RuntimeError(
                    f"Frame {frame_idx} exceeds --max-rotation in dry-run: {pose7d[3:6].tolist()}"
                )
            if not args.gripper_min <= float(action[9]) <= args.gripper_max:
                raise RuntimeError(
                    f"Frame {frame_idx} gripper target out of bounds in dry-run: {float(action[9]):.6f} m"
                )
            if local_idx % args.print_every != 0 and local_idx != len(actions) - 1:
                continue
            print(
                f"  frame={int(frame_idx)} pika_relative_xyz_rotvec_gripper="
                f"{format_float_list(pose7d)}"
            )


def _execute_replay(
    trajectory,
    start_frame: int,
    end_frame: int,
    reverse: bool,
    control_hz: float,
    args,
) -> None:
    if not args.yes:
        print("WARNING: this will move the real arm and gripper.")
        response = input("Type r to continue: ").strip()
        if response != "r":
            print("Replay cancelled.")
            return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / f"replay_{trajectory.episode_dir.name}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    pika_to_rm_transform = build_pika_to_rm_transform()
    robot = PikaRobot(
        arm_ip=args.arm_ip,
        arm_port=args.arm_port,
        gripper_port=args.gripper_port,
        pika_sdk_root=args.pika_sdk_root,
    )

    key_counter = None
    key_code_cls = None
    trajectory_executor = None
    gripper_worker = None
    try:
        robot.start(
            connect_arm=True,
            connect_gripper=True,
            connect_cameras=False,
            enable_gripper=True,
        )
        initial_rm_pose = np.asarray(robot.get_current_arm_pose(verbose=False), dtype=np.float32)
        trajectory_executor = ThreadedPoseTrajectoryExecutor(
            robot,
            command_hz=args.arm_command_hz,
            max_pos_speed=args.max_pos_speed,
            max_rot_speed=args.max_rot_speed,
        )
        trajectory_executor.start(initial_rm_pose)
        gripper_worker = _AsyncGripperWorker(robot)
        gripper_worker.start()
        print(f"Arm follow thread running continuously at {args.arm_command_hz:.1f} Hz.")
        if not args.skip_initial_gripper:
            initial_gripper = float(trajectory.gripper_distances[start_frame])
            if not args.gripper_min <= initial_gripper <= args.gripper_max:
                raise ValueError(f"Initial gripper target out of bounds: {initial_gripper:.6f} m")
            gripper_worker.submit(initial_gripper, label="Initial replay gripper", wait=True)
            last_gripper_command = initial_gripper
        else:
            last_gripper_command = None

        if not args.no_keyboard:
            from umi.real_world.keystroke_counter import KeyCode, KeystrokeCounter

            key_counter = KeystrokeCounter()
            key_counter.start()
            key_code_cls = KeyCode
            print("Press q to stop submitting new replay commands.")

        dt = 1.0 / control_hz
        command_anchor = initial_rm_pose.copy()
        with log_path.open("w", encoding="utf-8") as log_file:
            for chunk_idx, (base_frame, target_frames) in enumerate(
                _iter_selected_chunks(start_frame, end_frame, args.chunk_size, reverse)
            ):
                if _q_requested(key_counter, key_code_cls):
                    print("q pressed; stopping before the next chunk.")
                    break

                base_rm_pose = command_anchor.copy()
                actions = build_pika_relative_actions(trajectory, base_frame, target_frames)
                print(
                    f"chunk={chunk_idx} base_frame={base_frame} "
                    f"targets={target_frames[0]}..{target_frames[-1]} "
                    f"anchor_rm_pose={format_float_list(base_rm_pose)}"
                )

                converted = []
                previous_target = base_rm_pose
                for frame_idx, action in zip(target_frames, actions):
                    target_pose, gripper_distance, debug = relative_action_to_target_pose(
                        action,
                        base_rm_pose,
                        robot=robot,
                        max_translation=args.max_translation,
                        max_rotation=args.max_rotation,
                        pika_to_rm_transform=pika_to_rm_transform,
                    )
                    if not np.allclose(
                        debug["pika_delta_pose"],
                        debug["clipped_pika_delta_pose"],
                        rtol=1e-5,
                        atol=1e-6,
                    ):
                        raise RuntimeError(
                            f"Frame {frame_idx} exceeds chunk-relative limits; refusing clipped replay: "
                            f"raw={debug['pika_delta_pose'].tolist()}, "
                            f"clipped={debug['clipped_pika_delta_pose'].tolist()}"
                        )
                    if not args.gripper_min <= gripper_distance <= args.gripper_max:
                        raise RuntimeError(
                            f"Frame {frame_idx} gripper target out of bounds: {gripper_distance:.6f} m"
                        )
                    pos_step, rot_step = _pose_distance(robot, previous_target, target_pose)
                    if pos_step > args.max_step_translation or rot_step > args.max_step_rotation:
                        raise RuntimeError(
                            f"Frame {frame_idx} exceeds consecutive target limits: "
                            f"translation={pos_step:.6f} m, rotation={rot_step:.6f} rad"
                        )
                    converted.append((int(frame_idx), action, target_pose, gripper_distance, debug, pos_step, rot_step))
                    previous_target = target_pose

                chunk_deadline = time.monotonic()
                stopped = False
                for local_idx, item in enumerate(converted):
                    frame_idx, action, target_pose, gripper_distance, debug, pos_step, rot_step = item
                    if _q_requested(key_counter, key_code_cls):
                        print("q pressed; stopping before the next action.")
                        stopped = True
                        break
                    send_gripper = (
                        last_gripper_command is None
                        or abs(gripper_distance - last_gripper_command) >= args.gripper_command_threshold
                    )
                    if send_gripper:
                        gripper_worker.submit(gripper_distance, label="Replay gripper")
                    chunk_deadline += dt
                    trajectory_execution = trajectory_executor.execute_waypoint(
                        target_pose,
                        target_time=chunk_deadline,
                    )
                    command_anchor = target_pose.copy()
                    gripper_worker.raise_if_failed()
                    if send_gripper:
                        last_gripper_command = gripper_distance
                    if local_idx % args.print_every == 0 or local_idx == len(converted) - 1:
                        print(
                            f"  frame={frame_idx} target_rm_pose={format_float_list(target_pose)} "
                            f"gripper={gripper_distance:.5f}"
                        )
                    record = {
                        "chunk": chunk_idx,
                        "base_frame": base_frame,
                        "frame": frame_idx,
                        "direction": "reverse" if reverse else "forward",
                        "data_timestamp": float(trajectory.timestamps[frame_idx]),
                        "timestamp": time.time(),
                        "anchor_rm_pose": base_rm_pose.tolist(),
                        "anchor_source": "initial_actual_tcp" if chunk_idx == 0 else "previous_commanded_target",
                        "raw_action": action.tolist(),
                        "pika_delta_pose": debug["pika_delta_pose"].tolist(),
                        "rm_delta_pose": debug["rm_delta_pose"].tolist(),
                        "target_rm_pose": target_pose.tolist(),
                        "gripper": gripper_distance,
                        "gripper_command_sent": send_gripper,
                        "target_step_translation_m": pos_step,
                        "target_step_rotation_rad": rot_step,
                        "interpolation": {
                            "requested_duration_sec": trajectory_execution.requested_duration_sec,
                            "actual_duration_sec": trajectory_execution.actual_duration_sec,
                            "command_count": trajectory_execution.command_count,
                        },
                    }
                    log_file.write(json.dumps(record) + "\n")
                    log_file.flush()

                print(f"chunk={chunk_idx} commanded_end_rm_pose={format_float_list(command_anchor)}")
                if stopped:
                    break
        print(f"Replay log: {log_path}")
    finally:
        cleanup_errors = []
        if key_counter is not None:
            key_counter.stop()

        if trajectory_executor is not None:
            try:
                trajectory_executor.close()
            except BaseException as exc:
                cleanup_errors.append(exc)
        robot.close()
        if cleanup_errors and sys.exc_info()[0] is None:
            raise cleanup_errors[0]


def main(argv=None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    trajectory = load_pika_episode(
        args.dataset,
        args.episode,
        pose_source=args.pose_source,
        gripper_source=args.gripper_source,
    )
    start_frame, end_frame, reverse = _resolve_replay_range(args, trajectory, parser)
    control_hz = trajectory.estimated_hz if args.control_hz <= 0 else float(args.control_hz)
    if control_hz <= 0:
        parser.error("--control-hz must be positive, or <=0 to use a valid recorded rate")

    print(f"Episode: {trajectory.episode_dir}")
    if reverse:
        print(
            f"Frames: {trajectory.num_frames}; reverse replay: "
            f"frame {start_frame} (timestamp={trajectory.timestamps[start_frame]:.9f}) -> "
            f"frame 0 (timestamp={trajectory.timestamps[0]:.9f}); "
            f"requested_timestamp={args.reverse_from_timestamp:.9f}; "
            f"chunk_size={args.chunk_size}; control_hz={control_hz:.3f}"
        )
    else:
        print(
            f"Frames: {trajectory.num_frames}; replay range: [{start_frame}, {end_frame}); "
            f"chunk_size={args.chunk_size}; control_hz={control_hz:.3f}"
        )
    if args.execute:
        _execute_replay(trajectory, start_frame, end_frame, reverse, control_hz, args)
    else:
        _dry_run(trajectory, start_frame, end_frame, reverse, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
