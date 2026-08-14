#!/usr/bin/env python3
"""Real-machine evaluator for the Pika pick-place diffusion policy."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parent.parent
DIFFUSION_POLICY_ROOT = REPO_ROOT / "diffusion_policy"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(DIFFUSION_POLICY_ROOT) not in sys.path:
    sys.path.insert(0, str(DIFFUSION_POLICY_ROOT))

from scripts_real.eval_real_pika_utils.camera import (  # noqa: E402
    build_camera_visualization,
    detect_fisheye_camera_index,
    show_camera_visualization,
    wait_with_camera_visualization,
)
from scripts_real.eval_real_pika_utils.control import (  # noqa: E402
    execute_pika_axis_test,
    execute_target_pose,
    is_clipped,
    tcp_pose_error,
    wait_until_tcp_near_target,
)
from scripts_real.eval_real_pika_utils.geometry import (  # noqa: E402
    PIKA_ORIGIN_IN_RM,
    PIKA_TO_RM_ROT,
    RM_TO_PIKA_ROT,
    build_frame_transform,
    build_pika_to_rm_transform,
    build_rm_to_pika_transform,
    clip_pika_relative_action_mat,
    delta_pose_to_relative_mat,
    format_float_list,
    mat_to_pose10d,
    mat_to_rot6d,
    model_action_to_pose7d,
    normalize_vectors,
    pose10d_to_mat,
    relative_action_to_target_pose,
    relative_mat_to_delta_pose,
    rot6d_to_mat,
    select_executable_action_window,
    transform_pose_mat,
)
from scripts_real.eval_real_pika_utils.fsm import (  # noqa: E402
    GripperAutoTransitionEvaluator,
    InferenceControl,
    TaskFSM,
)
from scripts_real.eval_real_pika_utils.observation import (  # noqa: E402
    append_obs,
    build_policy_obs_batch,
    capture_raw_observation,
    depth_to_tensor,
    image_to_tensor,
    load_policy,
    obs_history_length,
)
from scripts_real.eval_real_pika_utils.trajectory import PoseTrajectoryExecutor  # noqa: E402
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
DEFAULT_TASK_CONFIG = REPO_ROOT / "scripts_real" / "task_configs" / "place_food.yaml"


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Evaluate a trained Pika real-robot checkpoint.")
    parser.add_argument("--checkpoint", "-c", type=Path, default=None, help="Path to diffusion_policy .ckpt")
    parser.add_argument("--output-dir", type=Path, default=Path("pika_real_eval_output"))
    parser.add_argument(
        "--task-config",
        type=Path,
        default=DEFAULT_TASK_CONFIG,
        help="YAML file defining the ordered task FSM states.",
    )
    parser.add_argument(
        "--auto-fsm",
        dest="auto_fsm",
        action="store_true",
        default=True,
        help="Enable config-driven automatic FSM transitions during real execution (default).",
    )
    parser.add_argument(
        "--no-auto-fsm",
        dest="auto_fsm",
        action="store_false",
        help="Disable automatic FSM transitions; q/n/b/r manual controls remain available.",
    )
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
    parser.add_argument("--arm-ip", default=DEFAULT_ARM_IP)
    parser.add_argument("--arm-port", type=int, default=DEFAULT_ARM_PORT)
    parser.add_argument("--arm-command-hz", type=float, default=125.0)
    parser.add_argument("--max-pos-speed", type=float, default=0.25, help="Interpolated TCP translation limit in m/s.")
    parser.add_argument("--max-rot-speed", type=float, default=0.6, help="Interpolated TCP rotation limit in rad/s.")
    parser.add_argument("--test-duration", type=float, default=1.0, help="Requested duration for a Pika axis test.")
    parser.add_argument("--move-to-start-duration", type=float, default=3.0)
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
    task_fsm = TaskFSM.from_config(args.task_config)
    if args.control_hz <= 0 or args.arm_command_hz <= 0:
        parser.error("--control-hz and --arm-command-hz must be positive")
    if args.max_pos_speed <= 0 or args.max_rot_speed <= 0:
        parser.error("--max-pos-speed and --max-rot-speed must be positive")
    if args.test_duration <= 0 or args.move_to_start_duration <= 0:
        parser.error("--test-duration and --move-to-start-duration must be positive")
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
        try:
            robot.start(connect_arm=True, connect_gripper=False, connect_cameras=False)
            trajectory_executor = PoseTrajectoryExecutor(
                robot,
                command_hz=args.arm_command_hz,
                max_pos_speed=args.max_pos_speed,
                max_rot_speed=args.max_rot_speed,
            )
            execute_pika_axis_test(
                robot,
                trajectory_executor,
                axis=test_axes[0],
                distance_m=args.test_distance,
                pika_to_rm_transform=pika_to_rm_transform,
                duration=args.test_duration,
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
        print(f"task_fsm: {task_fsm.task_name}")
        print(f"fsm_states: {[state.state_id for state in task_fsm.states]}")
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
    inference_control = InferenceControl()
    auto_transition_evaluator = GripperAutoTransitionEvaluator()

    try:
        robot.start(
            connect_arm=True,
            connect_gripper=True,
            connect_cameras=True,
            enable_gripper=True,
            camera_warmup_frames=args.camera_warmup_frames,
            fisheye_timeout=args.fisheye_timeout,
        )
        trajectory_executor = PoseTrajectoryExecutor(
            robot,
            command_hz=args.arm_command_hz,
            max_pos_speed=args.max_pos_speed,
            max_rot_speed=args.max_rot_speed,
        )
        if args.execute and args.move_to_start:
            print(f"Move to start TCP pose before eval: {args.start_tcp_pose}")
            trajectory_executor.reset()
            start_move = trajectory_executor.execute_waypoint(
                np.asarray(args.start_tcp_pose, dtype=np.float32),
                duration=args.move_to_start_duration,
            )
            print(f"Start move interpolation: {start_move}")
        start_rm_tcp_pose = np.asarray(robot.get_current_arm_pose(verbose=False), dtype=np.float32)
        start_rm_tcp_pose_mat = robot.arm_pose_to_matrix(start_rm_tcp_pose)
        trajectory_executor.reset(start_rm_tcp_pose)
        task_fsm.start(start_rm_tcp_pose)
        inference_control.start_terminal_listener()

        mode = "EXECUTE" if args.execute else "DRY-RUN"
        print(f"Starting real eval in {mode} mode (interpolated rm_movep_follow). Log: {log_path}")
        print(f"Task FSM: {task_fsm.task_name}; initial state: {task_fsm.current_state.state_id}")

        camera_window_created = False

        def process_state_move(offset: int) -> None:
            tcp_pose = np.asarray(robot.get_current_arm_pose(verbose=False), dtype=np.float32)
            transition = task_fsm.move(offset, tcp_pose)
            if transition is None:
                boundary = "last" if offset > 0 else "first"
                print(f"FSM already at the {boundary} state: {task_fsm.current_state.state_id}")
                return
            print(
                f"FSM transition: {transition['from_state_id']} -> {transition['to_state_id']}; "
                f"state_start_realman_tcp_pose={transition['state_start_realman_tcp_pose']}",
                flush=True,
            )

        def pump_camera_events() -> bool:
            if not camera_window_created:
                time.sleep(0.05)
                return False
            key = cv2.waitKey(50) & 0xFF
            inference_control.handle_key(key)
            return key == 27

        def wait_if_paused() -> tuple[float, bool]:
            return inference_control.wait_until_resumed(
                process_state_move,
                pump_camera_events if args.visualize_cameras else None,
            )

        def capture_history_observation() -> bool:
            nonlocal camera_window_created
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
                    key_handler=inference_control.handle_key,
                )
            else:
                obs = capture_raw_observation(robot, shape_meta, args.fisheye_timeout)
                stop = False
            append_obs(history, obs, n_obs_steps=n_obs_steps)
            return stop

        def wait_until_control_deadline(deadline: float) -> tuple[bool, bool]:
            """Return (stop requested, inference interruption requested)."""
            while True:
                if inference_control.interruption_requested:
                    return False, True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False, False
                wait_chunk = min(0.05, remaining)
                if args.visualize_cameras:
                    stop = wait_with_camera_visualization(
                        robot,
                        duration_sec=wait_chunk,
                        fisheye_timeout=args.fisheye_timeout,
                        window_name=args.camera_vis_window,
                        panel_width=args.camera_vis_panel_width,
                        vis_fps=args.camera_vis_fps,
                        key_handler=inference_control.handle_key,
                        should_stop=lambda: inference_control.interruption_requested,
                    )
                    if stop:
                        return True, False
                else:
                    time.sleep(wait_chunk)

        print(f"Filling observation history with {n_obs_steps} real samples at {args.control_hz:.3f} Hz")
        history_deadline = time.monotonic()
        for history_idx in range(n_obs_steps):
            _, stop_requested = wait_if_paused()
            if stop_requested:
                print("Camera visualization exit requested while filling observation history.")
                return 0
            inference_control.take_replan_request()
            if capture_history_observation():
                print("Camera visualization exit requested while filling observation history.")
                return 0
            if history_idx < n_obs_steps - 1:
                history_deadline += dt
                stop_requested, _ = wait_until_control_deadline(history_deadline)
                if stop_requested:
                    print("Camera visualization exit requested while filling observation history.")
                    return 0
        if obs_history_length(history) != n_obs_steps:
            raise RuntimeError(
                f"Failed to fill observation history: expected {n_obs_steps}, "
                f"got {obs_history_length(history)}"
            )

        transition_cursor = 0
        fresh_observation_required = False
        with log_path.open("w", encoding="utf-8") as f:
            for step_idx in range(args.max_steps):
                stop_requested = False
                while True:
                    paused_for, stop_requested = wait_if_paused()
                    replan_key_pressed = inference_control.take_replan_request()
                    if stop_requested:
                        print("Camera visualization exit requested; stopping eval loop.")
                        break
                    if paused_for > 0.0 or replan_key_pressed:
                        fresh_observation_required = True
                    if fresh_observation_required:
                        if capture_history_observation():
                            print("Camera visualization exit requested; stopping eval loop.")
                            stop_requested = True
                            break
                        current_rm_pose = history["_rm_tcp_pose"][-1].numpy().astype(np.float32)
                        trajectory_executor.reset(current_rm_pose)
                        fresh_observation_required = False
                    # q/p can arrive while camera capture is blocking. Never enter
                    # policy inference until controls are stable around a fresh frame.
                    if inference_control.interruption_requested:
                        fresh_observation_required = True
                        continue
                    break
                if stop_requested:
                    break

                prediction_fsm = task_fsm.snapshot()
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
                replan_requested = False
                action_deadline = time.monotonic()
                for action_idx in range(n_exec):
                    if inference_control.interruption_requested:
                        paused_for, stop_requested = wait_if_paused()
                        inference_control.take_replan_request()
                        replan_requested = True
                        fresh_observation_required = True
                        if stop_requested:
                            print("Camera visualization exit requested; stopping eval loop.")
                        break
                    raw_action = action_seq[action_idx]
                    model_action_idx = model_action_start_idx + action_idx
                    model_pose7d = model_action_to_pose7d(raw_action)
                    print(
                        f"step={step_idx} action_idx={action_idx} model_action_idx={model_action_idx} "
                        f"model_output_xyz_rotvec_gripper={format_float_list(model_pose7d)}"
                    )
                    target_pose, gripper_distance, action_debug = relative_action_to_target_pose(
                        raw_action,
                        base_rm_pose,
                        robot=robot,
                        max_translation=args.max_translation,
                        max_rotation=args.max_rotation,
                        pika_to_rm_transform=pika_to_rm_transform,
                    )
                    clipped_gripper = float(np.clip(gripper_distance, args.gripper_min, args.gripper_max))
                    if is_clipped(action_debug["pika_delta_pose"], action_debug["clipped_pika_delta_pose"]):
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
                    action_deadline += dt
                    trajectory_execution = None
                    if args.execute:
                        trajectory_execution = execute_target_pose(
                            robot,
                            trajectory_executor,
                            target_pose,
                            clipped_gripper,
                            target_time=action_deadline,
                            should_stop=lambda: inference_control.interruption_requested,
                        )
                    action_record = {
                        "model_action_idx": model_action_idx,
                        "raw_action": raw_action.tolist(),
                        "target_pose": target_pose.tolist(),
                        "pika_delta_pose": action_debug["pika_delta_pose"].tolist(),
                        "clipped_pika_delta_pose": action_debug["clipped_pika_delta_pose"].tolist(),
                        "rm_delta_pose": action_debug["rm_delta_pose"].tolist(),
                        "gripper": clipped_gripper,
                    }
                    if trajectory_execution is not None:
                        action_record["interpolation"] = {
                            "requested_duration_sec": trajectory_execution.requested_duration_sec,
                            "actual_duration_sec": trajectory_execution.actual_duration_sec,
                            "command_count": trajectory_execution.command_count,
                            "completed": trajectory_execution.completed,
                        }
                        if not trajectory_execution.completed:
                            replan_requested = True

                    if inference_control.interruption_requested or replan_requested:
                        paused_for, stop_requested = wait_if_paused()
                        inference_control.take_replan_request()
                        replan_requested = True
                        fresh_observation_required = True
                        action_record["interrupted_for_replan"] = True
                        executed.append(action_record)
                        if stop_requested:
                            print("Camera visualization exit requested; stopping eval loop.")
                        break

                    stop_requested, interrupted = wait_until_control_deadline(action_deadline)
                    if stop_requested:
                        print("Camera visualization exit requested; stopping eval loop.")
                        executed.append(action_record)
                        break
                    if interrupted:
                        paused_for, stop_requested = wait_if_paused()
                        inference_control.take_replan_request()
                        replan_requested = True
                        fresh_observation_required = True
                        action_record["interrupted_for_replan"] = True
                        executed.append(action_record)
                        if stop_requested:
                            print("Camera visualization exit requested; stopping eval loop.")
                        break

                    if args.execute and args.wait_before_obs:
                        tcp_wait = wait_until_tcp_near_target(
                            robot,
                            target_pose,
                            pos_tol_m=args.tcp_pos_tol,
                            rot_tol_rad=args.tcp_rot_tol,
                            timeout_sec=args.tcp_wait_timeout_sec,
                            poll_sec=args.tcp_wait_poll_sec,
                            should_stop=lambda: inference_control.interruption_requested,
                        )
                        action_record["tcp_wait"] = tcp_wait
                        print(
                            f"[tcp-wait] step={step_idx} action_idx={action_idx} "
                            f"reached={tcp_wait['reached']} "
                            f"pos_err_mm={tcp_wait['pos_error_m'] * 1000.0:.2f} "
                            f"rot_err_deg={np.rad2deg(tcp_wait['rot_error_rad']):.2f} "
                            f"attempts={tcp_wait['attempts']}"
                        )
                        if tcp_wait.get("interrupted", False):
                            paused_for, stop_requested = wait_if_paused()
                            inference_control.take_replan_request()
                            replan_requested = True
                            fresh_observation_required = True
                            action_record["interrupted_for_replan"] = True
                            executed.append(action_record)
                            if stop_requested:
                                print("Camera visualization exit requested; stopping eval loop.")
                            break

                    if capture_history_observation():
                        print("Camera visualization exit requested; stopping eval loop.")
                        stop_requested = True
                    action_record["history_length"] = obs_history_length(history)
                    if args.auto_fsm and args.execute and not stop_requested:
                        actual_gripper_m = float(
                            history["_gripper_distance"][-1].numpy().astype(np.float32).reshape(-1)[0]
                        )
                        auto_transition_evidence = auto_transition_evaluator.observe(
                            task_fsm,
                            model_gripper_m=gripper_distance,
                            actual_gripper_m=actual_gripper_m,
                        )
                        action_record["actual_gripper_m"] = actual_gripper_m
                        action_record["fsm_auto_transition_evaluation"] = auto_transition_evidence
                        if auto_transition_evidence["triggered"]:
                            state_start_pose = history["_rm_tcp_pose"][-1].numpy().astype(np.float32)
                            transition = task_fsm.move(
                                1,
                                state_start_pose,
                                reason="automatic_gripper",
                                details=auto_transition_evidence,
                            )
                            if transition is not None:
                                action_record["fsm_auto_transition"] = transition
                                replan_requested = True
                                trajectory_executor.reset(state_start_pose)
                                print(
                                    f"FSM automatic transition: {transition['from_state_id']} -> "
                                    f"{transition['to_state_id']} "
                                    f"(model={gripper_distance * 1000.0:.1f} mm, "
                                    f"actual={actual_gripper_m * 1000.0:.1f} mm, "
                                    f"contact={auto_transition_evidence['contact_detected']})",
                                    flush=True,
                                )
                    executed.append(action_record)
                    if inference_control.interruption_requested:
                        paused_for, pause_stop_requested = wait_if_paused()
                        stop_requested = stop_requested or pause_stop_requested
                        inference_control.take_replan_request()
                        replan_requested = True
                        fresh_observation_required = True
                    if stop_requested:
                        break
                    if replan_requested:
                        break

                fsm_transitions = task_fsm.transitions_since(transition_cursor)
                transition_cursor = task_fsm.transition_count
                record = {
                    "step": step_idx,
                    "timestamp": time.time(),
                    "execute": bool(args.execute),
                    "arm_command_mode": "interpolated_rm_movep_follow",
                    "arm_command_hz": args.arm_command_hz,
                    "max_pos_speed": args.max_pos_speed,
                    "max_rot_speed": args.max_rot_speed,
                    "wait_before_obs": bool(args.wait_before_obs),
                    "auto_fsm_enabled": bool(args.auto_fsm and args.execute),
                    "fsm": prediction_fsm,
                    "fsm_at_record_end": task_fsm.snapshot(),
                    "fsm_transitions": fsm_transitions,
                    "replan_requested": replan_requested,
                    "actions": executed,
                }
                f.write(json.dumps(record) + "\n")
                f.flush()

                if stop_requested:
                    break
    finally:
        inference_control.close()
        if args.visualize_cameras:
            try:
                cv2.destroyWindow(args.camera_vis_window)
            except cv2.error:
                pass
        robot.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
