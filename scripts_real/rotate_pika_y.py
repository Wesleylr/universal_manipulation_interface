#!/usr/bin/env python3
"""Rotate the RealMan TCP by a relative angle around the Pika +Y axis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts_real.eval_real_pika import (  # noqa: E402
    DEFAULT_ARM_IP,
    DEFAULT_ARM_PORT,
    DEFAULT_GRIPPER_PORT,
    DEFAULT_PIKA_SDK_ROOT,
    PikaRobot,
    build_pika_to_rm_transform,
    delta_pose_to_relative_mat,
    transform_pose_mat,
)


def build_pika_y_rotation_delta(degrees: float) -> np.ndarray:
    pika_delta_pose = np.zeros(6, dtype=np.float32)
    pika_delta_pose[4] = np.deg2rad(float(degrees))
    return pika_delta_pose


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Rotate RealMan TCP around the Pika +Y axis.")
    parser.add_argument("--degrees", type=float, default=30.0, help="Relative rotation around Pika +Y in degrees.")
    parser.add_argument("--execute", action="store_true", help="Execute the target pose. Default is dry-run.")
    parser.add_argument("--arm-ip", default=DEFAULT_ARM_IP)
    parser.add_argument("--arm-port", type=int, default=DEFAULT_ARM_PORT)
    parser.add_argument("--arm-speed", type=int, default=15)
    parser.add_argument("--arm-blocking", action="store_true", default=True)
    parser.add_argument("--no-arm-blocking", dest="arm_blocking", action="store_false")
    parser.add_argument("--gripper-port", default=DEFAULT_GRIPPER_PORT)
    parser.add_argument("--pika-sdk-root", type=Path, default=DEFAULT_PIKA_SDK_ROOT)
    args = parser.parse_args(argv)

    robot = PikaRobot(
        arm_ip=args.arm_ip,
        arm_port=args.arm_port,
        gripper_port=args.gripper_port,
        pika_sdk_root=args.pika_sdk_root,
        arm_speed=args.arm_speed,
    )

    try:
        robot.start(connect_arm=True, connect_gripper=False, connect_cameras=False)
        current_pose = np.asarray(robot.get_current_arm_pose(), dtype=np.float32)

        pika_delta_pose = build_pika_y_rotation_delta(args.degrees)
        pika_rel_mat = delta_pose_to_relative_mat(pika_delta_pose)
        rm_rel_mat = transform_pose_mat(pika_rel_mat, build_pika_to_rm_transform())
        rm_delta_pose = robot.arm_matrix_to_pose(rm_rel_mat)
        target_pose = robot.apply_arm_delta_pose(current_pose, rm_delta_pose)

        print(f"Current RM TCP pose: {current_pose.tolist()}")
        print(f"Pika delta pose [x,y,z,rx,ry,rz]: {pika_delta_pose.tolist()}")
        print(f"RM relative xyz from Pika +Y rotation: {rm_rel_mat[:3, 3].astype(np.float32).tolist()}")
        print(f"RM delta pose for rm_algo_pose_move: {rm_delta_pose.tolist()}")
        print(f"Target RM TCP pose: {target_pose.tolist()}")

        if args.execute:
            robot.move_arm_to_pose(target_pose.astype(float).tolist(), speed=args.arm_speed, block=args.arm_blocking)
        else:
            print("Dry-run only. Re-run with --execute to move the arm.")
    finally:
        robot.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
