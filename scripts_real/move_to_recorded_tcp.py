#!/usr/bin/env python3
"""Move the RealMan arm to a recorded absolute TCP pose."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from umi.real_world.pika_real_env import (  # noqa: E402
    DEFAULT_ARM_IP,
    DEFAULT_ARM_PORT,
    PikaRobot,
)


DEFAULT_TARGET_TCP_POSE = [
    0.322410,
    -0.086936,
    0.369255,
    3.048,
    -0.134,
    0.126,
]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Move the RealMan arm to the recorded absolute TCP pose."
    )
    parser.add_argument(
        "--target",
        type=float,
        nargs=6,
        metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
        default=DEFAULT_TARGET_TCP_POSE,
        help="Absolute RealMan TCP pose: xyz in meters and rotation in radians.",
    )
    parser.add_argument("--arm-ip", default=DEFAULT_ARM_IP)
    parser.add_argument("--arm-port", type=int, default=DEFAULT_ARM_PORT)
    parser.add_argument(
        "--speed",
        type=int,
        default=10,
        help="RealMan linear-move speed percentage in [1, 100].",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Connect and execute the move. Default is dry-run.",
    )
    args = parser.parse_args(argv)

    target_pose = np.asarray(args.target, dtype=np.float64)
    if not np.all(np.isfinite(target_pose)):
        parser.error("--target must contain only finite values")
    if not 1 <= args.speed <= 100:
        parser.error("--speed must be in [1, 100]")

    print(f"Target RM TCP pose [x,y,z,rx,ry,rz]: {target_pose.tolist()}")
    if not args.execute:
        print("Dry-run only. Re-run with --execute to move the arm.")
        return 0

    robot = PikaRobot(
        arm_ip=args.arm_ip,
        arm_port=args.arm_port,
        arm_speed=args.speed,
    )
    try:
        robot.start(connect_arm=True, connect_gripper=False, connect_cameras=False)
        current_pose = robot.get_current_arm_pose(verbose=False)
        print(f"Current RM TCP pose: {current_pose}")
        result = robot.move_arm_to_pose(
            target_pose.tolist(),
            speed=args.speed,
            block=True,
        )
        if result != 0:
            raise RuntimeError(f"RealMan rm_movel failed with return code {result}")
        final_pose = robot.get_current_arm_pose(verbose=False)
        print(f"Final RM TCP pose: {final_pose}")
    finally:
        robot.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
