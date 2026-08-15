#!/usr/bin/env python3
"""Move the RealMan arm to a fixed TCP pose."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from umi.real_world.pika_real_env import (  # noqa: E402
    DEFAULT_ARM_IP,
    DEFAULT_ARM_PORT,
    DEFAULT_ARM_SPEED,
    PikaRobot,
)


# Input: [279 mm, 3.5 mm, 194 mm, 3.14 rad, 0 rad, 0 rad].
# RealMan's Cartesian API expects position in metres and rotation in radians.
TARGET_TCP_POSE = [0.29, 0, 0.188, 3.14, 0.0, 0.0]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Connect to the arm and move it. Without this flag, only print the target.",
    )
    parser.add_argument("--yes", action="store_true", help="Skip the typed confirmation in execute mode.")
    parser.add_argument("--arm-ip", default=DEFAULT_ARM_IP)
    parser.add_argument("--arm-port", type=int, default=DEFAULT_ARM_PORT)
    parser.add_argument("--speed", type=int, default=20)
    parser.add_argument(
        "--max-distance",
        type=float,
        default=1,
        help="Refuse moves farther than this many metres; use 0 to disable the check.",
    )
    parser.add_argument("--non-blocking", action="store_true", help="Return before the arm reaches the target.")
    return parser


def main(argv=None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    target_pose = list(TARGET_TCP_POSE)
    if not 1 <= args.speed <= 100:
        parser.error("--speed must be in [1, 100]")
    if args.max_distance < 0:
        parser.error("--max-distance must be non-negative")

    print(f"Target TCP pose [x, y, z, rx, ry, rz]: {target_pose}")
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
        distance = math.dist(current_pose[:3], target_pose[:3])
        print(f"Current TCP pose [x, y, z, rx, ry, rz]: {current_pose}")
        print(f"Translation distance to target: {distance:.6f} m")

        if args.max_distance and distance > args.max_distance:
            raise RuntimeError(
                f"Move refused: {distance:.6f} m exceeds --max-distance {args.max_distance:.6f} m"
            )
        if not args.yes:
            response = input("Type M to execute this Cartesian move: ").strip()
            if response != "M":
                print("Move cancelled.")
                return 1

        result = robot.move_arm_to_pose(
            target_pose,
            speed=args.speed,
            block=not args.non_blocking,
        )
        if result != 0:
            raise RuntimeError(f"Robot move command failed with return code {result}")
        print("Move command completed successfully.")
    finally:
        robot.disconnect_arm()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
