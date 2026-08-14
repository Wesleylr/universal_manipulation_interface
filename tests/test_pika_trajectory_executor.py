from unittest.mock import patch

import numpy as np

from scripts_real.eval_real_pika_utils.trajectory import PoseTrajectoryExecutor


class _FakeClock:
    def __init__(self):
        self.now = 100.0

    def monotonic(self):
        return self.now

    def wait(self, end_time, **_kwargs):
        self.now = max(self.now, float(end_time))


class _FakeRobot:
    def __init__(self, pose=None):
        self.pose = np.zeros(6, dtype=np.float64) if pose is None else np.asarray(pose, dtype=np.float64)
        self.commands = []

    def get_current_arm_pose(self, verbose=False):
        return self.pose.copy()

    def follow_arm_to_pose(self, pose, verbose=False):
        self.commands.append(np.asarray(pose, dtype=np.float64))
        return 0


def test_executor_streams_linear_position_and_slerp_rotation():
    robot = _FakeRobot()
    clock = _FakeClock()
    executor = PoseTrajectoryExecutor(
        robot,
        command_hz=100.0,
        max_pos_speed=100.0,
        max_rot_speed=100.0,
    )
    target = np.asarray([0.04, 0.0, 0.0, 0.0, 0.0, np.pi / 2.0])

    with (
        patch("scripts_real.eval_real_pika_utils.trajectory.time.monotonic", clock.monotonic),
        patch("scripts_real.eval_real_pika_utils.trajectory.precise_wait", clock.wait),
    ):
        executor.reset(np.zeros(6))
        result = executor.execute_waypoint(target, duration=0.04)

    commands = np.asarray(robot.commands)
    assert result.command_count == 5
    assert np.isclose(result.actual_duration_sec, 0.04)
    np.testing.assert_allclose(commands[0], np.zeros(6), atol=1e-6)
    np.testing.assert_allclose(commands[-1], target, atol=1e-6)
    assert np.isclose(commands[2, 0], 0.02, atol=1e-6)
    assert np.isclose(commands[2, 5], np.pi / 4.0, atol=1e-6)


def test_executor_extends_duration_to_respect_translation_speed_limit():
    robot = _FakeRobot()
    clock = _FakeClock()
    executor = PoseTrajectoryExecutor(
        robot,
        command_hz=10.0,
        max_pos_speed=0.1,
        max_rot_speed=100.0,
    )
    target = np.asarray([0.1, 0.0, 0.0, 0.0, 0.0, 0.0])

    with (
        patch("scripts_real.eval_real_pika_utils.trajectory.time.monotonic", clock.monotonic),
        patch("scripts_real.eval_real_pika_utils.trajectory.precise_wait", clock.wait),
    ):
        executor.reset(np.zeros(6))
        result = executor.execute_waypoint(target, duration=0.1)

    assert np.isclose(result.requested_duration_sec, 0.1)
    assert np.isclose(result.actual_duration_sec, 1.0)
    assert 11 <= result.command_count <= 12
    np.testing.assert_allclose(robot.commands[-1], target, atol=1e-6)


def test_executor_can_interrupt_a_waypoint_for_immediate_replanning():
    robot = _FakeRobot()
    clock = _FakeClock()
    executor = PoseTrajectoryExecutor(
        robot,
        command_hz=100.0,
        max_pos_speed=100.0,
        max_rot_speed=100.0,
    )
    target = np.asarray([0.1, 0.0, 0.0, 0.0, 0.0, 0.0])

    with (
        patch("scripts_real.eval_real_pika_utils.trajectory.time.monotonic", clock.monotonic),
        patch("scripts_real.eval_real_pika_utils.trajectory.precise_wait", clock.wait),
    ):
        executor.reset(np.zeros(6))
        result = executor.execute_waypoint(
            target,
            duration=0.1,
            should_stop=lambda: len(robot.commands) >= 2,
        )

    assert result.completed is False
    assert result.command_count == 2
    assert robot.commands[-1][0] < target[0]
