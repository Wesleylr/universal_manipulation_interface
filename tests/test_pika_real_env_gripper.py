import pytest

from umi.real_world.pika_real_env import PikaRobot


class _FakeGripperController:
    def __init__(self):
        self.command_distance_mm = None

    def set_gripper_distance(self, distance_mm):
        self.command_distance_mm = distance_mm
        return True

    def get_gripper_distance(self):
        return self.command_distance_mm


@pytest.mark.parametrize(
    ("target_distance_m", "expected_command_mm"),
    [
        (0.0, 0.0),
        (0.002, 0.0),
        (0.006, 0.0),
        (0.010, 4.0),
        (0.080, 78.0),
        (0.090, 90.0),
    ],
)
def test_gripper_command_is_never_negative_after_offset(
    target_distance_m,
    expected_command_mm,
):
    controller = _FakeGripperController()
    robot = PikaRobot()
    robot._gripper_enabled = True
    robot.connect_gripper = lambda: controller

    robot.set_gripper_distance(target_distance_m, verbose=False)

    assert controller.command_distance_mm == pytest.approx(expected_command_mm)
    assert controller.command_distance_mm >= 0.0
