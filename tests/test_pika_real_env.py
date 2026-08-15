import unittest

from umi.real_world.pika_real_env import PikaRobot


class _FakeGripper:
    def __init__(self):
        self.commands = []

    def set_gripper_distance(self, distance_mm):
        self.commands.append(distance_mm)
        return True

    def get_gripper_distance(self):
        return self.commands[-1]


class PikaRealEnvTest(unittest.TestCase):
    def setUp(self):
        self.gripper = _FakeGripper()
        self.robot = PikaRobot(pika_sdk_root=None)
        self.robot._gripper = self.gripper
        self.robot._gripper_enabled = True

    def test_gripper_offset_command_is_clamped_to_zero(self):
        self.robot.set_gripper_distance(0.0)

        self.assertEqual(self.gripper.commands, [0.0])

    def test_gripper_offset_is_retained_above_zero(self):
        self.robot.set_gripper_distance(0.010)

        self.assertEqual(self.gripper.commands, [2.0])


if __name__ == "__main__":
    unittest.main()
