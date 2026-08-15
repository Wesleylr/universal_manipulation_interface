from types import SimpleNamespace

import numpy as np

from scripts_real.eval_real_pika_utils.geometry import build_pika_to_rm_transform
from scripts_real.teleop_pika_translation_keyboard import (
    KeyboardState,
    advance_translation_target,
    gripper_direction_for_keys,
    infer_gripper_target_from_command,
    key_name,
    next_gripper_target,
    pika_direction_for_keys,
)


class FakeRobot:
    @staticmethod
    def arm_matrix_to_pose(matrix):
        pose = np.zeros(6, dtype=np.float32)
        pose[:3] = np.asarray(matrix)[:3, 3]
        return pose

    @staticmethod
    def apply_arm_delta_pose(current_pose, delta_pose):
        result = np.asarray(current_pose, dtype=np.float32).copy()
        result[:3] += np.asarray(delta_pose, dtype=np.float32)[:3]
        return result


def test_key_direction_mapping_and_diagonal_normalization():
    np.testing.assert_array_equal(pika_direction_for_keys({"up"}), [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(pika_direction_for_keys({"left"}), [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(pika_direction_for_keys({"a"}), [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(pika_direction_for_keys({"up", "down"}), [0.0, 0.0, 0.0])
    np.testing.assert_allclose(np.linalg.norm(pika_direction_for_keys({"up", "left"})), 1.0)


def test_keyboard_state_tracks_press_release_and_stop():
    state = KeyboardState()
    state.on_press(SimpleNamespace(name="up"))
    state.on_press(SimpleNamespace(char="A"))
    state.on_press(SimpleNamespace(char="W"))
    np.testing.assert_allclose(state.direction(), [1.0 / np.sqrt(2.0), 0.0, 1.0 / np.sqrt(2.0)])
    assert state.gripper_direction() == 1.0
    state.on_release(SimpleNamespace(name="up"))
    state.on_release(SimpleNamespace(char="W"))
    np.testing.assert_array_equal(state.direction(), [0.0, 0.0, 1.0])
    assert state.gripper_direction() == 0.0
    assert state.on_press(SimpleNamespace(char="q")) is False
    assert state.stop_event.is_set()
    assert key_name(SimpleNamespace(char="D")) == "d"


def test_gripper_key_mapping_step_rate_and_limits():
    assert gripper_direction_for_keys({"w"}) == 1.0
    assert gripper_direction_for_keys({"s"}) == -1.0
    assert gripper_direction_for_keys({"w", "s"}) == 0.0
    assert np.isclose(next_gripper_target(0.05, 1.0, 0.02, 4.0, 0.0, 0.10), 0.055)
    assert np.isclose(next_gripper_target(0.099, 1.0, 0.02, 4.0, 0.0, 0.10), 0.10)
    assert np.isclose(next_gripper_target(0.001, -1.0, 0.02, 4.0, 0.0, 0.10), 0.0)


def test_current_gripper_reading_is_converted_back_across_offset_regions():
    assert np.isclose(infer_gripper_target_from_command(0.040), 0.048)
    assert np.isclose(infer_gripper_target_from_command(0.070), 0.074)
    assert np.isclose(infer_gripper_target_from_command(0.090), 0.090)


def test_translation_uses_pika_axes_and_locks_orientation():
    initial = np.array([0.2, 0.1, 0.3, 3.14, 0.1, -0.2], dtype=np.float32)
    target, clipped = advance_translation_target(
        robot=FakeRobot(),
        target_pose=initial,
        initial_pose=initial,
        fixed_orientation=initial[3:],
        pika_direction=np.array([1.0, 0.0, 0.0]),
        distance_m=0.01,
        pika_to_rm_transform=build_pika_to_rm_transform(),
        max_displacement_m=0.1,
    )
    # Project convention: Pika +X maps to RealMan TCP +Z.
    np.testing.assert_allclose(target[:3] - initial[:3], [0.0, 0.0, 0.01], atol=1e-7)
    np.testing.assert_array_equal(target[3:], initial[3:])
    assert not clipped


def test_translation_is_clipped_to_startup_displacement_limit():
    initial = np.array([0.2, 0.1, 0.3, 3.14, 0.0, 0.0], dtype=np.float32)
    target, clipped = advance_translation_target(
        robot=FakeRobot(),
        target_pose=initial,
        initial_pose=initial,
        fixed_orientation=initial[3:],
        pika_direction=np.array([0.0, 0.0, 1.0]),
        distance_m=0.2,
        pika_to_rm_transform=build_pika_to_rm_transform(),
        max_displacement_m=0.05,
    )
    np.testing.assert_allclose(np.linalg.norm(target[:3] - initial[:3]), 0.05, atol=1e-7)
    np.testing.assert_array_equal(target[3:], initial[3:])
    assert clipped
