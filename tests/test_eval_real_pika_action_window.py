import threading

import numpy as np

from scripts_real.eval_real_pika import (
    InferencePauseController,
    append_obs,
    obs_history_length,
    select_gripper_command,
    select_executable_action_window,
)


def test_select_executable_action_window_skips_observation_aligned_action():
    action_pred = np.arange(24 * 10, dtype=np.float32).reshape(24, 10)

    selected, start = select_executable_action_window(
        action_pred,
        n_obs_steps=2,
        n_action_steps=8,
    )

    assert start == 1
    np.testing.assert_array_equal(selected, action_pred[1:9])


def test_select_executable_action_window_rejects_short_prediction():
    action_pred = np.zeros((1, 10), dtype=np.float32)

    try:
        select_executable_action_window(action_pred, n_obs_steps=2, n_action_steps=8)
    except ValueError as exc:
        assert "too short" in str(exc)
    else:
        raise AssertionError("Expected a ValueError for a prediction shorter than n_obs_steps")


def test_observation_history_uses_real_samples_without_first_frame_padding():
    history = {}

    append_obs(history, {"value": np.asarray([1.0], dtype=np.float32)}, n_obs_steps=2)
    assert obs_history_length(history) == 1

    append_obs(history, {"value": np.asarray([2.0], dtype=np.float32)}, n_obs_steps=2)
    assert obs_history_length(history) == 2
    np.testing.assert_array_equal(list(history["value"])[0], [1.0])
    np.testing.assert_array_equal(list(history["value"])[1], [2.0])

    append_obs(history, {"value": np.asarray([3.0], dtype=np.float32)}, n_obs_steps=2)
    assert obs_history_length(history) == 2
    np.testing.assert_array_equal(list(history["value"])[0], [2.0])
    np.testing.assert_array_equal(list(history["value"])[1], [3.0])


def test_gripper_command_can_advance_without_changing_arm_action_order():
    action_seq = np.zeros((4, 10), dtype=np.float32)
    action_seq[:, 9] = [0.01, 0.02, 0.03, 0.04]

    gripper, source_idx = select_gripper_command(action_seq, action_idx=0, advance_steps=2)
    assert source_idx == 2
    assert np.isclose(gripper, 0.03)

    gripper, source_idx = select_gripper_command(action_seq, action_idx=3, advance_steps=2)
    assert source_idx == 3
    assert np.isclose(gripper, 0.04)


def test_q_pauses_and_r_resumes_inference():
    controller = InferencePauseController()

    assert controller.handle_key("q")
    assert controller.paused
    assert not controller.handle_key("q")

    threading.Timer(0.02, lambda: controller.handle_key("r")).start()
    paused_for, stop_requested = controller.wait_until_resumed()

    assert paused_for >= 0.01
    assert not stop_requested
    assert not controller.paused
    assert not controller.handle_key("r")
