import numpy as np

from scripts_real.eval_real_pika import append_obs, obs_history_length, select_executable_action_window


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
