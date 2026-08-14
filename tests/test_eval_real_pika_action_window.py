import threading

import numpy as np

from scripts_real.eval_real_pika import (
    CurrentYZSafetyRule,
    GraspPositiveXRule,
    InferencePauseController,
    LowGripperNoDownwardZRule,
    append_obs,
    build_arg_parser,
    build_pika_axis_jog_target,
    build_realman_axis_jog_target,
    execute_target_pose,
    obs_history_length,
    select_gripper_command,
    select_executable_action_window,
)


class _IdentityJogRobot:
    @staticmethod
    def arm_matrix_to_pose(matrix):
        pose = np.zeros(6, dtype=np.float32)
        pose[:3] = matrix[:3, 3]
        return pose

    @staticmethod
    def apply_arm_delta_pose(current_pose, delta_pose):
        return np.asarray(current_pose, dtype=np.float32) + np.asarray(delta_pose, dtype=np.float32)


class _RecordingRobot:
    def __init__(self):
        self.gripper_commands = []

    def set_gripper_distance(self, distance_m, verbose=True):
        self.gripper_commands.append((distance_m, verbose))


class _RecordingArmController:
    def __init__(self):
        self.waypoints = []

    def schedule_waypoint(self, pose, target_time):
        self.waypoints.append((pose, target_time))
        return target_time


def test_safety_rule_cli_defaults_and_overrides():
    parser = build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.grasp_positive_x_rule_enabled
    assert not defaults.current_yz_rule_enabled
    assert not defaults.low_gripper_z_rule_enabled
    assert np.isclose(defaults.low_gripper_threshold, 0.02)
    assert np.isclose(defaults.low_gripper_min_realman_z, 0.36)
    assert np.isclose(defaults.grasp_max_width, 0.04)
    assert np.isclose(defaults.pause_arrow_jog_mm, 2.0)

    enabled = parser.parse_args(
        [
            "--enable-grasp-positive-x-rule",
            "--enable-current-yz-rule",
            "--enable-low-gripper-no-downward-z-rule",
        ]
    )
    assert enabled.grasp_positive_x_rule_enabled
    assert enabled.current_yz_rule_enabled
    assert enabled.low_gripper_z_rule_enabled

    disabled = parser.parse_args(["--disable-grasp-positive-x-rule"])
    assert not disabled.grasp_positive_x_rule_enabled

    controller = InferencePauseController()
    assert controller.grasp_rule_state == (False, 0)
    assert not controller.current_yz_rule_enabled
    assert not controller.low_gripper_z_rule_enabled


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


def test_pika_axis_jog_target_uses_requested_metric_translation():
    current_pose = np.asarray([0.3, -0.1, 0.4, 0.0, 0.0, 0.0], dtype=np.float32)
    target, pika_delta, rm_delta = build_pika_axis_jog_target(
        _IdentityJogRobot(),
        current_pose=current_pose,
        axis="y",
        distance_m=-0.01,
        pika_to_rm_transform=np.eye(4, dtype=np.float32),
    )

    np.testing.assert_allclose(pika_delta, [0.0, -0.01, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(rm_delta, pika_delta)
    np.testing.assert_allclose(target, [0.3, -0.11, 0.4, 0.0, 0.0, 0.0])


def test_realman_axis_jog_target_changes_only_requested_base_axis():
    current_pose = np.asarray([0.3, -0.1, 0.4, 0.1, 0.2, 0.3], dtype=np.float32)

    x_target = build_realman_axis_jog_target(current_pose, "x", 0.002)
    y_target = build_realman_axis_jog_target(current_pose, "y", -0.003)

    np.testing.assert_allclose(x_target, [0.302, -0.1, 0.4, 0.1, 0.2, 0.3])
    np.testing.assert_allclose(y_target, [0.3, -0.103, 0.4, 0.1, 0.2, 0.3])


def test_gripper_command_can_advance_without_changing_arm_action_order():
    action_seq = np.zeros((4, 10), dtype=np.float32)
    action_seq[:, 9] = [0.01, 0.02, 0.03, 0.04]

    gripper, source_idx = select_gripper_command(action_seq, model_action_idx=0, advance_steps=2)
    assert source_idx == 2
    assert np.isclose(gripper, 0.03)

    gripper, source_idx = select_gripper_command(action_seq, model_action_idx=3, advance_steps=2)
    assert source_idx == 3
    assert np.isclose(gripper, 0.04)


def test_execute_target_pose_can_drop_arm_while_preserving_gripper():
    robot = _RecordingRobot()
    arm_controller = _RecordingArmController()

    arrival_time = execute_target_pose(
        robot,
        arm_controller,
        target_pose=np.zeros(6, dtype=np.float32),
        gripper_distance_m=0.012,
        target_time=123.0,
        execute_arm=False,
        execute_gripper=True,
    )

    assert arrival_time is None
    assert robot.gripper_commands == [(0.012, False)]
    assert arm_controller.waypoints == []


def test_gripper_advance_uses_full_prediction_beyond_arm_execution_window():
    full_action_seq = np.zeros((24, 10), dtype=np.float32)
    full_action_seq[:, 9] = np.arange(24, dtype=np.float32)
    arm_action_seq, model_action_start_idx = select_executable_action_window(
        full_action_seq,
        n_obs_steps=2,
        n_action_steps=8,
    )

    source_indices = []
    commands = []
    for action_idx in range(len(arm_action_seq)):
        model_action_idx = model_action_start_idx + action_idx
        command, source_idx = select_gripper_command(
            full_action_seq,
            model_action_idx=model_action_idx,
            advance_steps=2,
        )
        source_indices.append(source_idx)
        commands.append(command)

    assert source_indices == [3, 4, 5, 6, 7, 8, 9, 10]
    np.testing.assert_array_equal(commands, np.arange(3, 11, dtype=np.float32))


def test_grasp_rule_drops_only_positive_pika_x_for_twenty_action_steps():
    rule = GraspPositiveXRule(
        block_steps=20,
        min_grasp_width=0.005,
        max_grasp_width=0.04,
    )

    first = rule.evaluate(measured_gripper_width=0.02, pika_delta_x=0.01, enabled=True)
    assert first["grasp_started"]
    assert first["dropped"]
    assert first["remaining_steps_before"] == 20
    assert first["remaining_steps_after"] == 19

    for _ in range(19):
        decision = rule.evaluate(
            measured_gripper_width=0.02,
            pika_delta_x=0.01,
            enabled=True,
        )
        assert decision["dropped"]

    after_window = rule.evaluate(
        measured_gripper_width=0.02,
        pika_delta_x=0.01,
        enabled=True,
    )
    assert not after_window["dropped"]
    assert after_window["remaining_steps_before"] == 0


def test_grasp_rule_allows_nonpositive_x_and_excludes_open_or_empty_gripper():
    rule = GraspPositiveXRule(block_steps=20)

    assert not rule.evaluate(0.09, 0.01, enabled=True)["grasping"]
    assert not rule.evaluate(0.04, 0.01, enabled=True)["grasping"]
    assert not rule.evaluate(0.0, 0.01, enabled=True)["grasping"]

    grasp = rule.evaluate(0.02, 0.0, enabled=True)
    assert grasp["grasp_started"]
    assert not grasp["dropped"]
    assert not rule.evaluate(0.02, -0.01, enabled=True)["dropped"]


def test_grasp_rule_can_be_toggled_while_paused():
    controller = InferencePauseController(grasp_rule_enabled=True)
    assert controller.grasp_rule_state == (True, 0)

    assert not controller.handle_key("g")
    assert controller.grasp_rule_state == (True, 0)
    assert controller.handle_key("q")
    assert controller.handle_key("g")
    assert controller.grasp_rule_state == (False, 1)
    assert controller.handle_key("g")
    assert controller.grasp_rule_state == (True, 2)
    assert controller.handle_key("r")


def test_current_yz_rule_drops_only_realman_z_component():
    current = np.asarray([0.2, 0.1, 0.3, 0.0, 0.0, 0.0])
    target = np.asarray([0.21, 0.09, 0.29, 0.1, 0.2, 0.3])

    filtered_target, blocked = CurrentYZSafetyRule.apply(
        current,
        target,
        enabled=True,
    )
    assert blocked["dropped"]
    np.testing.assert_allclose(filtered_target, [0.21, 0.09, 0.3, 0.1, 0.2, 0.3])
    np.testing.assert_allclose(filtered_target[[0, 1, 3, 4, 5]], target[[0, 1, 3, 4, 5]])

    assert not CurrentYZSafetyRule.evaluate(
        current,
        np.asarray([0.2, 0.09, 0.31, 0.0, 0.0, 0.0]),
        enabled=True,
    )["dropped"]
    assert not CurrentYZSafetyRule.evaluate(
        current,
        np.asarray([0.2, 0.11, 0.29, 0.0, 0.0, 0.0]),
        enabled=True,
    )["dropped"]
    assert not CurrentYZSafetyRule.evaluate(
        current,
        np.asarray([0.2, 0.09, 0.29, 0.0, 0.0, 0.0]),
        enabled=False,
    )["dropped"]


def test_current_yz_rule_can_be_toggled_only_while_paused():
    controller = InferencePauseController(current_yz_rule_enabled=True)
    assert controller.current_yz_rule_enabled
    assert not controller.handle_key("h")
    assert controller.current_yz_rule_enabled
    assert controller.handle_key("q")
    assert controller.handle_key("h")
    assert not controller.current_yz_rule_enabled
    assert controller.handle_key("h")
    assert controller.current_yz_rule_enabled
    assert controller.handle_key("r")


def test_low_gripper_rule_drops_only_z_for_target_below_realman_z_limit():
    rule = LowGripperNoDownwardZRule(
        gripper_threshold=0.02,
        min_realman_z=0.36,
    )

    current = np.asarray([0.2, 0.1, 0.365, 0.0, 0.0, 0.0])
    target = np.asarray([0.21, 0.11, 0.359, 0.1, 0.2, 0.3])
    filtered_target, decision = rule.apply(
        current_tcp_pose=current,
        target_tcp_pose=target,
        gripper_action=0.019,
        enabled=True,
    )

    assert decision["dropped"]
    np.testing.assert_allclose(filtered_target, [0.21, 0.11, 0.365, 0.1, 0.2, 0.3])
    np.testing.assert_allclose(filtered_target[[0, 1, 3, 4, 5]], target[[0, 1, 3, 4, 5]])
    assert not rule.evaluate(0.02, 0.359, enabled=True)["dropped"]
    assert not rule.evaluate(0.019, 0.36, enabled=True)["dropped"]
    assert not rule.evaluate(0.019, 0.361, enabled=True)["dropped"]
    assert not rule.evaluate(0.019, 0.359, enabled=False)["dropped"]


def test_low_gripper_rule_can_be_toggled_only_while_paused():
    controller = InferencePauseController(low_gripper_z_rule_enabled=False)
    assert not controller.low_gripper_z_rule_enabled
    assert not controller.handle_key("j")
    assert not controller.low_gripper_z_rule_enabled
    assert controller.handle_key("q")
    assert controller.handle_key("j")
    assert controller.low_gripper_z_rule_enabled
    assert controller.handle_key("j")
    assert not controller.low_gripper_z_rule_enabled
    assert controller.handle_key("r")


def test_q_pauses_and_r_resumes_inference():
    controller = InferencePauseController(gripper_advance_steps=2)

    assert controller.handle_key("q")
    assert controller.paused
    assert not controller.handle_key("q")
    assert controller.handle_key("]")
    assert controller.gripper_advance_steps == 3
    assert controller.handle_key("-")
    assert controller.gripper_advance_steps == 2

    threading.Timer(0.02, lambda: controller.handle_key("r")).start()
    paused_for, stop_requested = controller.wait_until_resumed()

    assert paused_for >= 0.01
    assert not stop_requested
    assert not controller.paused
    assert not controller.handle_key("r")


def test_gripper_advance_steps_adjustment_only_works_while_paused_and_stops_at_zero():
    controller = InferencePauseController(gripper_advance_steps=0)

    assert not controller.handle_key("+")
    assert controller.gripper_advance_steps == 0

    assert controller.handle_key("q")
    assert controller.handle_key("[")
    assert controller.gripper_advance_steps == 0
    assert controller.handle_key("+")
    assert controller.gripper_advance_steps == 1
    assert controller.handle_key("r")


def test_p_requests_observation_refresh_and_resumes_inference():
    controller = InferencePauseController()

    assert not controller.handle_key("p")
    assert controller.handle_key("q")
    assert controller.paused
    assert controller.handle_key("p")
    assert not controller.paused
    assert controller.consume_observation_refresh_request()
    assert not controller.consume_observation_refresh_request()


def test_paused_axis_input_queues_signed_distance_in_millimeters():
    controller = InferencePauseController(gripper_advance_steps=2)

    assert not controller.handle_key("x")
    assert controller.pop_pause_jog_request() is None

    assert controller.handle_key("q")
    assert controller.handle_key("x")
    for key in "-10":
        assert controller.handle_key(key)
    assert controller.handle_key("\n")

    assert controller.pop_pause_jog_request() == ("pika", "x", -10.0)
    assert controller.pop_pause_jog_request() is None
    assert controller.gripper_advance_steps == 2
    assert controller.paused


def test_paused_axis_input_supports_backspace_and_escape():
    controller = InferencePauseController(gripper_advance_steps=3)
    assert controller.handle_key("q")

    assert controller.handle_key("y")
    for key in "12":
        assert controller.handle_key(key)
    assert controller.handle_key("\x7f")
    for key in ".5":
        assert controller.handle_key(key)
    assert controller.handle_key("\r")
    assert controller.pop_pause_jog_request() == ("pika", "y", 1.5)

    assert controller.handle_key("z")
    assert controller.handle_key("-")
    assert controller.handle_key("5")
    assert controller.handle_key("\x1b")
    assert controller.pop_pause_jog_request() is None
    assert controller.gripper_advance_steps == 3

    # After Esc leaves numeric-entry mode, '-' again adjusts the gripper timing.
    assert controller.handle_key("-")
    assert controller.gripper_advance_steps == 2


def test_paused_arrow_keys_queue_coalesced_realman_xy_jogs():
    controller = InferencePauseController(arrow_jog_mm=2.0)
    assert not controller.handle_key("up")
    assert controller.handle_key("q")

    # Repeated events from a held key are coalesced to avoid a post-release backlog.
    assert controller.handle_key("up")
    assert controller.handle_key(65362)
    assert controller.pop_pause_jog_request() == ("realman", "x", 2.0)
    assert controller.pop_pause_jog_request() is None

    assert controller.handle_key("down")
    assert controller.pop_pause_jog_request() == ("realman", "x", -2.0)
    assert controller.handle_key("left")
    assert controller.pop_pause_jog_request() == ("realman", "y", 2.0)
    assert controller.handle_key("right")
    assert controller.pop_pause_jog_request() == ("realman", "y", -2.0)


def test_paused_action_pump_runs_without_resuming_inference():
    controller = InferencePauseController()
    calls = []
    assert controller.handle_key("q")

    def pump():
        calls.append(controller.paused)
        if len(calls) == 2:
            controller.handle_key("r")

    paused_for, stop_requested = controller.wait_until_resumed(paused_action_pump=pump)

    assert paused_for >= 0.01
    assert not stop_requested
    assert calls == [True, True]
