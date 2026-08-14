from pathlib import Path

import numpy as np

from scripts_real.eval_real_pika_utils.fsm import (
    GripperAutoTransitionEvaluator,
    InferenceControl,
    TaskFSM,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
PLACE_FOOD_CONFIG = REPO_ROOT / "scripts_real" / "task_configs" / "place_food.yaml"


def test_place_food_config_has_expected_ordered_states():
    fsm = TaskFSM.from_config(PLACE_FOOD_CONFIG)

    assert fsm.task_name == "place_food"
    assert [state.state_id for state in fsm.states] == [
        "open_lid",
        "place_lid_aside",
        "grasp_pear",
        "place_pear_in_pot",
        "grasp_lid",
        "close_lid",
    ]


def test_fsm_records_realman_tcp_pose_on_every_state_entry():
    fsm = TaskFSM.from_config(PLACE_FOOD_CONFIG)
    initial_pose = np.asarray([0.1, 0.2, 0.3, 1.0, 2.0, 3.0])
    next_pose = np.asarray([0.4, 0.5, 0.6, -1.0, -2.0, -3.0])

    fsm.start(initial_pose, timestamp=10.0)
    initial = fsm.snapshot()
    transition = fsm.move(1, next_pose, timestamp=20.0)
    current = fsm.snapshot()

    assert initial["state_id"] == "open_lid"
    assert initial["state_start_realman_tcp_pose"] == initial_pose.tolist()
    assert transition["from_state_id"] == "open_lid"
    assert transition["to_state_id"] == "place_lid_aside"
    assert current["state_started_at"] == 20.0
    assert current["state_start_realman_tcp_pose"] == next_pose.tolist()


def test_fsm_does_not_wrap_at_task_boundaries_by_default():
    fsm = TaskFSM.from_config(PLACE_FOOD_CONFIG)
    pose = np.zeros(6)
    fsm.start(pose)

    assert fsm.move(-1, pose) is None
    for _ in range(len(fsm.states) - 1):
        assert fsm.move(1, pose) is not None
    assert fsm.current_state.state_id == "close_lid"
    assert fsm.move(1, pose) is None


def test_inference_controls_require_pause_for_state_changes_and_replan_on_resume():
    controls = InferenceControl()

    assert controls.handle_key("n") is True
    assert controls.drain_state_moves() == []
    controls.handle_key("q")
    controls.handle_key("n")
    controls.handle_key("b")
    assert controls.paused is True
    assert controls.drain_state_moves() == [1, -1]
    controls.handle_key("r")
    assert controls.paused is False
    assert controls.take_replan_request() is True
    controls.handle_key("p")
    assert controls.interruption_requested is True
    assert controls.take_replan_request() is True


def test_closing_transition_detects_stable_contact_gap():
    fsm = TaskFSM.from_config(PLACE_FOOD_CONFIG)
    fsm.start(np.zeros(6), timestamp=0.0)
    evaluator = GripperAutoTransitionEvaluator()

    results = [
        evaluator.observe(fsm, model_gripper_m=0.020, actual_gripper_m=actual, timestamp=1.0 + index)
        for index, actual in enumerate([0.0250, 0.0255, 0.0252])
    ]

    assert [result["triggered"] for result in results] == [False, False, True]
    assert results[-1]["contact_detected"] is True
    assert np.isclose(results[-1]["contact_gap_m"], 0.0052)


def test_closing_transition_does_not_treat_free_motion_as_contact():
    fsm = TaskFSM.from_config(PLACE_FOOD_CONFIG)
    fsm.start(np.zeros(6), timestamp=0.0)
    evaluator = GripperAutoTransitionEvaluator()

    results = [
        evaluator.observe(fsm, model_gripper_m=0.020, actual_gripper_m=actual, timestamp=1.0 + index)
        for index, actual in enumerate([0.026, 0.021, 0.017])
    ]

    assert all(not result["triggered"] for result in results)
    assert results[-1]["contact_detected"] is False


def test_closing_transition_ignores_stability_before_close_intent():
    fsm = TaskFSM.from_config(PLACE_FOOD_CONFIG)
    fsm.start(np.zeros(6), timestamp=0.0)
    evaluator = GripperAutoTransitionEvaluator()

    for index in range(3):
        evaluator.observe(
            fsm,
            model_gripper_m=0.090,
            actual_gripper_m=0.090,
            timestamp=1.0 + index,
        )
    first_close = evaluator.observe(
        fsm,
        model_gripper_m=0.020,
        actual_gripper_m=0.090,
        timestamp=4.0,
    )

    assert first_close["contact_detected"] is False
    assert first_close["triggered"] is False


def test_opening_transition_requires_encoder_confirmation_for_three_samples():
    fsm = TaskFSM.from_config(PLACE_FOOD_CONFIG)
    fsm.start(np.zeros(6), timestamp=0.0)
    fsm.move(1, np.zeros(6), timestamp=1.0)
    evaluator = GripperAutoTransitionEvaluator()

    not_open = evaluator.observe(
        fsm,
        model_gripper_m=0.085,
        actual_gripper_m=0.070,
        timestamp=2.0,
    )
    confirmed = [
        evaluator.observe(fsm, model_gripper_m=0.085, actual_gripper_m=0.082, timestamp=3.0 + index)
        for index in range(3)
    ]

    assert not_open["model_condition_met"] is True
    assert not_open["actual_condition_met"] is False
    assert not_open["triggered"] is False
    assert [result["triggered"] for result in confirmed] == [False, False, True]
