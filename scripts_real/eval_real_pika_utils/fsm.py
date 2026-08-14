"""Configurable task FSM and runtime keyboard controls for real evaluation."""

from __future__ import annotations

import select
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from omegaconf import OmegaConf


@dataclass(frozen=True)
class TaskState:
    """One state in a task-specific ordered state machine."""

    state_id: str
    label: str
    description: str = ""
    rules: dict[str, Any] = field(default_factory=dict)


class TaskFSM:
    """Ordered task FSM whose state sequence is loaded from a config file."""

    def __init__(
        self,
        task_name: str,
        states: list[TaskState],
        initial_state: str | None = None,
        allow_wrap: bool = False,
    ) -> None:
        if not task_name:
            raise ValueError("FSM task_name must not be empty")
        if not states:
            raise ValueError("FSM must define at least one state")
        state_ids = [state.state_id for state in states]
        if len(state_ids) != len(set(state_ids)):
            raise ValueError(f"FSM state ids must be unique, got {state_ids}")

        self.task_name = task_name
        self.states = tuple(states)
        self.allow_wrap = bool(allow_wrap)
        initial_state = initial_state or state_ids[0]
        if initial_state not in state_ids:
            raise ValueError(f"Unknown initial state {initial_state!r}; expected one of {state_ids}")
        self._state_index = state_ids.index(initial_state)
        self._started = False
        self._state_started_at: float | None = None
        self._state_start_tcp_pose: np.ndarray | None = None
        self._transitions: list[dict[str, Any]] = []

    @classmethod
    def from_config(cls, config_path: Path) -> "TaskFSM":
        config_path = Path(config_path)
        raw = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
        if not isinstance(raw, dict):
            raise ValueError(f"FSM config must contain a mapping, got {type(raw).__name__}")
        raw_states = raw.get("states")
        if not isinstance(raw_states, list):
            raise ValueError("FSM config 'states' must be a list")

        states = []
        for index, item in enumerate(raw_states):
            if not isinstance(item, dict):
                raise ValueError(f"FSM state at index {index} must be a mapping")
            state_id = str(item.get("id", "")).strip()
            if not state_id:
                raise ValueError(f"FSM state at index {index} is missing a non-empty 'id'")
            rules = item.get("rules", {})
            if not isinstance(rules, dict):
                raise ValueError(f"FSM state {state_id!r} 'rules' must be a mapping")
            states.append(
                TaskState(
                    state_id=state_id,
                    label=str(item.get("label", state_id)),
                    description=str(item.get("description", "")),
                    rules=dict(rules),
                )
            )
        return cls(
            task_name=str(raw.get("task", config_path.stem)),
            states=states,
            initial_state=raw.get("initial_state"),
            allow_wrap=bool(raw.get("allow_wrap", False)),
        )

    @property
    def current_state(self) -> TaskState:
        return self.states[self._state_index]

    @property
    def state_index(self) -> int:
        return self._state_index

    @property
    def transition_count(self) -> int:
        return len(self._transitions)

    def start(self, tcp_pose: np.ndarray, timestamp: float | None = None) -> dict[str, Any]:
        if self._started:
            raise RuntimeError("FSM has already been started")
        self._started = True
        self._enter_current_state(tcp_pose, timestamp=timestamp)
        transition = self._make_transition(None, self.current_state, reason="initial")
        self._transitions.append(transition)
        return transition

    def move(
        self,
        offset: int,
        tcp_pose: np.ndarray,
        timestamp: float | None = None,
        reason: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if not self._started:
            raise RuntimeError("FSM must be started before changing state")
        if offset == 0:
            return None

        old_state = self.current_state
        candidate = self._state_index + int(offset)
        if self.allow_wrap:
            candidate %= len(self.states)
        else:
            candidate = min(max(candidate, 0), len(self.states) - 1)
        if candidate == self._state_index:
            return None

        self._state_index = candidate
        self._enter_current_state(tcp_pose, timestamp=timestamp)
        if reason is None:
            reason = "manual_next" if offset > 0 else "manual_previous"
        transition = self._make_transition(old_state, self.current_state, reason=reason, details=details)
        self._transitions.append(transition)
        return transition

    def transitions_since(self, transition_count: int) -> list[dict[str, Any]]:
        if transition_count < 0:
            raise ValueError("transition_count must be non-negative")
        return [dict(item) for item in self._transitions[transition_count:]]

    def snapshot(self) -> dict[str, Any]:
        if not self._started or self._state_start_tcp_pose is None or self._state_started_at is None:
            raise RuntimeError("FSM must be started before taking a snapshot")
        state = self.current_state
        return {
            "task": self.task_name,
            "state_index": self._state_index,
            "state_count": len(self.states),
            "state_id": state.state_id,
            "state_label": state.label,
            "state_description": state.description,
            "state_rules": dict(state.rules),
            "state_started_at": self._state_started_at,
            "state_start_realman_tcp_pose": self._state_start_tcp_pose.tolist(),
            "transition_count": len(self._transitions),
        }

    def _enter_current_state(self, tcp_pose: np.ndarray, timestamp: float | None) -> None:
        tcp_pose = np.asarray(tcp_pose, dtype=np.float64)
        if tcp_pose.shape != (6,):
            raise ValueError(f"Expected a 6D RealMan TCP pose, got {tcp_pose.shape}")
        self._state_start_tcp_pose = tcp_pose.copy()
        self._state_started_at = time.time() if timestamp is None else float(timestamp)

    def _make_transition(
        self,
        old_state: TaskState | None,
        new_state: TaskState,
        reason: str,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        snapshot = self.snapshot()
        transition = {
            "transition_index": len(self._transitions),
            "reason": reason,
            "from_state_id": None if old_state is None else old_state.state_id,
            "to_state_id": new_state.state_id,
            "state_started_at": snapshot["state_started_at"],
            "state_start_realman_tcp_pose": snapshot["state_start_realman_tcp_pose"],
        }
        if details is not None:
            transition["details"] = dict(details)
        return transition


class GripperAutoTransitionEvaluator:
    """Evaluate config-driven FSM transitions from model and encoder widths.

    Closing/grasp rules can require a contact-like stall: the model requests a
    narrower width while the measured gripper stays stable at a wider width.
    Opening/release rules can instead require direct encoder confirmation.
    """

    _OPERATORS = {
        "lt": lambda value, threshold: value < threshold,
        "le": lambda value, threshold: value <= threshold,
        "gt": lambda value, threshold: value > threshold,
        "ge": lambda value, threshold: value >= threshold,
    }

    def __init__(self) -> None:
        self._state_id: str | None = None
        self._actual_history: deque[float] = deque()
        self._consecutive_matches = 0

    def reset(self, state_id: str | None = None) -> None:
        self._state_id = state_id
        self._actual_history.clear()
        self._consecutive_matches = 0

    def observe(
        self,
        fsm: TaskFSM,
        model_gripper_m: float,
        actual_gripper_m: float,
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        state = fsm.current_state
        if self._state_id != state.state_id:
            self.reset(state.state_id)

        now = time.time() if timestamp is None else float(timestamp)
        model_gripper_m = float(model_gripper_m)
        actual_gripper_m = float(actual_gripper_m)
        rule = state.rules.get("auto_transition")
        result: dict[str, Any] = {
            "active": rule is not None,
            "triggered": False,
            "state_id": state.state_id,
            "model_gripper_m": model_gripper_m,
            "actual_gripper_m": actual_gripper_m,
        }
        if rule is None:
            self.reset(state.state_id)
            return result
        if not isinstance(rule, dict):
            raise ValueError(f"State {state.state_id!r} auto_transition must be a mapping")
        if rule.get("type", "gripper") != "gripper":
            raise ValueError(f"Unsupported auto_transition type in state {state.state_id!r}: {rule.get('type')!r}")

        model_operator = str(rule.get("model_operator", "lt"))
        model_threshold_m = float(rule["model_threshold_m"])
        model_condition_met = self._compare(model_gripper_m, model_operator, model_threshold_m)

        contact_cfg = rule.get("contact", {})
        if not isinstance(contact_cfg, dict):
            raise ValueError(f"State {state.state_id!r} auto_transition.contact must be a mapping")
        contact_window = max(1, int(contact_cfg.get("window_samples", 3)))
        if model_condition_met:
            self._actual_history.append(actual_gripper_m)
        else:
            self._actual_history.clear()
        while len(self._actual_history) > contact_window:
            self._actual_history.popleft()
        actual_span_m = (
            max(self._actual_history) - min(self._actual_history)
            if len(self._actual_history) >= contact_window
            else None
        )
        contact_gap_m = actual_gripper_m - model_gripper_m
        contact_detected = (
            len(self._actual_history) >= contact_window
            and contact_gap_m >= float(contact_cfg.get("min_actual_minus_model_m", 0.003))
            and actual_span_m is not None
            and actual_span_m <= float(contact_cfg.get("stable_tolerance_m", 0.0015))
        )

        actual_condition_met = False
        if "actual_threshold_m" in rule:
            actual_condition_met = self._compare(
                actual_gripper_m,
                str(rule.get("actual_operator", model_operator)),
                float(rule["actual_threshold_m"]),
            )

        confirmation = str(rule.get("confirmation", "none"))
        confirmation_met = {
            "none": True,
            "actual": actual_condition_met,
            "contact": contact_detected,
            "actual_or_contact": actual_condition_met or contact_detected,
            "actual_and_contact": actual_condition_met and contact_detected,
        }.get(confirmation)
        if confirmation_met is None:
            raise ValueError(
                f"Unsupported confirmation {confirmation!r} in state {state.state_id!r}"
            )

        snapshot = fsm.snapshot()
        state_age_sec = max(0.0, now - float(snapshot["state_started_at"]))
        min_state_duration_sec = max(0.0, float(rule.get("min_state_duration_sec", 0.0)))
        candidate = model_condition_met and confirmation_met and state_age_sec >= min_state_duration_sec
        if candidate:
            self._consecutive_matches += 1
        else:
            self._consecutive_matches = 0
        required_samples = max(1, int(rule.get("consecutive_samples", 1)))
        triggered = self._consecutive_matches >= required_samples

        result.update(
            {
                "triggered": triggered,
                "model_operator": model_operator,
                "model_threshold_m": model_threshold_m,
                "model_condition_met": model_condition_met,
                "actual_condition_met": actual_condition_met,
                "confirmation": confirmation,
                "confirmation_met": confirmation_met,
                "contact_detected": contact_detected,
                "contact_gap_m": contact_gap_m,
                "actual_stability_span_m": actual_span_m,
                "contact_window_samples": contact_window,
                "state_age_sec": state_age_sec,
                "min_state_duration_sec": min_state_duration_sec,
                "consecutive_matches": self._consecutive_matches,
                "required_consecutive_samples": required_samples,
            }
        )
        return result

    @classmethod
    def _compare(cls, value: float, operator: str, threshold: float) -> bool:
        try:
            comparison = cls._OPERATORS[operator]
        except KeyError as exc:
            raise ValueError(f"Unsupported gripper comparison operator: {operator!r}") from exc
        return bool(comparison(value, threshold))


class InferenceControl:
    """Thread-safe q/r/p/n/b controls for a real-time inference loop."""

    def __init__(self) -> None:
        self._paused = threading.Event()
        self._replan_requested = threading.Event()
        self._reader_stop = threading.Event()
        self._reader_thread: threading.Thread | None = None
        self._stdin_fd: int | None = None
        self._stdin_attrs = None
        self._state_moves: deque[int] = deque()
        self._state_moves_lock = threading.Lock()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    @property
    def replan_requested(self) -> bool:
        return self._replan_requested.is_set()

    @property
    def interruption_requested(self) -> bool:
        return self.paused or self.replan_requested

    def handle_key(self, key: int | str | None) -> bool:
        """Handle one key. Return True when it is recognized."""
        if isinstance(key, int):
            if key < 0 or key > 255:
                return False
            key = chr(key)
        if not isinstance(key, str) or not key:
            return False
        key = key.lower()

        if key == "q":
            if not self.paused:
                self._paused.set()
                print("Inference paused. Use n/b to change FSM state; r resumes; p replans.", flush=True)
            return True
        if key == "r":
            if self.paused:
                self._paused.clear()
                self._replan_requested.set()
                print("Inference resumed; a fresh observation and policy prediction will be used.", flush=True)
            return True
        if key == "p":
            self._replan_requested.set()
            print("Immediate observation/replan requested.", flush=True)
            return True
        if key in {"n", "b"}:
            if not self.paused:
                print(f"Ignoring {key}: pause with q before changing FSM state.", flush=True)
                return True
            with self._state_moves_lock:
                self._state_moves.append(1 if key == "n" else -1)
            return True
        return False

    def take_replan_request(self) -> bool:
        requested = self._replan_requested.is_set()
        self._replan_requested.clear()
        return requested

    def drain_state_moves(self) -> list[int]:
        with self._state_moves_lock:
            moves = list(self._state_moves)
            self._state_moves.clear()
        return moves

    def wait_until_resumed(
        self,
        on_state_move: Callable[[int], None],
        event_pump: Callable[[], bool] | None = None,
    ) -> tuple[float, bool]:
        """Process paused-state events and return (paused seconds, stop requested)."""
        if not self.paused:
            return 0.0, False
        started_at = time.monotonic()
        while self.paused:
            for offset in self.drain_state_moves():
                on_state_move(offset)
            if event_pump is not None:
                if event_pump():
                    return time.monotonic() - started_at, True
            else:
                time.sleep(0.05)
        for offset in self.drain_state_moves():
            on_state_move(offset)
        return time.monotonic() - started_at, False

    def start_terminal_listener(self) -> None:
        if not sys.stdin.isatty():
            print("Terminal controls unavailable because stdin is not a TTY.")
            return
        try:
            import termios
            import tty

            self._stdin_fd = sys.stdin.fileno()
            self._stdin_attrs = termios.tcgetattr(self._stdin_fd)
            tty.setcbreak(self._stdin_fd)
        except (OSError, ValueError) as exc:
            print(f"Terminal controls unavailable: {exc}")
            self._stdin_fd = None
            self._stdin_attrs = None
            return

        self._reader_thread = threading.Thread(
            target=self._read_terminal_keys,
            name="pika-eval-keyboard",
            daemon=True,
        )
        self._reader_thread.start()
        print("Keyboard controls: q pause, r resume, p replan, n next state, b previous state.")

    def _read_terminal_keys(self) -> None:
        while not self._reader_stop.is_set():
            try:
                readable, _, _ = select.select([sys.stdin], [], [], 0.1)
            except (OSError, ValueError):
                return
            if not readable:
                continue
            try:
                key = sys.stdin.read(1)
            except (OSError, ValueError):
                return
            if not key:
                return
            self.handle_key(key)

    def close(self) -> None:
        self._reader_stop.set()
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=0.2)
        if self._stdin_fd is not None and self._stdin_attrs is not None:
            try:
                import termios

                termios.tcsetattr(self._stdin_fd, termios.TCSADRAIN, self._stdin_attrs)
            except (OSError, ValueError):
                pass
