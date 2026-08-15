import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.spatial.transform as st

from scripts_real.eval_real_pika_utils.geometry import pose10d_to_mat
from scripts_real.eval_real_pika_utils.replay import (
    build_pika_relative_actions,
    find_nearest_frame_for_timestamp,
    iter_replay_chunks,
    iter_reverse_replay_chunks,
    load_pika_episode,
)
from scripts_real.replay_pika_sensor import _ReplayKeyboardState, main as replay_main


def _write_episode(root: Path, poses: list[dict], grippers: list[float]) -> None:
    pose_dir = root / "episode3/localization/pose/pika"
    gripper_dir = root / "episode3/gripper/encoder/pika"
    pose_dir.mkdir(parents=True)
    gripper_dir.mkdir(parents=True)
    pose_names = []
    gripper_names = []
    for idx, (pose, gripper) in enumerate(zip(poses, grippers)):
        pose_name = f"{100.0 + idx * 0.04:.2f}.json"
        gripper_name = f"{100.0 + idx * 0.04 + 0.001:.3f}.json"
        (pose_dir / pose_name).write_text(json.dumps(pose), encoding="utf-8")
        (gripper_dir / gripper_name).write_text(json.dumps({"distance": gripper}), encoding="utf-8")
        pose_names.append(pose_name)
        gripper_names.append(gripper_name)
    (pose_dir / "sync.txt").write_text("\n".join(pose_names) + "\n", encoding="utf-8")
    (gripper_dir / "sync.txt").write_text("\n".join(gripper_names) + "\n", encoding="utf-8")


class ReplayPikaSensorTest(unittest.TestCase):
    def test_q_requests_takeover_without_stopping_keyboard_control(self):
        state = _ReplayKeyboardState()
        state.on_press(SimpleNamespace(char="q"))
        self.assertTrue(state.takeover_event.is_set())
        self.assertFalse(state.stop_event.is_set())

        state.on_press(SimpleNamespace(name="up"))
        self.assertTrue(np.allclose(state.direction(), [0.0, 0.0, 1.0]))
        state.on_release(SimpleNamespace(name="up"))
        self.assertTrue(np.allclose(state.direction(), [0.0, 0.0, 0.0]))

        state.on_press(SimpleNamespace(char="a"))
        self.assertTrue(np.allclose(state.direction(), [1.0, 0.0, 0.0]))
        state.on_release(SimpleNamespace(char="a"))

        self.assertFalse(state.on_press(SimpleNamespace(name="esc")))
        self.assertTrue(state.stop_event.is_set())

    def test_load_and_build_chunk_relative_actions(self):
        poses = [
            {"x": 1.0, "y": 2.0, "z": 3.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.2},
            {"x": 1.1, "y": 2.0, "z": 3.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.3},
            {"x": 1.2, "y": 2.1, "z": 3.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.4},
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            _write_episode(tmp_path, poses, [0.09, 0.08, 0.03])
            trajectory = load_pika_episode(tmp_path, 3)
            actions = build_pika_relative_actions(trajectory, base_frame=0, target_frames=[1, 2])

        self.assertEqual(trajectory.num_frames, 3)
        self.assertTrue(np.isclose(trajectory.estimated_hz, 25.0))
        self.assertEqual(actions.shape, (2, 10))
        self.assertTrue(np.allclose(actions[:, 9], [0.08, 0.03]))
        expected = np.linalg.inv(trajectory.pose_mats[0]) @ trajectory.pose_mats[[1, 2]]
        self.assertTrue(np.allclose(pose10d_to_mat(actions[:, :9]), expected, atol=1e-5))

    def test_relative_rotation_uses_xyz_euler_convention(self):
        poses = [
            {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.1, "pitch": -0.2, "yaw": 0.3},
            {"x": 0.0, "y": 0.0, "z": 0.0, "roll": -0.3, "pitch": 0.2, "yaw": 0.1},
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            _write_episode(tmp_path, poses, [0.09, 0.09])
            trajectory = load_pika_episode(tmp_path, "episode3")
            action = build_pika_relative_actions(trajectory, 0, [1])[0]

        rot0 = st.Rotation.from_euler("xyz", [0.1, -0.2, 0.3]).as_matrix()
        rot1 = st.Rotation.from_euler("xyz", [-0.3, 0.2, 0.1]).as_matrix()
        self.assertTrue(np.allclose(pose10d_to_mat(action[:9])[:3, :3], rot0.T @ rot1, atol=1e-5))

    def test_build_reverse_relative_actions(self):
        poses = [
            {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            {"x": 0.1, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.1},
            {"x": 0.2, "y": 0.1, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.2},
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            _write_episode(tmp_path, poses, [0.09, 0.06, 0.03])
            trajectory = load_pika_episode(tmp_path, 3)
            actions = build_pika_relative_actions(trajectory, base_frame=2, target_frames=[1, 0])

        expected = np.linalg.inv(trajectory.pose_mats[2]) @ trajectory.pose_mats[[1, 0]]
        self.assertTrue(np.allclose(pose10d_to_mat(actions[:, :9]), expected, atol=1e-5))
        self.assertTrue(np.allclose(actions[:, 9], [0.06, 0.09]))

    def test_iter_replay_chunks_rebases_at_each_boundary(self):
        chunks = list(iter_replay_chunks(start_frame=2, end_frame=12, chunk_size=4))
        self.assertEqual(
            [(base, targets.tolist()) for base, targets in chunks],
            [
                (2, [3, 4, 5, 6]),
                (6, [7, 8, 9, 10]),
                (10, [11]),
            ],
        )

    def test_iter_reverse_replay_chunks_rebases_at_each_boundary(self):
        chunks = list(iter_reverse_replay_chunks(start_frame=11, chunk_size=4))
        self.assertEqual(
            [(base, targets.tolist()) for base, targets in chunks],
            [
                (11, [10, 9, 8, 7]),
                (7, [6, 5, 4, 3]),
                (3, [2, 1, 0]),
            ],
        )

    def test_find_nearest_frame_for_timestamp_prefers_earlier_on_tie(self):
        poses = [
            {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            {"x": 0.1, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            {"x": 0.2, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            _write_episode(tmp_path, poses, [0.09, 0.08, 0.07])
            trajectory = load_pika_episode(tmp_path, 3)

        self.assertEqual(find_nearest_frame_for_timestamp(trajectory, 100.02), 0)
        self.assertEqual(find_nearest_frame_for_timestamp(trajectory, 100.031), 1)
        with self.assertRaisesRegex(ValueError, "outside episode range"):
            find_nearest_frame_for_timestamp(trajectory, 99.0)

    def test_reverse_timestamp_cli_dry_run_reaches_episode_start(self):
        poses = [
            {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            {"x": 0.1, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.1},
            {"x": 0.2, "y": 0.1, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.2},
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            _write_episode(tmp_path, poses, [0.09, 0.06, 0.03])
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = replay_main(
                    [
                        "--dataset",
                        str(tmp_path),
                        "--episode",
                        "3",
                        "--reverse-from-timestamp",
                        "100.08",
                        "--chunk-size",
                        "2",
                    ]
                )

        self.assertEqual(result, 0)
        self.assertIn("reverse replay: frame 2", output.getvalue())
        self.assertIn("target_frames=1..0", output.getvalue())


if __name__ == "__main__":
    unittest.main()
