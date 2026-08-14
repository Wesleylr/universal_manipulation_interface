"""Dataset loading and relative-action helpers for Pika sensor replay."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import scipy.spatial.transform as st

from scripts_real.eval_real_pika_utils.geometry import mat_to_pose10d


@dataclass(frozen=True)
class PikaEpisodeTrajectory:
    episode_dir: Path
    timestamps: np.ndarray
    pose_mats: np.ndarray
    gripper_distances: np.ndarray
    pose_paths: tuple[Path, ...]
    gripper_paths: tuple[Path, ...]

    @property
    def num_frames(self) -> int:
        return int(len(self.timestamps))

    @property
    def estimated_hz(self) -> float:
        if self.num_frames < 2:
            raise ValueError("At least two frames are required to estimate replay frequency")
        deltas = np.diff(self.timestamps)
        valid = deltas[np.isfinite(deltas) & (deltas > 0)]
        if len(valid) == 0:
            raise ValueError("Pose timestamps are not strictly increasing")
        return float(1.0 / np.median(valid))


def resolve_episode_dir(dataset_path: Path | str, episode: int | str) -> Path:
    dataset_path = Path(dataset_path).expanduser()
    episode_name = str(episode)
    if not episode_name.startswith("episode"):
        episode_name = f"episode{episode_name}"
    episode_dir = dataset_path / episode_name
    if not episode_dir.is_dir():
        raise FileNotFoundError(f"Episode directory does not exist: {episode_dir}")
    return episode_dir


def _read_sync_paths(data_dir: Path) -> tuple[Path, ...]:
    sync_path = data_dir / "sync.txt"
    if not sync_path.is_file():
        raise FileNotFoundError(f"Missing synchronized file list: {sync_path}")

    paths = []
    with sync_path.open("r", encoding="utf-8") as f:
        for line in f:
            value = line.strip()
            if not value:
                continue
            path = Path(value)
            if not path.is_absolute():
                path = data_dir / path
            if not path.is_file():
                raise FileNotFoundError(f"sync.txt references a missing file: {path}")
            paths.append(path)
    return tuple(paths)


def _read_pose_mat(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    pose = np.asarray(
        [data["x"], data["y"], data["z"], data["roll"], data["pitch"], data["yaw"]],
        dtype=np.float32,
    )
    mat = np.eye(4, dtype=np.float32)
    mat[:3, :3] = st.Rotation.from_euler("xyz", pose[3:6]).as_matrix().astype(np.float32)
    mat[:3, 3] = pose[:3]
    return mat


def _read_gripper_distance(path: Path) -> float:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return float(data["distance"])


def load_pika_episode(
    dataset_path: Path | str,
    episode: int | str,
    pose_source: str = "localization/pose/pika",
    gripper_source: str = "gripper/encoder/pika",
) -> PikaEpisodeTrajectory:
    """Load the same synchronized pose/gripper streams used by training."""
    episode_dir = resolve_episode_dir(dataset_path, episode)
    pose_paths = _read_sync_paths(episode_dir / pose_source)
    gripper_paths = _read_sync_paths(episode_dir / gripper_source)
    if len(pose_paths) != len(gripper_paths):
        raise ValueError(
            f"Mismatched synchronized frame counts in {episode_dir}: "
            f"pose={len(pose_paths)}, gripper={len(gripper_paths)}"
        )
    if len(pose_paths) < 2:
        raise ValueError(f"Episode must contain at least two synchronized frames: {episode_dir}")

    timestamps = np.asarray([float(path.stem) for path in pose_paths], dtype=np.float64)
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError(f"Pose sync timestamps are not strictly increasing: {episode_dir}")
    pose_mats = np.stack([_read_pose_mat(path) for path in pose_paths], axis=0)
    gripper_distances = np.asarray(
        [_read_gripper_distance(path) for path in gripper_paths],
        dtype=np.float32,
    )
    return PikaEpisodeTrajectory(
        episode_dir=episode_dir,
        timestamps=timestamps,
        pose_mats=pose_mats,
        gripper_distances=gripper_distances,
        pose_paths=pose_paths,
        gripper_paths=gripper_paths,
    )


def build_pika_relative_actions(
    trajectory: PikaEpisodeTrajectory,
    base_frame: int,
    target_frames: Sequence[int],
) -> np.ndarray:
    """Build training-compatible pose10d + absolute-gripper actions.

    Every target is expressed relative to ``base_frame``. This is the key
    operation used at a replay chunk boundary: the data trajectory is rebased
    once, then the resulting relative targets are anchored to the previous
    commanded TCP target by the real-machine geometry helper.
    """
    target_frames = np.asarray(target_frames, dtype=np.int64)
    if target_frames.ndim != 1 or len(target_frames) == 0:
        raise ValueError("target_frames must be a non-empty one-dimensional sequence")
    if base_frame < 0 or base_frame >= trajectory.num_frames:
        raise IndexError(f"base_frame out of range: {base_frame}")
    if np.any(target_frames < 0) or np.any(target_frames >= trajectory.num_frames):
        raise IndexError(
            f"target_frames must be in [0, {trajectory.num_frames}): "
            f"{target_frames.tolist()}"
        )
    offsets = target_frames - base_frame
    if np.any(offsets == 0) or not (np.all(offsets > 0) or np.all(offsets < 0)):
        raise IndexError(
            f"target_frames must all be before or all be after base_frame={base_frame}: "
            f"{target_frames.tolist()}"
        )
    direction = 1 if offsets[0] > 0 else -1
    if len(target_frames) > 1 and np.any(np.diff(target_frames) * direction <= 0):
        raise ValueError(
            f"target_frames must be strictly ordered away from base_frame={base_frame}: "
            f"{target_frames.tolist()}"
        )

    base_inv = np.linalg.inv(trajectory.pose_mats[base_frame])
    relative_mats = base_inv @ trajectory.pose_mats[target_frames]
    pose10d = mat_to_pose10d(relative_mats)
    gripper = trajectory.gripper_distances[target_frames, None]
    return np.concatenate([pose10d, gripper], axis=-1).astype(np.float32)


def iter_replay_chunks(start_frame: int, end_frame: int, chunk_size: int):
    """Yield ``(base_frame, target_frames)`` with end_frame exclusive."""
    if start_frame < 0:
        raise ValueError(f"start_frame must be non-negative, got {start_frame}")
    if end_frame <= start_frame + 0:
        raise ValueError(f"end_frame must be greater than start_frame, got {start_frame}:{end_frame}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    base_frame = start_frame
    while base_frame < end_frame - 1:
        last_target = min(base_frame + chunk_size, end_frame - 1)
        target_frames = np.arange(base_frame + 1, last_target + 1, dtype=np.int64)
        yield base_frame, target_frames
        base_frame = last_target


def iter_reverse_replay_chunks(start_frame: int, chunk_size: int, stop_frame: int = 0):
    """Yield descending replay chunks from ``start_frame`` through ``stop_frame``."""
    if start_frame <= stop_frame:
        raise ValueError(
            f"start_frame must be greater than stop_frame, got {start_frame}:{stop_frame}"
        )
    if stop_frame < 0:
        raise ValueError(f"stop_frame must be non-negative, got {stop_frame}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    base_frame = start_frame
    while base_frame > stop_frame:
        last_target = max(base_frame - chunk_size, stop_frame)
        target_frames = np.arange(base_frame - 1, last_target - 1, -1, dtype=np.int64)
        yield base_frame, target_frames
        base_frame = last_target


def find_nearest_frame_for_timestamp(
    trajectory: PikaEpisodeTrajectory,
    timestamp: float,
) -> int:
    """Return the synchronized frame nearest to an in-range dataset timestamp.

    Ties resolve to the earlier frame so reverse replay never begins after the
    requested timestamp.
    """
    timestamp = float(timestamp)
    if not np.isfinite(timestamp):
        raise ValueError(f"Timestamp must be finite, got {timestamp}")
    first_timestamp = float(trajectory.timestamps[0])
    last_timestamp = float(trajectory.timestamps[-1])
    if timestamp < first_timestamp or timestamp > last_timestamp:
        raise ValueError(
            f"Timestamp {timestamp} is outside episode range "
            f"[{first_timestamp}, {last_timestamp}]"
        )

    right = int(np.searchsorted(trajectory.timestamps, timestamp, side="left"))
    if right == 0:
        return 0
    if right == trajectory.num_frames:
        return trajectory.num_frames - 1
    left = right - 1
    if timestamp - trajectory.timestamps[left] <= trajectory.timestamps[right] - timestamp:
        return left
    return right
