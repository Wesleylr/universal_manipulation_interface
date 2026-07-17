from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Dict, List, Sequence

import cv2
import numpy as np
import scipy.spatial.transform as st
import torch
from diffusion_policy.common.normalize_util import (
    array_to_stats,
    get_identity_normalizer_from_stat,
    get_image_identity_normalizer,
    get_range_normalizer_from_stat,
)
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer


def _episode_sort_key(path: Path) -> int:
    name = path.name
    if name.startswith("episode"):
        suffix = name[len("episode") :]
        if suffix.isdigit():
            return int(suffix)
    return 10**9


def _timestamp_from_path(path: Path) -> float:
    return float(path.stem)


def _pose_to_mat(pose: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float32)
    mat = np.zeros(pose.shape[:-1] + (4, 4), dtype=np.float32)
    mat[..., :3, :3] = st.Rotation.from_euler("xyz", pose[..., 3:6]).as_matrix()
    mat[..., :3, 3] = pose[..., :3]
    mat[..., 3, 3] = 1.0
    return mat


def _mat_to_rot6d(mat: np.ndarray) -> np.ndarray:
    batch_shape = mat.shape[:-2]
    return mat[..., :2, :3].copy().reshape(batch_shape + (6,)).astype(np.float32)


def _mat_to_pose10d(mat: np.ndarray) -> np.ndarray:
    return np.concatenate([mat[..., :3, 3], _mat_to_rot6d(mat[..., :3, :3])], axis=-1).astype(np.float32)


def _create_indices(
    episode_ends: np.ndarray,
    sequence_length: int,
    episode_mask: np.ndarray,
    pad_before: int = 0,
    pad_after: int = 0,
) -> np.ndarray:
    pad_before = min(max(pad_before, 0), sequence_length - 1)
    pad_after = min(max(pad_after, 0), sequence_length - 1)
    indices = []
    for episode_idx, episode_end in enumerate(episode_ends):
        if not episode_mask[episode_idx]:
            continue
        episode_start = 0 if episode_idx == 0 else episode_ends[episode_idx - 1]
        episode_length = episode_end - episode_start
        min_start = -pad_before
        max_start = episode_length - sequence_length + pad_after
        for idx in range(min_start, max_start + 1):
            buffer_start = max(idx, 0) + episode_start
            buffer_end = min(idx + sequence_length, episode_length) + episode_start
            sample_start = buffer_start - (idx + episode_start)
            sample_end = sequence_length - ((idx + sequence_length + episode_start) - buffer_end)
            indices.append([buffer_start, buffer_end, sample_start, sample_end])
    return np.asarray(indices, dtype=np.int64)


def _get_val_mask(n_episodes: int, val_ratio: float, seed: int = 0, val_episodes: int | None = None) -> np.ndarray:
    val_mask = np.zeros(n_episodes, dtype=bool)
    if val_episodes is not None:
        n_val = int(val_episodes)
        if n_val <= 0:
            return val_mask
        n_val = min(n_val, n_episodes - 1)
    elif val_ratio <= 0:
        return val_mask
    else:
        n_val = min(max(1, round(n_episodes * val_ratio)), n_episodes - 1)
    rng = np.random.default_rng(seed=seed)
    val_idxs = rng.choice(n_episodes, size=n_val, replace=False)
    val_mask[val_idxs] = True
    return val_mask


def _get_val_mask_from_episode_ids(episode_ids: Sequence[int], val_episode_ids: Sequence[int | str]) -> np.ndarray:
    id_to_idx = {episode_id: idx for idx, episode_id in enumerate(episode_ids)}
    val_ids = []
    for value in val_episode_ids:
        if isinstance(value, str) and value.startswith("episode"):
            value = value[len("episode") :]
        val_ids.append(int(value))

    missing_ids = sorted(set(val_ids) - set(id_to_idx))
    if missing_ids:
        raise ValueError(f"val_episode_ids not found in dataset: {missing_ids}. Available episode ids: {episode_ids}")

    val_mask = np.zeros(len(episode_ids), dtype=bool)
    for episode_id in val_ids:
        val_mask[id_to_idx[episode_id]] = True
    return val_mask


def _downsample_mask(mask: np.ndarray, max_n: int | None, seed: int = 0) -> np.ndarray:
    if max_n is None or np.sum(mask) <= max_n:
        return mask
    rng = np.random.default_rng(seed=seed)
    current_idxs = np.nonzero(mask)[0]
    selected = rng.choice(current_idxs, size=int(max_n), replace=False)
    result = np.zeros_like(mask)
    result[selected] = True
    return result


def _resize_masked_depth(
    depth: np.ndarray,
    valid_mask: np.ndarray,
    output_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    valid_weight = cv2.resize(valid_mask, output_size, interpolation=cv2.INTER_AREA).astype(np.float32)
    weighted_depth = cv2.resize(depth * valid_mask, output_size, interpolation=cv2.INTER_AREA).astype(np.float32)
    resized_depth = np.zeros_like(valid_weight, dtype=np.float32)
    np.divide(weighted_depth, valid_weight, out=resized_depth, where=valid_weight > 1e-6)
    return resized_depth, np.clip(valid_weight, 0.0, 1.0)


def preprocess_pika_depth(
    depth_raw: np.ndarray,
    shape: Sequence[int],
    depth_scale: float,
    depth_min_m: float,
    depth_max_m: float,
) -> np.ndarray:
    channels, height, width = [int(value) for value in shape]
    if depth_min_m >= depth_max_m:
        raise ValueError(f"depth_min_m must be smaller than depth_max_m, got {depth_min_m} >= {depth_max_m}")

    depth_raw = np.asarray(depth_raw)
    if depth_raw.ndim == 3:
        depth_raw = depth_raw[..., 0]
    raw = depth_raw.astype(np.float32)
    depth_m = raw * np.float32(depth_scale)
    valid = np.isfinite(depth_m) & (raw > 0) & (raw < 65535)
    valid &= (depth_m >= depth_min_m) & (depth_m <= depth_max_m)

    clipped = np.clip(depth_m, depth_min_m, depth_max_m)
    clipped[~valid] = depth_max_m
    depth_norm = (clipped - depth_min_m) / max(depth_max_m - depth_min_m, 1e-6)
    depth_norm, valid_weight = _resize_masked_depth(
        depth_norm,
        valid.astype(np.float32),
        output_size=(width, height),
    )

    if channels == 1:
        result = depth_norm[None]
    elif channels == 2:
        result = np.stack([depth_norm, valid_weight], axis=0)
    elif channels == 3:
        result = np.stack([depth_norm, valid_weight, depth_norm * valid_weight], axis=0)
    else:
        raise ValueError(f"Unsupported depth shape {shape}; expected 1, 2, or 3 channels")
    return result.astype(np.float32)


class PikaPickPlaceImageDataset(BaseImageDataset):
    """Dataset for the local Pika/Realman pick-place recording layout.

    Expected episode layout:
      episodeN/camera/color/pikaFisheyeCamera/<timestamp>.jpg
      episodeN/camera/color/pikaDepthCamera/<timestamp>.jpg
      episodeN/camera/depth/pikaDepthCamera/<timestamp>.png
      episodeN/localization/pose/pika/<timestamp>.json
      episodeN/gripper/encoder/pika/<timestamp>.json
      required sync.txt in each data directory, generated by data_tools data_sync

    Proprio observation follows the UMI pose convention. Both the original
    local Pika key names and UMI-style robot0 key names are supported:
      robot_eef_pos / robot0_eef_pos: relative TCP position [3]
      robot_eef_rot_axis_angle / robot0_eef_rot_axis_angle: relative TCP rotation_6d [6]
      gripper_width / robot0_gripper_width: absolute gripper distance [1]
      robot0_eef_rot_axis_angle_wrt_start: TCP rotation_6d relative to the
        first TCP pose of the episode [6]

    Action follows the UMI convention:
      relative target pose10d + absolute gripper distance [10]

    The TCP proprio pose is represented relative to the last observation frame
    of each training sample, matching UMI's real-inference transform.
    """

    def __init__(
        self,
        shape_meta: dict,
        dataset_path: str,
        horizon: int = 16,
        pad_before: int = 0,
        pad_after: int = 0,
        n_obs_steps: int | None = None,
        n_latency_steps: int = 0,
        seed: int = 42,
        val_ratio: float = 0.0,
        val_episodes: int | None = None,
        val_episode_ids: Sequence[int | str] | None = None,
        max_train_episodes: int | None = None,
        pose_source: str = "localization/pose/pika",
        gripper_source: str = "gripper/encoder/pika",
        camera_sources: Dict[str, str] | None = None,
        image_shape: Sequence[int] | None = None,
        depth_scale: float = 1.0e-4,
        depth_min_m: float = 0.03,
        depth_max_m: float = 1.5,
    ):
        assert os.path.isdir(dataset_path), dataset_path

        self.shape_meta = shape_meta
        self.dataset_path = Path(dataset_path)
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.n_obs_steps = n_obs_steps
        self.n_latency_steps = n_latency_steps
        self.pose_source = pose_source
        self.gripper_source = gripper_source

        obs_meta = shape_meta["obs"]
        self.rgb_keys = [key for key, attr in obs_meta.items() if attr.get("type", "low_dim") == "rgb"]
        self.depth_keys = [key for key, attr in obs_meta.items() if attr.get("type", "low_dim") == "depth"]
        self.lowdim_keys = [key for key, attr in obs_meta.items() if attr.get("type", "low_dim") == "low_dim"]
        if camera_sources is None:
            camera_sources = {
                "fisheye_camera": "camera/color/pikaFisheyeCamera",
                "front_camera": "camera/color/pikaDepthCamera",
                "camera0_rgb": "camera/color/pikaFisheyeCamera",
                "camera1_rgb": "camera/color/pikaDepthCamera",
                "camera1_depth": "camera/depth/pikaDepthCamera",
            }
        self.camera_sources = dict(camera_sources)
        missing_camera_keys = sorted(set(self.rgb_keys + self.depth_keys) - set(self.camera_sources))
        if missing_camera_keys:
            raise ValueError(f"Missing camera_sources for image keys: {missing_camera_keys}")
        self.depth_scale = float(depth_scale)
        self.depth_min_m = float(depth_min_m)
        self.depth_max_m = float(depth_max_m)
        if self.depth_min_m >= self.depth_max_m:
            raise ValueError(f"depth_min_m must be smaller than depth_max_m, got {self.depth_min_m} >= {self.depth_max_m}")

        if image_shape is None:
            image_keys = self.rgb_keys + self.depth_keys
            first_image_key = image_keys[0]
            image_shape = obs_meta[first_image_key]["shape"]
        self.image_shape = tuple(image_shape)
        assert len(self.image_shape) == 3
        self.image_height = int(self.image_shape[1])
        self.image_width = int(self.image_shape[2])

        self.samples: List[dict] = []
        self.episode_ends: List[int] = []
        self.episode_ids: List[int] = []
        self._load_episodes()
        if not self.samples:
            raise RuntimeError(f"No usable samples found in {self.dataset_path}")

        if val_episode_ids is not None:
            val_mask = _get_val_mask_from_episode_ids(self.episode_ids, val_episode_ids)
        else:
            val_mask = _get_val_mask(len(self.episode_ends), val_ratio=val_ratio, seed=seed, val_episodes=val_episodes)
        train_mask = _downsample_mask(~val_mask, max_train_episodes, seed=seed)
        self.val_mask = val_mask
        self.train_mask = train_mask
        self.episode_mask = train_mask
        self.indices = _create_indices(
            episode_ends=np.asarray(self.episode_ends, dtype=np.int64),
            sequence_length=horizon + n_latency_steps,
            episode_mask=self.episode_mask,
            pad_before=pad_before,
            pad_after=pad_after,
        )

        self.all_actions = self._compute_action_arrays(self.indices)
        self.lowdim_arrays = self._compute_lowdim_arrays(self.indices)

    def _load_episodes(self) -> None:
        episode_dirs = sorted(
            [path for path in self.dataset_path.iterdir() if path.is_dir() and path.name.startswith("episode")],
            key=_episode_sort_key,
        )
        for episode_dir in episode_dirs:
            episode_samples = self._load_episode(episode_dir)
            if len(episode_samples) < 2:
                continue
            self.samples.extend(episode_samples)
            self.episode_ends.append(len(self.samples))
            self.episode_ids.append(_episode_sort_key(episode_dir))

    def _load_episode(self, episode_dir: Path) -> List[dict]:
        return self._load_episode_from_sync(episode_dir)

    @staticmethod
    def _raise_missing_sync(data_dir: Path) -> None:
        raise FileNotFoundError(
            f"Missing sync.txt in {data_dir}. "
            "Run `ros2 launch data_tools run_data_sync.launch.py "
            "type:=single_pika datasetDir:=$PIKA_DATASET_DIR episodeIndex:=-1` before training."
        )

    @staticmethod
    def _read_sync_paths(data_dir: Path) -> List[Path]:
        sync_path = data_dir / "sync.txt"
        if not sync_path.exists():
            PikaPickPlaceImageDataset._raise_missing_sync(data_dir)

        paths = []
        with sync_path.open("r", encoding="utf-8") as f:
            for line in f:
                value = line.strip()
                if not value:
                    continue
                path = Path(value)
                if not path.is_absolute():
                    path = data_dir / path
                paths.append(path)
        return paths

    def _load_episode_from_sync(self, episode_dir: Path) -> List[dict]:
        camera_paths_by_key = {}
        for key in self.rgb_keys + self.depth_keys:
            camera_dir = episode_dir / self.camera_sources[key]
            paths = self._read_sync_paths(camera_dir)
            camera_paths_by_key[key] = paths

        pose_dir = episode_dir / self.pose_source
        gripper_dir = episode_dir / self.gripper_source
        pose_paths = self._read_sync_paths(pose_dir)
        gripper_paths = self._read_sync_paths(gripper_dir)

        path_counts = {
            **{key: len(paths) for key, paths in camera_paths_by_key.items()},
            self.pose_source: len(pose_paths),
            self.gripper_source: len(gripper_paths),
        }
        unique_counts = set(path_counts.values())
        if len(unique_counts) != 1:
            raise ValueError(f"Mismatched sync frame counts in {episode_dir}: {path_counts}")

        frame_count = unique_counts.pop()
        if frame_count < 2:
            return []

        if "front_camera" in camera_paths_by_key:
            base_key = "front_camera"
        elif "camera1_rgb" in camera_paths_by_key:
            base_key = "camera1_rgb"
        else:
            base_key = self.rgb_keys[0]
        episode_samples = []
        for idx in range(frame_count):
            rgb_paths = {key: paths[idx] for key, paths in camera_paths_by_key.items()}
            pose_path = pose_paths[idx]
            gripper_path = gripper_paths[idx]
            frame_paths = list(rgb_paths.values()) + [pose_path, gripper_path]
            missing_paths = [path for path in frame_paths if not path.exists()]
            if missing_paths:
                missing_text = ", ".join(str(path) for path in missing_paths)
                raise FileNotFoundError(f"Missing sync-referenced data file(s): {missing_text}")

            pose = self._read_pose(pose_path)
            gripper_distance = self._read_gripper_distance(gripper_path)
            state = np.concatenate([pose, np.asarray([gripper_distance], dtype=np.float32)], axis=0)
            episode_samples.append(
                {
                    "timestamp": _timestamp_from_path(rgb_paths[base_key]),
                    "image_paths": rgb_paths,
                    "state": state,
                }
            )

        return self._finalize_episode_samples(episode_samples)

    @staticmethod
    def _finalize_episode_samples(episode_samples: List[dict]) -> List[dict]:
        if len(episode_samples) < 2:
            return []
        states = np.stack([sample["state"] for sample in episode_samples], axis=0)
        demo_start_tcp_pose = states[0, :6].astype(np.float32)
        for idx, (sample, state) in enumerate(zip(episode_samples, states)):
            target_idx = min(idx + 1, len(states) - 1)
            sample["tcp_pose"] = state[:6].astype(np.float32)
            sample["gripper_distance"] = np.asarray([state[6]], dtype=np.float32)
            sample["target_tcp_pose"] = states[target_idx, :6].astype(np.float32)
            sample["target_gripper_distance"] = np.asarray([states[target_idx, 6]], dtype=np.float32)
            sample["demo_start_tcp_pose"] = demo_start_tcp_pose
        return episode_samples

    def _build_relative_lowdim_obs(
        self,
        tcp_poses: np.ndarray,
        gripper_distances: np.ndarray,
        demo_start_tcp_pose: np.ndarray | None = None,
    ) -> Dict[str, np.ndarray]:
        tcp_poses = np.asarray(tcp_poses, dtype=np.float32)
        gripper_distances = np.asarray(gripper_distances, dtype=np.float32).reshape(-1, 1)
        pose_mat = _pose_to_mat(tcp_poses)
        base_pose_mat = pose_mat[-1]
        rel_pose_mat = np.linalg.inv(base_pose_mat) @ pose_mat
        pose10d = _mat_to_pose10d(rel_pose_mat)
        wrt_start_pose10d = None
        if demo_start_tcp_pose is not None:
            start_pose_mat = _pose_to_mat(np.asarray(demo_start_tcp_pose, dtype=np.float32))
            rel_start_pose_mat = np.linalg.inv(start_pose_mat) @ pose_mat
            wrt_start_pose10d = _mat_to_pose10d(rel_start_pose_mat)

        obs = {}
        for key in self.lowdim_keys:
            if key in {"robot_eef_pos", "robot0_eef_pos"}:
                obs[key] = pose10d[:, :3].astype(np.float32)
            elif key in {"robot_eef_rot_axis_angle", "robot0_eef_rot_axis_angle"}:
                obs[key] = pose10d[:, 3:9].astype(np.float32)
            elif key in {"robot0_eef_rot_axis_angle_wrt_start", "robot_eef_rot_axis_angle_wrt_start"}:
                if wrt_start_pose10d is None:
                    raise ValueError(f"{key} requires demo_start_tcp_pose")
                obs[key] = wrt_start_pose10d[:, 3:9].astype(np.float32)
            elif key in {"gripper_width", "gripper_distance", "robot0_gripper_width"}:
                obs[key] = gripper_distances.astype(np.float32)
            else:
                raise ValueError(f"Unsupported low_dim key: {key}")
        return obs

    @staticmethod
    def _read_pose(path: Path) -> np.ndarray:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return np.asarray(
            [data["x"], data["y"], data["z"], data["roll"], data["pitch"], data["yaw"]],
            dtype=np.float32,
        )

    @staticmethod
    def _read_gripper_distance(path: Path) -> float:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return float(data["distance"])

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.episode_mask = self.val_mask
        val_set.indices = _create_indices(
            episode_ends=np.asarray(self.episode_ends, dtype=np.int64),
            sequence_length=self.horizon + self.n_latency_steps,
            episode_mask=self.val_mask,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
        )
        val_set.all_actions = self._compute_action_arrays(val_set.indices)
        val_set.lowdim_arrays = self._compute_lowdim_arrays(val_set.indices)
        return val_set

    def _compute_lowdim_arrays(self, indices: np.ndarray) -> Dict[str, np.ndarray]:
        lowdim_values = {key: [] for key in self.lowdim_keys}
        for index_row in indices:
            sample_indices = self._get_sample_indices(index_row)
            tcp_poses = np.stack([self.samples[sample_idx]["tcp_pose"] for sample_idx in sample_indices], axis=0)
            gripper_distances = np.stack(
                [self.samples[sample_idx]["gripper_distance"] for sample_idx in sample_indices],
                axis=0,
            )
            demo_start_tcp_pose = self.samples[sample_indices[0]]["demo_start_tcp_pose"]
            obs = self._build_relative_lowdim_obs(
                tcp_poses[: self.n_obs_steps],
                gripper_distances[: self.n_obs_steps],
                demo_start_tcp_pose=demo_start_tcp_pose,
            )
            for key, value in obs.items():
                lowdim_values[key].append(value)
        return {
            key: np.concatenate(values, axis=0).astype(np.float32)
            for key, values in lowdim_values.items()
            if values
        }

    def _build_relative_actions(
        self,
        target_tcp_poses: np.ndarray,
        target_gripper_distances: np.ndarray,
        base_tcp_pose: np.ndarray,
    ) -> np.ndarray:
        target_tcp_poses = np.asarray(target_tcp_poses, dtype=np.float32)
        target_gripper_distances = np.asarray(target_gripper_distances, dtype=np.float32).reshape(-1, 1)
        target_pose_mat = _pose_to_mat(target_tcp_poses)
        base_pose_mat = _pose_to_mat(np.asarray(base_tcp_pose, dtype=np.float32))
        rel_action_mat = np.linalg.inv(base_pose_mat) @ target_pose_mat
        action_pose10d = _mat_to_pose10d(rel_action_mat)
        return np.concatenate([action_pose10d, target_gripper_distances], axis=-1).astype(np.float32)

    def _compute_action_arrays(self, indices: np.ndarray) -> np.ndarray:
        action_values = []
        for index_row in indices:
            sample_indices = self._get_sample_indices(index_row)
            tcp_poses = np.stack([self.samples[sample_idx]["tcp_pose"] for sample_idx in sample_indices], axis=0)
            target_tcp_poses = np.stack(
                [self.samples[sample_idx]["target_tcp_pose"] for sample_idx in sample_indices],
                axis=0,
            )
            target_gripper_distances = np.stack(
                [self.samples[sample_idx]["target_gripper_distance"] for sample_idx in sample_indices],
                axis=0,
            )
            base_tcp_pose = tcp_poses[self.n_obs_steps - 1]
            actions = self._build_relative_actions(
                target_tcp_poses,
                target_gripper_distances,
                base_tcp_pose=base_tcp_pose,
            )
            if self.n_latency_steps > 0:
                actions = actions[self.n_latency_steps :]
            action_values.append(actions)
        return np.concatenate(action_values, axis=0).astype(np.float32)

    def get_normalizer(self, **kwargs) -> LinearNormalizer:
        normalizer = LinearNormalizer()
        normalizer["action"] = self._get_umi_action_normalizer(self.all_actions)
        for key in self.lowdim_keys:
            stat = array_to_stats(self.lowdim_arrays[key])
            if key in {"robot_eef_pos", "robot0_eef_pos"}:
                normalizer[key] = get_range_normalizer_from_stat(stat)
            elif key in {
                "robot_eef_rot_axis_angle",
                "robot0_eef_rot_axis_angle",
                "robot_eef_rot_axis_angle_wrt_start",
                "robot0_eef_rot_axis_angle_wrt_start",
            }:
                normalizer[key] = get_identity_normalizer_from_stat(stat)
            elif key in {"gripper_width", "gripper_distance", "robot0_gripper_width"}:
                normalizer[key] = get_range_normalizer_from_stat(stat)
            else:
                raise ValueError(f"Unsupported low_dim key for normalizer: {key}")
        for key in self.rgb_keys:
            normalizer[key] = get_image_identity_normalizer()
        for key in self.depth_keys:
            normalizer[key] = get_image_identity_normalizer()
        return normalizer

    @staticmethod
    def _get_umi_action_normalizer(actions: np.ndarray) -> SingleFieldLinearNormalizer:
        if actions.shape[-1] != 10:
            raise ValueError(f"Expected 10D UMI-style actions, got shape {actions.shape}")

        pos_stats = array_to_stats(actions[..., :3])
        rot_stats = array_to_stats(actions[..., 3:9])
        gripper_stats = array_to_stats(actions[..., 9:10])

        pos_normalizer = get_range_normalizer_from_stat(pos_stats)
        rot_normalizer = get_identity_normalizer_from_stat(rot_stats)
        gripper_normalizer = get_range_normalizer_from_stat(gripper_stats)

        def params_to_numpy(normalizer: SingleFieldLinearNormalizer, key: str) -> np.ndarray:
            return normalizer.params_dict[key].detach().cpu().numpy()

        scale = np.concatenate(
            [
                params_to_numpy(pos_normalizer, "scale"),
                params_to_numpy(rot_normalizer, "scale"),
                params_to_numpy(gripper_normalizer, "scale"),
            ],
            axis=-1,
        )
        offset = np.concatenate(
            [
                params_to_numpy(pos_normalizer, "offset"),
                params_to_numpy(rot_normalizer, "offset"),
                params_to_numpy(gripper_normalizer, "offset"),
            ],
            axis=-1,
        )
        input_stats = {
            key: np.concatenate([pos_stats[key], rot_stats[key], gripper_stats[key]], axis=-1)
            for key in pos_stats
        }
        return SingleFieldLinearNormalizer.create_manual(
            scale=scale,
            offset=offset,
            input_stats_dict=input_stats,
        )

    def get_all_actions(self) -> torch.Tensor:
        return torch.from_numpy(self.all_actions)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        data = self._sample_sequence(idx)
        t_slice = slice(self.n_obs_steps)
        obs_dict = {}
        for key in self.rgb_keys:
            images = [self._read_image(path) for path in data[key][t_slice]]
            obs_dict[key] = torch.from_numpy(np.stack(images, axis=0))
        for key in self.depth_keys:
            depths = [self._read_depth(path, self.shape_meta["obs"][key]["shape"]) for path in data[key][t_slice]]
            obs_dict[key] = torch.from_numpy(np.stack(depths, axis=0))
        lowdim_obs = self._build_relative_lowdim_obs(
            data["_tcp_pose"][t_slice],
            data["_gripper_distance"][t_slice],
            demo_start_tcp_pose=data["_demo_start_tcp_pose"],
        )
        for key, value in lowdim_obs.items():
            obs_dict[key] = torch.from_numpy(value.astype(np.float32))

        action = self._build_relative_actions(
            data["_target_tcp_pose"],
            data["_target_gripper_distance"],
            base_tcp_pose=data["_tcp_pose"][self.n_obs_steps - 1],
        )
        if self.n_latency_steps > 0:
            action = action[self.n_latency_steps :]

        return {
            "obs": obs_dict,
            "action": torch.from_numpy(action),
        }

    def _sample_sequence(self, idx: int) -> dict:
        sample_indices = self._get_sample_indices(self.indices[idx])

        result = {key: [] for key in self.rgb_keys + self.depth_keys}
        result["_tcp_pose"] = []
        result["_gripper_distance"] = []
        result["_target_tcp_pose"] = []
        result["_target_gripper_distance"] = []
        result["_demo_start_tcp_pose"] = None
        for sample_idx in sample_indices:
            sample = self.samples[sample_idx]
            for key in self.rgb_keys + self.depth_keys:
                result[key].append(sample["image_paths"][key])
            result["_tcp_pose"].append(sample["tcp_pose"])
            result["_gripper_distance"].append(sample["gripper_distance"])
            result["_target_tcp_pose"].append(sample["target_tcp_pose"])
            result["_target_gripper_distance"].append(sample["target_gripper_distance"])
            if result["_demo_start_tcp_pose"] is None:
                result["_demo_start_tcp_pose"] = sample["demo_start_tcp_pose"]

        result["_tcp_pose"] = np.stack(result["_tcp_pose"], axis=0).astype(np.float32)
        result["_gripper_distance"] = np.stack(result["_gripper_distance"], axis=0).astype(np.float32)
        result["_target_tcp_pose"] = np.stack(result["_target_tcp_pose"], axis=0).astype(np.float32)
        result["_target_gripper_distance"] = np.stack(result["_target_gripper_distance"], axis=0).astype(np.float32)
        result["_demo_start_tcp_pose"] = np.asarray(result["_demo_start_tcp_pose"], dtype=np.float32)
        return result

    def _get_sample_indices(self, index_row: np.ndarray) -> List[int]:
        buffer_start, buffer_end, sample_start, sample_end = index_row
        sample_indices = list(range(buffer_start, buffer_end))
        sequence_length = self.horizon + self.n_latency_steps
        if sample_start > 0:
            sample_indices = [sample_indices[0]] * sample_start + sample_indices
        if sample_end < sequence_length:
            sample_indices = sample_indices + [sample_indices[-1]] * (sequence_length - sample_end)
        return sample_indices

    def _read_image(self, path: Path) -> np.ndarray:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Failed to read image: {path}")
        image = cv2.resize(image, (self.image_width, self.image_height), interpolation=cv2.INTER_AREA)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = np.moveaxis(image, -1, 0).astype(np.float32) / 255.0
        return image

    def _read_depth(self, path: Path, shape: Sequence[int]) -> np.ndarray:
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise RuntimeError(f"Failed to read depth image: {path}")
        return preprocess_pika_depth(
            depth,
            shape=shape,
            depth_scale=self.depth_scale,
            depth_min_m=self.depth_min_m,
            depth_max_m=self.depth_max_m,
        )
