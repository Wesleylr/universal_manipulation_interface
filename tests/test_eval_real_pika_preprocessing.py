from collections import deque

import numpy as np
import torch

from diffusion_policy.dataset.pika_pick_place_image_dataset import PikaPickPlaceImageDataset, _pose_to_mat
from scripts_real.eval_real_pika import build_policy_obs_batch


def test_training_and_real_eval_lowdim_preprocessing_are_identical_in_same_frame():
    keys = [
        "robot0_eef_pos",
        "robot0_eef_rot_axis_angle",
        "robot0_gripper_width",
        "robot0_eef_rot_axis_angle_wrt_start",
    ]
    shape_meta = {
        "obs": {
            "robot0_eef_pos": {"type": "low_dim", "shape": [3]},
            "robot0_eef_rot_axis_angle": {"type": "low_dim", "shape": [6]},
            "robot0_gripper_width": {"type": "low_dim", "shape": [1]},
            "robot0_eef_rot_axis_angle_wrt_start": {"type": "low_dim", "shape": [6]},
        }
    }
    tcp_poses = np.asarray(
        [
            [0.10, -0.20, 0.30, 0.10, -0.20, 0.30],
            [0.11, -0.18, 0.29, 0.12, -0.19, 0.27],
        ],
        dtype=np.float32,
    )
    gripper = np.asarray([[0.02], [0.03]], dtype=np.float32)
    start_pose = np.asarray([0.08, -0.22, 0.31, 0.05, -0.21, 0.32], dtype=np.float32)

    dataset = PikaPickPlaceImageDataset.__new__(PikaPickPlaceImageDataset)
    dataset.lowdim_keys = keys
    training = dataset._build_relative_lowdim_obs(
        tcp_poses,
        gripper,
        demo_start_tcp_pose=start_pose,
    )

    pose_mats = _pose_to_mat(tcp_poses)
    history = {
        "_rm_tcp_pose_mat": deque(
            [torch.from_numpy(pose_mat.astype(np.float32)) for pose_mat in pose_mats],
            maxlen=2,
        ),
        "_gripper_distance": deque(
            [torch.from_numpy(value.astype(np.float32)) for value in gripper],
            maxlen=2,
        ),
    }
    inference = build_policy_obs_batch(
        history,
        shape_meta,
        device=torch.device("cpu"),
        rm_to_pika_transform=np.eye(4, dtype=np.float32),
        start_rm_tcp_pose_mat=_pose_to_mat(start_pose),
    )

    for key in keys:
        np.testing.assert_allclose(inference[key][0].numpy(), training[key], atol=1e-6)
