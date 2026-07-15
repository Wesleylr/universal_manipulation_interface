#!/usr/bin/env python3
"""Evaluate a Pika/UMI checkpoint on an offline dataset with per-channel MSE."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import dill
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diffusion_policy.common.pytorch_util import dict_apply  # noqa: E402
from diffusion_policy.workspace.base_workspace import BaseWorkspace  # noqa: E402


OmegaConf.register_new_resolver("eval", eval, replace=True)

ACTION_CHANNELS = [
    "rel_pos_x",
    "rel_pos_y",
    "rel_pos_z",
    "rot6d_0",
    "rot6d_1",
    "rot6d_2",
    "rot6d_3",
    "rot6d_4",
    "rot6d_5",
    "gripper_width",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", "-c", type=Path, required=True)
    parser.add_argument("--dataset-path", "-d", type=Path, required=True)
    parser.add_argument("--output-dir", "-o", type=Path, default=Path("data/eval_action_channel_mse"))
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=None, help="Limit dataset samples for quick checks.")
    parser.add_argument("--num-inference-steps", type=int, default=None)
    parser.add_argument("--model", choices=["auto", "ema", "raw"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-original-val-split", action="store_true")
    return parser.parse_args()


def load_policy(ckpt_path: Path, device: torch.device, output_dir: Path, model_choice: str):
    payload = torch.load(ckpt_path.open("rb"), pickle_module=dill, map_location="cpu")
    cfg = payload["cfg"]
    original_encoder_pretrained = bool(cfg.policy.obs_encoder.pretrained) if "pretrained" in cfg.policy.obs_encoder else None
    original_encoder_frozen = bool(cfg.policy.obs_encoder.frozen) if "frozen" in cfg.policy.obs_encoder else None
    original_depth_pretrained = (
        bool(cfg.policy.obs_encoder.depth_pretrained) if "depth_pretrained" in cfg.policy.obs_encoder else None
    )
    original_depth_frozen = bool(cfg.policy.obs_encoder.depth_frozen) if "depth_frozen" in cfg.policy.obs_encoder else None

    # The checkpoint state_dict already contains encoder weights. Avoid network
    # downloads during timm model construction on machines without cached weights.
    if "pretrained" in cfg.policy.obs_encoder:
        cfg.policy.obs_encoder.pretrained = False
    if "frozen" in cfg.policy.obs_encoder:
        cfg.policy.obs_encoder.frozen = False
    if "depth_pretrained" in cfg.policy.obs_encoder:
        cfg.policy.obs_encoder.depth_pretrained = False
    if "depth_frozen" in cfg.policy.obs_encoder:
        cfg.policy.obs_encoder.depth_frozen = False

    workspace_cls = hydra.utils.get_class(cfg._target_)
    workspace: BaseWorkspace = workspace_cls(cfg, output_dir=str(output_dir))
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)

    if model_choice == "raw":
        policy = workspace.model
        model_name = "raw"
    elif model_choice == "ema":
        policy = workspace.ema_model
        model_name = "ema"
    else:
        policy = workspace.ema_model if bool(cfg.training.use_ema) else workspace.model
        model_name = "ema" if bool(cfg.training.use_ema) else "raw"

    if policy is None:
        raise RuntimeError(f"Requested model {model_choice!r}, but checkpoint does not contain it.")

    policy.to(device)
    policy.eval()
    return (
        policy,
        cfg,
        model_name,
        original_encoder_pretrained,
        original_encoder_frozen,
        original_depth_pretrained,
        original_depth_frozen,
    )


def build_dataset(cfg: OmegaConf, dataset_path: Path, include_original_val_split: bool):
    dataset_cfg = OmegaConf.create(OmegaConf.to_container(cfg.task.dataset, resolve=True))
    dataset_cfg.dataset_path = str(dataset_path)
    if not include_original_val_split:
        dataset_cfg.val_ratio = 0.0
        dataset_cfg.val_episodes = None
        dataset_cfg.val_episode_ids = None
        dataset_cfg.max_train_episodes = None
    return hydra.utils.instantiate(dataset_cfg)


def tensor_to_device(batch: Any, device: torch.device) -> Any:
    return dict_apply(batch, lambda x: x.to(device, non_blocking=True) if isinstance(x, torch.Tensor) else x)


def evaluate(policy, cfg: OmegaConf, dataset, args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    if args.max_samples is not None:
        n = min(int(args.max_samples), len(dataset))
        dataset = Subset(dataset, range(n))

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    n_obs_steps = int(cfg.n_obs_steps)
    default_action_start = n_obs_steps - 1
    used_action_start = None

    sum_sq = None
    sum_abs = None
    max_abs = None
    total_vectors = 0
    total_sequences = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", mininterval=1.0):
            batch = tensor_to_device(batch, device)
            gt_full = batch["action"]
            pred = policy.predict_action(batch["obs"])["action"]
            if gt_full.shape[1] == pred.shape[1]:
                action_start = 0
                gt = gt_full
            else:
                action_start = default_action_start
                gt = gt_full[:, action_start : action_start + pred.shape[1]]
            if pred.shape != gt.shape:
                raise RuntimeError(f"Prediction/GT shape mismatch: pred={tuple(pred.shape)}, gt={tuple(gt.shape)}")
            if used_action_start is None:
                used_action_start = action_start
            elif used_action_start != action_start:
                raise RuntimeError("Inconsistent action window alignment across batches.")

            err = pred - gt
            sq = torch.sum(err.square(), dim=(0, 1)).detach().cpu().numpy()
            ab = torch.sum(err.abs(), dim=(0, 1)).detach().cpu().numpy()
            mx = torch.amax(err.abs(), dim=(0, 1)).detach().cpu().numpy()

            if sum_sq is None:
                sum_sq = sq
                sum_abs = ab
                max_abs = mx
            else:
                sum_sq += sq
                sum_abs += ab
                max_abs = np.maximum(max_abs, mx)

            total_sequences += int(pred.shape[0])
            total_vectors += int(pred.shape[0] * pred.shape[1])

    if total_vectors == 0 or sum_sq is None or sum_abs is None or max_abs is None:
        raise RuntimeError("No action vectors were evaluated.")

    mse = sum_sq / total_vectors
    mae = sum_abs / total_vectors
    rmse = np.sqrt(mse)

    return {
        "num_sequences": total_sequences,
        "num_action_vectors": total_vectors,
        "action_horizon_evaluated": int(policy.action_horizon),
        "gt_action_window_start": int(used_action_start or 0),
        "gt_action_window_end": int((used_action_start or 0) + policy.action_horizon),
        "overall_mse": float(np.mean(mse)),
        "position_mse": float(np.mean(mse[:3])),
        "rotation6d_mse": float(np.mean(mse[3:9])),
        "gripper_width_mse": float(mse[9]),
        "channel_mse": {name: float(value) for name, value in zip(ACTION_CHANNELS, mse)},
        "channel_rmse": {name: float(value) for name, value in zip(ACTION_CHANNELS, rmse)},
        "channel_mae": {name: float(value) for name, value in zip(ACTION_CHANNELS, mae)},
        "channel_max_abs": {name: float(value) for name, value in zip(ACTION_CHANNELS, max_abs)},
    }


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    (
        policy,
        cfg,
        selected_model,
        original_encoder_pretrained,
        original_encoder_frozen,
        original_depth_pretrained,
        original_depth_frozen,
    ) = load_policy(
        args.checkpoint, device, args.output_dir, args.model
    )
    if args.num_inference_steps is not None:
        policy.num_inference_steps = int(args.num_inference_steps)

    dataset = build_dataset(cfg, args.dataset_path, args.include_original_val_split)
    metrics = evaluate(policy, cfg, dataset, args, device)
    metrics.update(
        {
            "checkpoint": str(args.checkpoint.resolve()),
            "dataset_path": str(args.dataset_path.resolve()),
            "device": str(device),
            "selected_model": selected_model,
            "num_inference_steps": int(policy.num_inference_steps),
            "seed": int(args.seed),
            "max_samples": args.max_samples,
            "dataset_len_after_split": int(len(dataset)),
            "encoder_model_name": str(cfg.policy.obs_encoder.model_name),
            "depth_encoder_model_name": str(cfg.policy.obs_encoder.depth_model_name)
            if "depth_model_name" in cfg.policy.obs_encoder
            else None,
            "checkpoint_encoder_pretrained": original_encoder_pretrained,
            "checkpoint_encoder_frozen": original_encoder_frozen,
            "checkpoint_depth_encoder_pretrained": original_depth_pretrained,
            "checkpoint_depth_encoder_frozen": original_depth_frozen,
            "pretrained_init_skipped": True,
        }
    )

    output_path = args.output_dir / "action_channel_mse.json"
    output_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Saved: {output_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
