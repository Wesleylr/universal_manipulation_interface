#!/usr/bin/env bash
set -eo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_ROOT="/inspire/hdd/project/robot-dna/baojiachun-CZXS25130063/miniconda3"

source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate zehao_4dmap
set -u

: "${WANDB_API_KEY:?Export WANDB_API_KEY before running}"
export WANDB_MODE=online

cd "${ROOT_DIR}"
python train.py \
  --config-dir diffusion_policy/config \
  --config-name train_diffusion_unet_timm_pika_workspace \
  task.dataset_path=/inspire/hdd/project/robot-dna/baojiachun-CZXS25130063/lirui/home/ubuntu/Documents/CodeField/zehao/lirui/new_dataset/place_small_tissue_clipped \
  'task.dataset.val_episode_ids=[0]' \
  name=pika_depth_tissue \
  exp_name=tissue \
  "logging.group=${GROUP:-pika_depth_tissue}" \
  "logging.name=pika_depth_tissue_$(date +%Y%m%d_%H%M%S)" \
  training.freeze_encoder=False \
  policy.obs_encoder.frozen=True \
  policy.obs_encoder.depth_frozen=False \
  "$@"
