#!/usr/bin/env bash
set -eo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_ROOT="/inspire/hdd/project/robot-dna/baojiachun-CZXS25130063/miniconda3"

source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate 4dmap
set -u

: "${WANDB_API_KEY:?Export WANDB_API_KEY before running}"
export WANDB_MODE=online

GROUP="${GROUP:-pika_depth_food_tissue_$(date +%Y%m%d_%H%M%S)}"

cd "${ROOT_DIR}"

run_train() {
  local tag="$1"
  local dataset_path="$2"
  local val_episode_ids="$3"

  python train.py \
    --config-dir diffusion_policy/config \
    --config-name train_diffusion_unet_timm_pika_workspace \
    "task.dataset_path=${dataset_path}" \
    "task.dataset.val_episode_ids=${val_episode_ids}" \
    "name=pika_depth_${tag}" \
    "exp_name=${tag}" \
    "logging.group=${GROUP}" \
    "logging.name=pika_depth_${tag}_$(date +%Y%m%d_%H%M%S)" \
    training.freeze_encoder=False \
    policy.obs_encoder.frozen=True \
    policy.obs_encoder.depth_frozen=False \
    "${@:4}"
}

run_train \
  food \
  /inspire/hdd/project/robot-dna/baojiachun-CZXS25130063/lirui/place_food_merged_dedup \
  '[0,33]' \
  "$@"

run_train \
  tissue \
  /inspire/hdd/project/robot-dna/baojiachun-CZXS25130063/lirui/place_tissue_merged \
  '[0,34]' \
  "$@"
