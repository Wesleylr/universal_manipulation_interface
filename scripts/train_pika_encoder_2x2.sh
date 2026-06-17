#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/ubuntu/Documents/CodeField/zehao/lirui/universal_manipulation_interface"
PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/miniconda3/envs/pika/bin/python}"

EPOCHS="${EPOCHS:-120}"
BATCH_SIZE="${BATCH_SIZE:-16}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-$BATCH_SIZE}"
NUM_WORKERS="${NUM_WORKERS:-8}"
TOPK="${TOPK:-20}"
GROUP="${GROUP:-pika_encoder_2x2_$(date +%Y%m%d_%H%M%S)}"
DRY_RUN="${DRY_RUN:-0}"

export WANDB_MODE=online
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"

cd "$ROOT_DIR"

run_train() {
    local dataset_name="$1"
    local dataset_path="$2"
    local encoder="$3"
    local stamp
    local run_name

    stamp="$(date +%Y%m%d_%H%M%S)"
    run_name="pika_${dataset_name}_${encoder}_${stamp}"

    local common_overrides=(
        "task.dataset_path=${dataset_path}"
        "name=pika_${encoder}"
        "exp_name=${dataset_name}_${encoder}"
        "logging.mode=online"
        "logging.group=${GROUP}"
        "logging.name=${run_name}"
        "training.num_epochs=${EPOCHS}"
        "training.freeze_encoder=True"
        "training.resume=False"
        "dataloader.batch_size=${BATCH_SIZE}"
        "val_dataloader.batch_size=${VAL_BATCH_SIZE}"
        "dataloader.num_workers=${NUM_WORKERS}"
        "val_dataloader.num_workers=${NUM_WORKERS}"
        "checkpoint.topk.k=${TOPK}"
    )

    local encoder_overrides=()
    case "$encoder" in
        convnext)
            encoder_overrides=(
                "policy.obs_encoder.model_name=convnext_base.clip_laion2b_augreg_ft_in12k"
                "policy.obs_encoder.frozen=True"
                "policy.obs_encoder.feature_aggregation=soft_attention"
                "policy.obs_encoder.downsample_ratio=32"
            )
            ;;
        dinov2)
            encoder_overrides=(
                "policy.obs_encoder.model_name=vit_base_patch14_dinov2"
                "policy.obs_encoder.frozen=True"
                "policy.obs_encoder.feature_aggregation=null"
                "policy.obs_encoder.downsample_ratio=32"
            )
            ;;
        *)
            echo "Unknown encoder: ${encoder}" >&2
            return 2
            ;;
    esac

    echo "==== ${run_name} ===="
    echo "dataset=${dataset_path}"
    echo "encoder=${encoder}"
    echo "wandb_group=${GROUP}"

    local cmd=(
        "$PYTHON_BIN" train.py
        --config-dir diffusion_policy/config
        --config-name train_diffusion_unet_timm_pika_workspace
        "${common_overrides[@]}"
        "${encoder_overrides[@]}"
    )

    if [[ "$DRY_RUN" == "1" ]]; then
        printf '%q ' "${cmd[@]}"
        echo
    else
        "${cmd[@]}"
    fi
}

datasets=(
    "toilet_paper|/home/ubuntu/Documents/CodeField/zehao/lirui/place_toilet_paper_on_holder_dedup"
    "place_food|/home/ubuntu/Documents/CodeField/zehao/lirui/place_food_merged_dedup"
)

encoders=(convnext dinov2)

for dataset_entry in "${datasets[@]}"; do
    dataset_name="${dataset_entry%%|*}"
    dataset_path="${dataset_entry#*|}"
    for encoder in "${encoders[@]}"; do
        run_train "$dataset_name" "$dataset_path" "$encoder"
    done
done

