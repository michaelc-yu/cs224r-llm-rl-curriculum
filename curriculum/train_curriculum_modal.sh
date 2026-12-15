#!/bin/bash

# Curriculum RLOO runs on Modal (detached, one H100 per run, runs in parallel).
# Every setting except prompt selection matches the baseline run
# rloo_from_sft_lr1e-5_bs128_gs8_kl0.001_ent0.001_v2 (from my SFT, lr 1e-5 constant,
# bs 128, group 8, KL 0.001, entropy 0.001, temperature 1.0, no grad clipping, 100 steps).
#
# Required before running:
#   export WANDB_API_KEY=...
#   export HF_TOKEN=...
# Usage (from default_proj/):
#   bash curriculum/train_curriculum_modal.sh                       # adaptive + fixed
#   CURRICULUM_MODES="adaptive" bash curriculum/train_curriculum_modal.sh
#   NUM_TRAINING_STEPS=3 SAVE_EVERY_N_STEPS=-1 CURRICULUM_MODES="adaptive" \
#       RUN_SUFFIX=_smoke bash curriculum/train_curriculum_modal.sh  # smoke test
#   SEED=1 CURRICULUM_MODES="none adaptive" bash curriculum/train_curriculum_modal.sh
#       # second seed: baseline (mode none = shuffled DataLoader) + adaptive, names end in _seed1.
#       # SEED seeds the prompt order, vLLM sampling and the curriculum sampler; the
#       # original runs were unseeded (curriculum seed 0), so any SEED >= 1 is a new seed.
# Logs: logs/<run name>.modal.log

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

export MODEL_NAME="${MODEL_NAME:-/vol/checkpoints/sft_model/sft_default_project_0128/lr_5e-5_epochs_6/model}"
export DATASET_NAME="${DATASET_NAME:-asingh15/countdown_tasks_3to4}"
export WANDB_PROJECT="${WANDB_PROJECT:-rloo_default_project_0128}"
export NUM_TRAINING_STEPS="${NUM_TRAINING_STEPS:-100}"
export SAVE_EVERY_N_STEPS="${SAVE_EVERY_N_STEPS:-10}"
export BATCH_SIZE=128 GROUP_SIZE=8 GRADIENT_ACCUMULATION_STEPS=128
export KL_DIVERGENCE_COEFFICIENT=0.001 ENTROPY_COEFFICIENT=0.001
export LRS=1e-5
export MODAL_DETACH=1

read -r -a modes <<< "${CURRICULUM_MODES:-adaptive fixed}"
suffix="${RUN_SUFFIX:-}"
if [[ -n "${SEED:-}" ]]; then
    suffix="_seed${SEED}${suffix}"
    export SEED CURRICULUM_SEED="$SEED"
fi

mkdir -p "$PROJECT_ROOT/logs"
for mode in "${modes[@]}"; do
    prefix="rloo_curriculum_${mode}"
    [[ "$mode" == "none" ]] && prefix="rloo_baseline"
    name="${prefix}_lr${LRS}_bs${BATCH_SIZE}_gs${GROUP_SIZE}_kl${KL_DIVERGENCE_COEFFICIENT}_ent${ENTROPY_COEFFICIENT}_steps${NUM_TRAINING_STEPS}${suffix}"
    log="$PROJECT_ROOT/logs/${name}.modal.log"
    echo "Launching curriculum=$mode -> W&B run $name (log: $log)"
    CURRICULUM="$mode" WANDB_NAME="$name" bash "$PROJECT_ROOT/rloo_trainer/train_rloo_modal.sh" 0 > "$log" 2>&1 &
done
echo "Launched in the background (modal run --detach): the runs keep going on Modal even if"
echo "this terminal closes. Follow them in W&B project $WANDB_PROJECT or in the logs above."
