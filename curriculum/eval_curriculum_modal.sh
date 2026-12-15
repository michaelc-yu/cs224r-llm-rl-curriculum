#!/bin/bash
# Evaluate the final (step 99) checkpoints of the curriculum RLOO runs on Modal,
# with the same settings as the baseline evals in evaluation/eval_results/
# (asingh15/countdown_tasks_3to4 test, 16 responses/prompt, temp 0.6, top_p 0.95,
# top_k 20, max_tokens 1024).
#
# Required before running:
#   export HF_TOKEN=...
# Usage:
#   bash curriculum/eval_curriculum_modal.sh            # adaptive + fixed
#   EVAL_MODES="adaptive" bash curriculum/eval_curriculum_modal.sh
#   CHECKPOINT=epoch_0_step_50 bash curriculum/eval_curriculum_modal.sh
#   SEED=1 EVAL_MODES="none adaptive" bash curriculum/eval_curriculum_modal.sh   # second-seed runs
#   OUTPUT_SUFFIX=_rerun bash curriculum/eval_curriculum_modal.sh   # appended to the result name only
#
# Results are written to the Modal volume at /vol/evaluation/eval_results/<name>.json.
# Download them into evaluation/eval_results/ afterwards, e.g.:
#   modal volume get default-proj-training evaluation/eval_results/<name>.json evaluation/eval_results/

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

export MODAL_GPU="${MODAL_GPU:-H100!}"
export MODAL_VOLUME_NAME="${MODAL_VOLUME_NAME:-default-proj-training}"
export MODAL_TIMEOUT_SECONDS="${MODAL_TIMEOUT_SECONDS:-86400}"
export MODAL_STARTUP_TIMEOUT_SECONDS="${MODAL_STARTUP_TIMEOUT_SECONDS:-1800}"
# Spawned + detached: the eval keeps running if this laptop sleeps (see modal_train.py main()).
export MODAL_DETACH=1

EVAL_MODES="${EVAL_MODES:-adaptive fixed}"
CHECKPOINT="${CHECKPOINT:-latest_checkpoint}"   # latest_checkpoint == step 99
CKPT_ROOT=/vol/checkpoints/rloo_checkpoints/rloo_default_project_0128
RUN_TAG=lr1e-5_bs128_gs8_kl0.001_ent0.001_steps100
seed_tag=""
[[ -n "${SEED:-}" ]] && seed_tag="_seed${SEED}"

if [[ "$CHECKPOINT" == "latest_checkpoint" ]]; then
    step_tag=step99
else
    step_tag="${CHECKPOINT#epoch_0_}"            # epoch_0_step_50 -> step_50
    step_tag="${step_tag/_/}"                    # step_50 -> step50
fi

mkdir -p "$PROJECT_ROOT/logs"

for mode in $EVAL_MODES; do
    prefix="rloo_curriculum_${mode}"
    [[ "$mode" == "none" ]] && prefix="rloo_baseline"
    model_path="$CKPT_ROOT/${prefix}_${RUN_TAG}${seed_tag}/$CHECKPOINT/model"
    output_name="${prefix}${seed_tag}_${step_tag}${OUTPUT_SUFFIX:-}"
    log_file="$PROJECT_ROOT/logs/eval_${output_name}.modal.log"

    command=(
        modal run --detach "$PROJECT_ROOT/modal_train.py"
        eval
        --model_path "$model_path"
        --eval_dataset "${EVAL_DATASET:-asingh15/countdown_tasks_3to4}"
        --output_dir "${OUTPUT_DIR:-/vol/evaluation/eval_results}"
        --output_name "$output_name"
        --max_model_len 2048
        --gpu_memory_utilization 0.9
        --max_num_batched_tokens 4096
        --enable_chunked_prefill True
        --temperature 0.6
        --top_p 0.95
        --top_k 20
        --min_p 0.0
        --max_tokens 1024
        --max_num_seqs 16
        --num_responses 16
    )

    printf 'Running command: '
    printf '%q ' "${command[@]}"
    printf '\n'
    echo "Logging to $log_file"
    "${command[@]}" > "$log_file" 2>&1 &
done

echo "Evals launched; they continue on Modal even if this terminal exits."
