#!/bin/bash
# Evaluate models on the 500-problem held-out set (evaluation/heldout500.json, drawn from
# the train split by evaluation/make_heldout_set.py), including RLOO checkpoints every 10
# steps for accuracy-over-training curves. No training: only existing checkpoints.
#
# Same sampling settings as the 50-problem evals (16 responses, temperature 0.6, top_p
# 0.95, top_k 20, max_tokens 1024); only vLLM's concurrency is raised (max_num_seqs 128),
# which changes speed, not the sampling distribution. Files keep scores and response
# token counts only (--drop_responses), about 0.3 MB each instead of 18 MB.
#
# One container per group below, run in parallel; each evaluates its models one after
# another. Results already on the volume are skipped, so re-running this script resumes
# a cancelled batch. Missing checkpoints are skipped with a warning in the log.
#
# Required before running:
#   export HF_TOKEN=...
# Usage (from default_proj/):
#   bash evaluation/eval_heldout_modal.sh                    # all groups
#   EVAL_GROUPS="adaptive fixed" bash evaluation/eval_heldout_modal.sh
#   DRY_RUN=1 bash evaluation/eval_heldout_modal.sh          # print the commands only
# Groups: reference (SFT, IPO, provided SFT), baseline1, baseline2, adaptive, fixed
# Logs: logs/eval_heldout500_<group>.modal.log
# Afterwards, download the results:
#   modal volume get default-proj-training evaluation/eval_results_heldout500 evaluation/

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

export MODAL_GPU="${MODAL_GPU:-H100!}"
export MODAL_VOLUME_NAME="${MODAL_VOLUME_NAME:-default-proj-training}"
export MODAL_TIMEOUT_SECONDS="${MODAL_TIMEOUT_SECONDS:-86400}"
export MODAL_STARTUP_TIMEOUT_SECONDS="${MODAL_STARTUP_TIMEOUT_SECONDS:-1800}"
export MODAL_DETACH=1   # spawned: keeps running if this laptop sleeps (see modal_train.py main())

RLOO_ROOT=/vol/checkpoints/rloo_checkpoints/rloo_default_project_0128
RUN_TAG=lr1e-5_bs128_gs8_kl0.001_ent0.001_steps100
STEPS=(0 10 20 30 40 50 60 70 80 90)

common_args=(
    --eval_dataset asingh15/countdown_tasks_3to4
    --split train
    --indices_file evaluation/heldout500.json
    --drop_responses
    --output_dir /vol/evaluation/eval_results_heldout500
    --max_model_len 2048
    --gpu_memory_utilization 0.9
    --max_num_batched_tokens 8192
    --enable_chunked_prefill True
    --temperature 0.6
    --top_p 0.95
    --top_k 20
    --min_p 0.0
    --max_tokens 1024
    --max_num_seqs 128
    --num_responses 16
)

# Jobs for one RLOO run: final checkpoint first, then every saved step.
# Result names match evaluation/eval_results/ (step99 = final), with 99 -> N for step N.
# Checkpoint epoch_0_step_N is saved after update N, i.e. after N+1 updates.
rloo_jobs() {   # $1 run dir, $2 name before the step, $3 name after the step
    local dir="$RLOO_ROOT/$1"
    echo "--job $dir/latest_checkpoint/model ${2}step99${3}"
    for s in "${STEPS[@]}"; do
        echo "--job $dir/epoch_0_step_${s}/model ${2}step${s}${3}"
    done
}

jobs_for_group() {
    case "$1" in
        reference)
            echo "--job /vol/checkpoints/sft_model/sft_default_project_0128/lr_5e-5_epochs_6/model sft_mine_lr5e-5_ep6"
            echo "--job /vol/checkpoints/dpo_checkpoints/dpo_default_project_0128/lossipo_lr5e-6_beta0.1_ep1/model ipo_lr5e-6_beta0.1_ep1"
            echo "--job asingh15/qwen-sft-countdown-defaultproj sft_reference"
            ;;
        baseline1) rloo_jobs "rloo_from_sft_lr1e-5_bs128_gs8_kl0.001_ent0.001_v2" "rloo_from_sft_lr1e-5_" "" ;;
        baseline2) rloo_jobs "rloo_baseline_${RUN_TAG}_seed1" "rloo_baseline_seed1_" "" ;;
        # The curriculum checkpoints on the volume are from the second ("rerun") runs.
        adaptive)  rloo_jobs "rloo_curriculum_adaptive_${RUN_TAG}" "rloo_curriculum_adaptive_" "_rerun" ;;
        fixed)     rloo_jobs "rloo_curriculum_fixed_${RUN_TAG}" "rloo_curriculum_fixed_" "_rerun" ;;
        *) echo "unknown group $1" >&2; exit 1 ;;
    esac
}

mkdir -p "$PROJECT_ROOT/logs"
for group in ${EVAL_GROUPS:-reference baseline1 baseline2 adaptive fixed}; do
    # shellcheck disable=SC2207
    job_args=($(jobs_for_group "$group"))
    log_file="$PROJECT_ROOT/logs/eval_heldout500_${group}.modal.log"
    command=(modal run --detach "$PROJECT_ROOT/modal_train.py" eval_many "${common_args[@]}" "${job_args[@]}")
    echo "Launching group '$group' ($(( ${#job_args[@]} / 3 )) models), log: $log_file"
    if [[ -n "${DRY_RUN:-}" ]]; then printf '%q ' "${command[@]}"; echo; continue; fi
    "${command[@]}" > "$log_file" 2>&1 &
    sleep 5   # stagger the image builds
done
echo "Launched. The evals continue on Modal even if this terminal exits."
