#!/usr/bin/env bash
# CPU stage B. Embeddings and classifier artifacts stay on persistent storage.
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${HOME}/tweet_labeling}"
source "${PROJECT_ROOT}/hpc/cluster_common.sh"
cluster_paths
cluster_activate
setup_job_scratch
log_job_context
validate_cache_path

: "${ARTIFACT_DIR:?Set ARTIFACT_DIR under PERSISTENT_ROOT/artifacts to a fresh run directory}"
assert_persistent_output_dir "${ARTIFACT_DIR}" artifacts
mkdir -p "${PERSISTENT_ROOT}/logs"
LOG_FILE="${PERSISTENT_ROOT}/logs/classifier-${SLURM_JOB_ID}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

read -r -a NUMERIC_ARGS <<< "${NUMERIC_FEATURES:-}"
read -r -a CATEGORICAL_ARGS <<< "${CATEGORICAL_FEATURES:-}"
ARGS=(--cache "${EMBEDDING_CACHE}" --output-dir "${ARTIFACT_DIR}"
  --classifier "${CLASSIFIER:-both}" --binary-only --seed "${SEED:-0}"
  --epochs "${EPOCHS:-100}" --lr "${LEARNING_RATE:-0.01}"
  --batch-size "${BATCH_SIZE:-32}" --weight-decay "${WEIGHT_DECAY:-0.001}"
  --patience "${PATIENCE:-15}")
if ((${#NUMERIC_ARGS[@]})); then ARGS+=(--numeric-features "${NUMERIC_ARGS[@]}"); fi
if ((${#CATEGORICAL_ARGS[@]})); then ARGS+=(--categorical-features "${CATEGORICAL_ARGS[@]}"); fi
"${PYTHON_BIN}" -u "${PROJECT_ROOT}/train_cached.py" "${ARGS[@]}"
