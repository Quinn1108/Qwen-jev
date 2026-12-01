#!/usr/bin/env bash
# CPU-only nested development CV; it never loads the Qwen backbone.
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${HOME}/tweet_labeling}"
source "${PROJECT_ROOT}/hpc/cluster_common.sh"
cluster_paths
cluster_activate
setup_job_scratch
log_job_context
validate_cache_path

: "${CV_OUTPUT_DIR:?Set CV_OUTPUT_DIR under PERSISTENT_ROOT/results to a fresh run directory}"
assert_persistent_output_dir "${CV_OUTPUT_DIR}" results
mkdir -p "${PERSISTENT_ROOT}/logs"
LOG_FILE="${PERSISTENT_ROOT}/logs/cv-${SLURM_JOB_ID}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

export PROJECT_ROOT PYTHON_BIN
cd "${PROJECT_ROOT}"
bash "${PROJECT_ROOT}/hpc/run_experiments.sh"
