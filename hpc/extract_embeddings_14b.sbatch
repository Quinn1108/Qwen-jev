#!/usr/bin/env bash
# GPU stage A. All durable model/cache data goes to PERSISTENT_ROOT.
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${HOME}/tweet_labeling}"
source "${PROJECT_ROOT}/hpc/cluster_common.sh"
cluster_paths
cluster_activate
setup_job_scratch
setup_persistent_hf
log_job_context
check_extraction_dependencies
check_gpu_dtype

DEV_DATA="${DEV_DATA:-${PROJECT_ROOT}/data/climate_dev.csv}"
validate_dev_csv
MODEL_DTYPE="${MODEL_DTYPE:?Set MODEL_DTYPE explicitly to bf16 or fp16; auto/fp32 are prohibited}"
CACHE_ROOT="${CACHE_ROOT:-${PERSISTENT_ROOT}/cache/${EXPERIMENT_ID:-E1}}"
case "${CACHE_ROOT}" in "${PERSISTENT_ROOT}"/cache/*) ;; *) echo "CACHE_ROOT must be under ${PERSISTENT_ROOT}/cache" >&2; exit 1 ;; esac
mkdir -p "${CACHE_ROOT}" "${PERSISTENT_ROOT}/logs"
case "$(cd "${CACHE_ROOT}" && pwd -P)" in
  "${PERSISTENT_ROOT}"/*) ;;
  *) echo "CACHE_ROOT must be inside persistent storage: ${CACHE_ROOT}" >&2; exit 1 ;;
esac
LOG_FILE="${PERSISTENT_ROOT}/logs/extract-${SLURM_JOB_ID}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

CODEBOOK_MODE="${CODEBOOK_MODE:-text_only}"
CODEBOOK_PATH="${CODEBOOK_PATH:-${PROJECT_ROOT}/codebook/climate_codebook.txt}"
SHORT_INSTRUCTION_PATH="${SHORT_INSTRUCTION_PATH:-${PROJECT_ROOT}/codebook/climate_short_instruction.txt}"
read -r -a SEMANTIC_GROUPS <<< "${METADATA_GROUPS:-}"
ARGS=(--data "${DEV_DATA}" --cache-root "${CACHE_ROOT}"
  --backbone 14b --device cuda --dtype "${MODEL_DTYPE}"
  --batch-size "${EXTRACT_BATCH_SIZE:-1}" --max-length "${MAX_LENGTH:-192}"
  --pooling "${POOLING:-last_non_padding_token}" --binary-only --resume
  --codebook-mode "${CODEBOOK_MODE}" --local-files-only)
if [[ "${CODEBOOK_MODE}" == "full_codebook" ]]; then
  [[ -r "${CODEBOOK_PATH}" ]] || { echo "Codebook is not readable: ${CODEBOOK_PATH}" >&2; exit 1; }
  ARGS+=(--codebook "${CODEBOOK_PATH}")
elif [[ "${CODEBOOK_MODE}" == "short_task" ]]; then
  [[ -r "${SHORT_INSTRUCTION_PATH}" ]] || { echo "Short instruction is not readable: ${SHORT_INSTRUCTION_PATH}" >&2; exit 1; }
  ARGS+=(--short-instruction-file "${SHORT_INSTRUCTION_PATH}")
elif [[ "${CODEBOOK_MODE}" != "text_only" ]]; then
  echo "Unsupported CODEBOOK_MODE: ${CODEBOOK_MODE}" >&2; exit 1
fi
if ((${#SEMANTIC_GROUPS[@]})); then ARGS+=(--metadata-groups "${SEMANTIC_GROUPS[@]}"); fi
echo "Extraction settings: backbone=14b dtype=${MODEL_DTYPE} codebook=${CODEBOOK_MODE} max_length=${MAX_LENGTH:-192} batch=${EXTRACT_BATCH_SIZE:-1}"
"${PYTHON_BIN}" -u "${PROJECT_ROOT}/extract_embeddings.py" "${ARGS[@]}"
