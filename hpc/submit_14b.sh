#!/usr/bin/env bash
# Main entry point for staging and submitting the separated 14B workflow.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "${SCRIPT_DIR}/cluster_common.sh"

usage() {
  cat <<'EOF'
Usage: hpc/submit_14b.sh {check-env|stage-model|extract|train|cv|pipeline}

Required persistent/data settings:
  PERSISTENT_ROOT     durable storage root for HF weights, caches, artifacts, results, logs
  DEV_DATA            development-only CSV (default: $PROJECT_ROOT/data/climate_dev.csv)
  CONFIRM_DEV_ONLY=YES explicit confirmation that DEV_DATA has no blind-test rows/labels

Required extraction allocation settings:
  GPU_PARTITION GPU_REQUEST EXTRACT_CPUS EXTRACT_HOST_RAM EXTRACT_WALLTIME
  SLURM_ACCOUNT is optional when the cluster supplies a default account.
  MODEL_DTYPE=bf16 or fp16 (auto/fp32 are rejected for 14B)

Optional CPU allocation overrides:
  CPU_PARTITION CPU_CPUS CPU_HOST_RAM CPU_WALLTIME
  Unset values use your Slurm cluster's defaults.

Run `hpc/submit_14b.sh check-env` on the cluster before staging or submitting.
EOF
}

ACTION="${1:-help}"
case "${ACTION}" in help|-h|--help) usage; exit 0 ;; esac
if [[ "${ACTION}" == "pipeline" ]]; then unset EMBEDDING_CACHE; fi
cluster_paths
cluster_activate
setup_persistent_hf

export PROJECT_ROOT PERSISTENT_ROOT HF_HOME HUGGINGFACE_HUB_CACHE VLLM_WORKER_MULTIPROC_METHOD
EXPERIMENT_ID="${EXPERIMENT_ID:-E1}"
CODEBOOK_MODE="${CODEBOOK_MODE:-text_only}"
CACHE_ROOT="${CACHE_ROOT:-${PERSISTENT_ROOT}/cache/${EXPERIMENT_ID}}"
DEV_DATA="${DEV_DATA:-${PROJECT_ROOT}/data/climate_dev.csv}"
CONFIRM_DEV_ONLY="${CONFIRM_DEV_ONLY:-}"
CODEBOOK_PATH="${CODEBOOK_PATH:-${PROJECT_ROOT}/codebook/climate_codebook.txt}"
SHORT_INSTRUCTION_PATH="${SHORT_INSTRUCTION_PATH:-${PROJECT_ROOT}/codebook/climate_short_instruction.txt}"
export EXPERIMENT_ID CODEBOOK_MODE CACHE_ROOT DEV_DATA CONFIRM_DEV_ONLY CODEBOOK_PATH SHORT_INSTRUCTION_PATH
LOG_DIR="${PERSISTENT_ROOT}/logs"
mkdir -p "${LOG_DIR}"

require_vars() {
  local name
  for name in "$@"; do [[ -n "${!name:-}" ]] || { echo "Required setting is missing: ${name}" >&2; return 1; }; done
}

validate_output_arg() {
  local name="$1" category="$2" value
  value="${!name:-}"
  [[ -n "${value}" ]] || { echo "Set ${name} to a fresh persistent output directory." >&2; return 1; }
  assert_persistent_output_dir "${value}" "${category}"
}

validate_development_input() {
  DEV_DATA="${DEV_DATA:-${PROJECT_ROOT}/data/climate_dev.csv}"
  CONFIRM_DEV_ONLY="${CONFIRM_DEV_ONLY:-}"
  export DEV_DATA CONFIRM_DEV_ONLY
  validate_dev_csv
  local data_real
  data_real="$(cd "$(dirname "${DEV_DATA}")" && pwd -P)/$(basename "${DEV_DATA}")"
  case "${data_real}" in "${PROJECT_ROOT}/data/"*) ;; *)
    echo "Development CSV must be staged under ${PROJECT_ROOT}/data/: ${data_real}" >&2; return 1 ;;
  esac
}

submit_extract() {
  require_vars GPU_PARTITION GPU_REQUEST EXTRACT_CPUS EXTRACT_HOST_RAM EXTRACT_WALLTIME MODEL_DTYPE
  case "${MODEL_DTYPE}" in bf16|fp16) ;; *) echo "MODEL_DTYPE must be bf16 or fp16; no auto/FP32 fallback." >&2; return 1 ;; esac
  validate_development_input >&2
  export MODEL_DTYPE CODEBOOK_MODE="${CODEBOOK_MODE:-text_only}" EXPERIMENT_ID="${EXPERIMENT_ID:-E1}"
  export CODEBOOK_PATH="${CODEBOOK_PATH:-${PROJECT_ROOT}/codebook/climate_codebook.txt}"
  export SHORT_INSTRUCTION_PATH="${SHORT_INSTRUCTION_PATH:-${PROJECT_ROOT}/codebook/climate_short_instruction.txt}"
  [[ "${EXPERIMENT_ID}" != *"/"* && "${EXPERIMENT_ID}" != *".."* ]] || { echo "EXPERIMENT_ID must be a simple identifier." >&2; return 1; }
  export CACHE_ROOT="${CACHE_ROOT:-${PERSISTENT_ROOT}/cache/${EXPERIMENT_ID}}"
  mkdir -p "${LOG_DIR}"
  command -v sbatch >/dev/null 2>&1 || { echo "sbatch is unavailable." >&2; return 1; }
  local -a resource_args=()
  [[ -z "${SLURM_ACCOUNT:-}" ]] || resource_args+=(--account="${SLURM_ACCOUNT}")
  local id
  id="$(sbatch --parsable --partition="${GPU_PARTITION}" "${resource_args[@]}" \
    --gres="${GPU_REQUEST}" --cpus-per-task="${EXTRACT_CPUS}" --mem="${EXTRACT_HOST_RAM}" \
    --time="${EXTRACT_WALLTIME}" --output="${LOG_DIR}/extract-%j.out" \
    --error="${LOG_DIR}/extract-%j.err" --export=ALL \
    "${PROJECT_ROOT}/hpc/extract_embeddings_14b.sbatch")" || return $?
  [[ -n "${id}" ]] || { echo "sbatch returned an empty extraction job ID." >&2; return 1; }
  printf '%s\n' "${id%%;*}"
}

submit_train() {
  local dependency="${1:-}"
  local -a resource_args=()
  [[ -z "${SLURM_ACCOUNT:-}" ]] || resource_args+=(--account="${SLURM_ACCOUNT}")
  [[ -z "${CPU_PARTITION:-}" ]] || resource_args+=(--partition="${CPU_PARTITION}")
  [[ -z "${CPU_CPUS:-}" ]] || resource_args+=(--cpus-per-task="${CPU_CPUS}")
  [[ -z "${CPU_HOST_RAM:-}" ]] || resource_args+=(--mem="${CPU_HOST_RAM}")
  [[ -z "${CPU_WALLTIME:-}" ]] || resource_args+=(--time="${CPU_WALLTIME}")
  [[ -n "${EMBEDDING_CACHE:-}${CACHE_ROOT:-}" ]] || { echo "Set EMBEDDING_CACHE or CACHE_ROOT." >&2; return 1; }
  if [[ -z "${dependency}" ]]; then validate_cache_path; fi
  validate_output_arg ARTIFACT_DIR artifacts
  command -v sbatch >/dev/null 2>&1 || { echo "sbatch is unavailable." >&2; return 1; }
  local dependency_args=() id
  [[ -z "${dependency}" ]] || dependency_args=(--dependency="afterok:${dependency}")
  id="$(sbatch --parsable "${dependency_args[@]}" "${resource_args[@]}" \
    --output="${LOG_DIR}/classifier-%j.out" \
    --error="${LOG_DIR}/classifier-%j.err" --export=ALL \
    "${PROJECT_ROOT}/hpc/train_classifier.sbatch")" || return $?
  [[ -n "${id}" ]] || { echo "sbatch returned an empty classifier job ID." >&2; return 1; }
  printf '%s\n' "${id%%;*}"
}

submit_cv() {
  local dependency="${1:-}"
  local -a resource_args=()
  [[ -z "${SLURM_ACCOUNT:-}" ]] || resource_args+=(--account="${SLURM_ACCOUNT}")
  [[ -z "${CPU_PARTITION:-}" ]] || resource_args+=(--partition="${CPU_PARTITION}")
  [[ -z "${CPU_CPUS:-}" ]] || resource_args+=(--cpus-per-task="${CPU_CPUS}")
  [[ -z "${CPU_HOST_RAM:-}" ]] || resource_args+=(--mem="${CPU_HOST_RAM}")
  [[ -z "${CPU_WALLTIME:-}" ]] || resource_args+=(--time="${CPU_WALLTIME}")
  [[ -n "${EMBEDDING_CACHE:-}${CACHE_ROOT:-}" ]] || { echo "Set EMBEDDING_CACHE or CACHE_ROOT." >&2; return 1; }
  if [[ -z "${dependency}" ]]; then validate_cache_path; fi
  validate_output_arg CV_OUTPUT_DIR results
  command -v sbatch >/dev/null 2>&1 || { echo "sbatch is unavailable." >&2; return 1; }
  local dependency_args=() id
  [[ -z "${dependency}" ]] || dependency_args=(--dependency="afterok:${dependency}")
  id="$(sbatch --parsable "${dependency_args[@]}" "${resource_args[@]}" \
    --output="${LOG_DIR}/cv-%j.out" \
    --error="${LOG_DIR}/cv-%j.err" --export=ALL \
    "${PROJECT_ROOT}/hpc/cross_validate.sbatch")" || return $?
  [[ -n "${id}" ]] || { echo "sbatch returned an empty CV job ID." >&2; return 1; }
  printf '%s\n' "${id%%;*}"
}

case "${ACTION}" in
  check-env)
    log_job_context
    check_extraction_dependencies
    echo "Environment check only; no packages were installed."
    ;;
  stage-model)
    bash "${SCRIPT_DIR}/stage_model_cache.sh"
    ;;
  extract)
    job_id="$(submit_extract)" || exit $?
    echo "Submitted GPU embedding extraction job ${job_id}"
    ;;
  train)
    job_id="$(submit_train)" || exit $?
    echo "Submitted CPU classifier job ${job_id}"
    ;;
  cv)
    job_id="$(submit_cv)" || exit $?
    echo "Submitted CPU nested-CV job ${job_id}"
    ;;
  pipeline)
    extract_id="$(submit_extract)" || exit $?
    train_id="$(submit_train "${extract_id}")" || exit $?
    cv_id="$(submit_cv "${extract_id}")" || exit $?
    echo "Submitted extraction ${extract_id}, training ${train_id}, nested CV ${cv_id}"
    ;;
  *) usage >&2; exit 2 ;;
esac
