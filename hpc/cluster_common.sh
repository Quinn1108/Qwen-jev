#!/usr/bin/env bash
# Shared cluster setup, validation, diagnostics, and safe per-job scratch cleanup.

cluster_activate() {
  if ! type module >/dev/null 2>&1; then
    if [[ -n "${MODULE_INIT:-}" && -r "${MODULE_INIT}" ]]; then source "${MODULE_INIT}"; fi
  fi
  if ! type module >/dev/null 2>&1; then
    echo "Environment Modules command is unavailable; run this on the configured HPC login/compute node." >&2
    return 1
  fi
  module load conda/2023.09
  if ! type conda >/dev/null 2>&1; then
    echo "conda is unavailable after loading conda/2023.09." >&2
    return 1
  fi
  conda activate qwen_code
  export VLLM_WORKER_MULTIPROC_METHOD=spawn
  export PYTHON_BIN="$(command -v python)"
  if [[ -z "${PYTHON_BIN}" ]]; then echo "python not found in qwen_code." >&2; return 1; fi
}

cluster_paths() {
  PROJECT_ROOT="${PROJECT_ROOT:-${HOME}/tweet_labeling}"
  PROJECT_ROOT="$(cd "${PROJECT_ROOT}" && pwd -P)"
  PERSISTENT_ROOT="${PERSISTENT_ROOT:?Set PERSISTENT_ROOT to durable project storage}"
  mkdir -p "${PERSISTENT_ROOT}"
  PERSISTENT_ROOT="$(cd "${PERSISTENT_ROOT}" && pwd -P)"
  export PROJECT_ROOT PERSISTENT_ROOT
  if [[ ! -d "${PROJECT_ROOT}/hpc" ]]; then
    echo "PROJECT_ROOT is not a Climate-JEV checkout: ${PROJECT_ROOT}" >&2
    return 1
  fi
  if [[ "${PERSISTENT_ROOT}" == /scratch/*/job_* ]]; then
    echo "PERSISTENT_ROOT must not be job scratch: ${PERSISTENT_ROOT}" >&2
    return 1
  fi
}

setup_job_scratch() {
  : "${SLURM_JOB_ID:?This script must run inside a Slurm job}"
  : "${USER:?USER is required for the scratch path}"
  SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/${USER}}"
  mkdir -p "${SCRATCH_ROOT}"
  SCRATCH_ROOT="$(cd "${SCRATCH_ROOT}" && pwd -P)"
  JOB_SCRATCH_DIR="${SCRATCH_ROOT}/job_${SLURM_JOB_ID}"
  if [[ -e "${JOB_SCRATCH_DIR}" || -L "${JOB_SCRATCH_DIR}" ]]; then
    echo "Refusing to reuse existing job scratch: ${JOB_SCRATCH_DIR}" >&2
    return 1
  fi
  mkdir -m 700 "${JOB_SCRATCH_DIR}"
  JOB_SCRATCH_DIR="$(cd "${JOB_SCRATCH_DIR}" && pwd -P)"
  export JOB_SCRATCH_DIR
  export TMPDIR="${JOB_SCRATCH_DIR}/tmp" TEMP="${JOB_SCRATCH_DIR}/tmp" TMP="${JOB_SCRATCH_DIR}/tmp"
  export XDG_CACHE_HOME="${JOB_SCRATCH_DIR}/xdg-cache"
  mkdir -p "${TMPDIR}" "${XDG_CACHE_HOME}"
  trap cleanup_job_scratch EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  echo "Temporary job scratch: ${JOB_SCRATCH_DIR}"
}

cleanup_job_scratch() {
  local expected parent actual
  [[ -n "${JOB_SCRATCH_DIR:-}" && -n "${SCRATCH_ROOT:-}" && -n "${SLURM_JOB_ID:-}" ]] || return 0
  expected="${SCRATCH_ROOT}/job_${SLURM_JOB_ID}"
  parent="$(dirname "${JOB_SCRATCH_DIR}")"
  actual="$(basename "${JOB_SCRATCH_DIR}")"
  if [[ "${JOB_SCRATCH_DIR}" == "${expected}" && "${parent}" == "${SCRATCH_ROOT}" && "${actual}" == "job_${SLURM_JOB_ID}" && -d "${JOB_SCRATCH_DIR}" && ! -L "${JOB_SCRATCH_DIR}" ]]; then
    echo "Removing temporary scratch for job ${SLURM_JOB_ID}: ${JOB_SCRATCH_DIR}"
    rm -rf -- "${JOB_SCRATCH_DIR}"
  else
    echo "Refusing unsafe scratch cleanup: ${JOB_SCRATCH_DIR}" >&2
  fi
}

setup_persistent_hf() {
  export HF_HOME="${HF_HOME:-${PERSISTENT_ROOT}/huggingface}"
  export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
  case "${HF_HOME}" in "${PERSISTENT_ROOT}"/*) ;; *) echo "HF_HOME must be under PERSISTENT_ROOT: ${HF_HOME}" >&2; return 1 ;; esac
  case "${HUGGINGFACE_HUB_CACHE}" in "${HF_HOME}"/*) ;; *) echo "HUGGINGFACE_HUB_CACHE must be under HF_HOME: ${HUGGINGFACE_HUB_CACHE}" >&2; return 1 ;; esac
  mkdir -p "${HF_HOME}" "${HUGGINGFACE_HUB_CACHE}"
  local hf_real
  hf_real="$(cd "${HF_HOME}" && pwd -P)"
  case "${hf_real}" in "${PERSISTENT_ROOT}"/*) ;; *) echo "HF_HOME must be inside PERSISTENT_ROOT: ${hf_real}" >&2; return 1 ;; esac
}

validate_dev_csv() {
  : "${DEV_DATA:?Set DEV_DATA to a development-only CSV}"
  [[ "${CONFIRM_DEV_ONLY:-}" == YES ]] || {
    echo "Set CONFIRM_DEV_ONLY=YES only after verifying DEV_DATA excludes blind-test examples and labels." >&2
    return 1
  }
  [[ -f "${DEV_DATA}" && -r "${DEV_DATA}" ]] || { echo "Cannot read DEV_DATA: ${DEV_DATA}" >&2; return 1; }
  local project_real data_real
  project_real="$(cd "${PROJECT_ROOT}" && pwd -P)"
  data_real="$(cd "$(dirname "${DEV_DATA}")" && pwd -P)/$(basename "${DEV_DATA}")"
  case "${data_real}" in "${project_real}/data/"*) ;; *)
    echo "DEV_DATA must be staged under ${project_real}/data; test data must remain external: ${data_real}" >&2
    return 1 ;;
  esac
  "${PYTHON_BIN}" -c 'import csv,sys; p=sys.argv[1]; f=open(p,newline="",encoding="utf-8-sig"); r=csv.DictReader(f); rows=list(r); fields=set(r.fieldnames or []); assert {"text","label"} <= fields, "CSV must contain text,label"; assert rows, "CSV has no data rows"; texts=[(x.get("text") or "").strip() for x in rows]; assert all(texts), "CSV has missing/empty text"; assert all((x.get("label") or "").strip() in {"climate","non-climate"} for x in rows), "Development CSV must contain only climate/non-climate labels"; assert len(set(texts)) == len(texts), "CSV contains duplicate post texts"; print(f"Validated development-only CSV: {len(rows)} rows; fields={len(fields)}")' "${DEV_DATA}"
}

check_extraction_dependencies() {
  "${PYTHON_BIN}" -c 'import torch, transformers, accelerate, tokenizers, pandas, sklearn, numpy, huggingface_hub; print("torch",torch.__version__,"CUDA",torch.cuda.is_available(),"torch CUDA",torch.version.cuda); print("transformers",transformers.__version__,"accelerate",accelerate.__version__,"tokenizers",tokenizers.__version__); print("pandas",pandas.__version__,"scikit-learn",sklearn.__version__,"numpy",numpy.__version__,"huggingface_hub",huggingface_hub.__version__)'
}

check_gpu_dtype() {
  local dtype="${MODEL_DTYPE:-}"
  case "${dtype}" in bf16|fp16) ;; *) echo "Set MODEL_DTYPE=bf16 or fp16 explicitly; auto/fp32 are disallowed for 14B HPC extraction." >&2; return 1 ;; esac
  command -v nvidia-smi >/dev/null 2>&1 || { echo "nvidia-smi is unavailable in the allocated GPU job." >&2; return 1; }
  nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
  "${PYTHON_BIN}" -c 'import torch,sys; assert torch.cuda.is_available(), "No CUDA device visible"; print("visible CUDA devices:",torch.cuda.device_count()); [print(i,torch.cuda.get_device_name(i),"memory GiB",round(torch.cuda.get_device_properties(i).total_memory/1024**3,2),"BF16 supported",torch.cuda.is_bf16_supported()) for i in range(torch.cuda.device_count())]; dtype=sys.argv[1]; assert dtype != "bf16" or torch.cuda.is_bf16_supported(), "BF16 requested but unsupported; choose fp16 explicitly"' "${dtype}"
}

validate_cache_path() {
  if [[ -z "${EMBEDDING_CACHE:-}" ]]; then
    : "${CACHE_ROOT:?Set EMBEDDING_CACHE or CACHE_ROOT for a uniquely scoped extraction run}"
    local cache_base="${CACHE_ROOT}/qwen2.5-14b"
    local -a candidates=()
    if [[ -d "${cache_base}" ]]; then
      mapfile -d '' candidates < <(find "${cache_base}" -type f -name features.pt -print0)
    fi
    if ((${#candidates[@]} != 1)); then
      echo "Expected exactly one completed features.pt under ${cache_base}; found ${#candidates[@]}. Set EMBEDDING_CACHE explicitly." >&2
      return 1
    fi
    EMBEDDING_CACHE="${candidates[0]}"
    export EMBEDDING_CACHE
  fi
  : "${EMBEDDING_CACHE:?Set EMBEDDING_CACHE to the completed persistent features.pt cache}"
  [[ -f "${EMBEDDING_CACHE}" ]] || { echo "Feature cache not found: ${EMBEDDING_CACHE}" >&2; return 1; }
  case "$(cd "$(dirname "${EMBEDDING_CACHE}")" && pwd -P)/$(basename "${EMBEDDING_CACHE}")" in
    "${PERSISTENT_ROOT}"/*) ;;
    *) echo "EMBEDDING_CACHE must be under PERSISTENT_ROOT (never job scratch): ${EMBEDDING_CACHE}" >&2; return 1 ;;
  esac
}

assert_persistent_output_dir() {
  local candidate="$1" category="$2" base resolved_parent
  base="${PERSISTENT_ROOT}/${category}"
  mkdir -p "${base}"
  base="$(cd "${base}" && pwd -P)"
  case "${candidate}" in "${base}"/*) ;; *) echo "Output must be under ${base}: ${candidate}" >&2; return 1 ;; esac
  mkdir -p "$(dirname "${candidate}")"
  resolved_parent="$(cd "$(dirname "${candidate}")" && pwd -P)"
  candidate="${resolved_parent}/$(basename "${candidate}")"
  case "${candidate}" in "${base}"/*) ;; *) echo "Output must be under ${base}: ${candidate}" >&2; return 1 ;; esac
  if [[ -e "${candidate}" ]]; then
    [[ -d "${candidate}" ]] || { echo "Output path exists and is not a directory: ${candidate}" >&2; return 1; }
    [[ -z "$(find "${candidate}" -mindepth 1 -maxdepth 1 -print -quit)" ]] || {
      echo "Refusing to submit into nonempty ${category} output directory: ${candidate}" >&2
      return 1
    }
  fi
}

log_job_context() {
  echo "Project: ${PROJECT_ROOT}"
  echo "Persistent storage: ${PERSISTENT_ROOT}"
  echo "Job: ${SLURM_JOB_ID:-login} on ${SLURM_JOB_NODELIST:-$(hostname)}"
  echo "Python: ${PYTHON_BIN}"
  echo "VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD}"
  command -v free >/dev/null 2>&1 && free -h || true
  env | sort | grep -E '^(SLURM_(JOB_ID|JOB_NODELIST|JOB_PARTITION|CPUS_PER_TASK|MEM_PER_NODE)|CUDA_VISIBLE_DEVICES|TMPDIR|HF_HOME|PERSISTENT_ROOT)=' || true
}
