#!/usr/bin/env bash
set -euo pipefail
: "${EMBEDDING_CACHE:?Set EMBEDDING_CACHE to a completed development-only feature cache}"
: "${CV_OUTPUT_DIR:?Set CV_OUTPUT_DIR to a fresh results directory for this run}"
ROOT_DIR="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-${ROOT_DIR}/.venv/bin/python}"
cd "${ROOT_DIR}"
read -r -a NUMERIC_ARGS <<< "${NUMERIC_FEATURES:-}"
read -r -a CATEGORICAL_ARGS <<< "${CATEGORICAL_FEATURES:-}"
read -r -a SEMANTIC_GROUPS <<< "${METADATA_GROUPS:-}"
ARGS=(nested_cv.py --cache "${EMBEDDING_CACHE}" --binary-only \
  --outer-folds "${OUTER_FOLDS:-5}" --inner-folds "${INNER_FOLDS:-3}" \
  --seed "${SEED:-0}" --output-dir "${CV_OUTPUT_DIR}" \
  --experiment-id "${EXPERIMENT_ID:-E1}")
if [[ "${GROUP_BY_ACCOUNT:-true}" == "false" ]]; then ARGS+=(--no-group-by-account); fi
if ((${#NUMERIC_ARGS[@]})); then ARGS+=(--numeric-features "${NUMERIC_ARGS[@]}"); fi
if ((${#CATEGORICAL_ARGS[@]})); then ARGS+=(--categorical-features "${CATEGORICAL_ARGS[@]}"); fi
if ((${#SEMANTIC_GROUPS[@]})); then ARGS+=(--metadata-groups "${SEMANTIC_GROUPS[@]}"); fi
"${PYTHON_BIN}" "${ARGS[@]}"
