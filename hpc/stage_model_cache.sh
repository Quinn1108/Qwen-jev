#!/usr/bin/env bash
# Stage the checkpoint into persistent HF cache from a network-enabled node.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "${SCRIPT_DIR}/cluster_common.sh"
cluster_paths
cluster_activate
setup_persistent_hf
check_extraction_dependencies
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-14B-Instruct}"
MODEL_REVISION="${MODEL_REVISION:-main}"
MODEL_ID="${MODEL_ID}" MODEL_REVISION="${MODEL_REVISION}" "${PYTHON_BIN}" -c '
import os
from huggingface_hub import snapshot_download
path = snapshot_download(repo_id=os.environ["MODEL_ID"], revision=os.environ["MODEL_REVISION"])
print(f"Persistent model snapshot staged at {path}")
'
