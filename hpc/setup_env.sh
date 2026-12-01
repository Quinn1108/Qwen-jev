#!/usr/bin/env bash
# Verify the user's existing conda environment; intentionally installs nothing.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "${SCRIPT_DIR}/cluster_common.sh"
cluster_paths
cluster_activate
setup_persistent_hf
log_job_context
check_extraction_dependencies
echo "Existing environment is import-ready. No packages were installed."
echo "HF_HOME=${HF_HOME}"
