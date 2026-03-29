#!/usr/bin/env bash
#
# Validate the Seraph runtime before submitting sbatch jobs.
# Usage:
#   bash scripts/seraph_preflight.sh
#   SERAPH_USER=zoo CONDA_ENV=catboost_prediction bash scripts/seraph_preflight.sh

set -euo pipefail

SERAPH_USER="${SERAPH_USER:-$USER}"
PROJECT_DIR="${PROJECT_DIR:-/data/${SERAPH_USER}/capstone/catboost_prediction}"
CONDA_ROOT="${CONDA_ROOT:-/data/${SERAPH_USER}/anaconda3}"
CONDA_ENV="${CONDA_ENV:-catboost_prediction}"
PERSISTENT_RAW_DIR="${PERSISTENT_RAW_DIR:-/data/${SERAPH_USER}/capstone/borg_raw}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/${SERAPH_USER}/capstone/outputs}"
LOCAL_ROOT="${LOCAL_ROOT:-/local_datasets/${SERAPH_USER}}"

echo "== Seraph preflight =="
echo "Project dir  : ${PROJECT_DIR}"
echo "Conda root   : ${CONDA_ROOT}"
echo "Conda env    : ${CONDA_ENV}"
echo "Raw dir      : ${PERSISTENT_RAW_DIR}"
echo "Output root  : ${OUTPUT_ROOT}"
echo "Local root   : ${LOCAL_ROOT}"

test -d "${PROJECT_DIR}"
test -f "${PROJECT_DIR}/run_pipeline.py"
test -f "${PROJECT_DIR}/requirements.txt"
test -f "${CONDA_ROOT}/etc/profile.d/conda.sh"

source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"

echo "Python       : $(which python)"
python --version

python -c "import catboost, polars, numpy, sklearn, matplotlib; print('python_deps_ok')"

mkdir -p "${OUTPUT_ROOT}/logs"

if [[ -d "${PERSISTENT_RAW_DIR}" ]]; then
    echo "Raw files    : $(find "${PERSISTENT_RAW_DIR}" -type f | wc -l | tr -d ' ')"
else
    echo "Raw files    : 0"
fi

echo "Preflight passed."
