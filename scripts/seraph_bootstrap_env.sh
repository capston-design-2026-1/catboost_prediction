#!/usr/bin/env bash
#
# Bootstrap a conda environment on Seraph under /data/<user>/anaconda3.
# Usage:
#   bash scripts/seraph_bootstrap_env.sh
#   SERAPH_USER=zoo CONDA_ENV=catboost_prediction PYTHON_VERSION=3.11 bash scripts/seraph_bootstrap_env.sh

set -euo pipefail

SERAPH_USER="${SERAPH_USER:-$USER}"
PROJECT_DIR="${PROJECT_DIR:-/data/${SERAPH_USER}/capstone/catboost_prediction}"
CONDA_ROOT="${CONDA_ROOT:-/data/${SERAPH_USER}/anaconda3}"
CONDA_ENV="${CONDA_ENV:-catboost_prediction}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"
INSTALLER_PATH="${INSTALLER_PATH:-${PROJECT_DIR}/Miniconda3-latest-Linux-x86_64.sh}"
INSTALLER_URL="${INSTALLER_URL:-https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh}"

mkdir -p "/data/${SERAPH_USER}/capstone"
cd "${PROJECT_DIR}"

if [[ ! -f "${INSTALLER_PATH}" ]]; then
    echo "Downloading Miniconda installer to ${INSTALLER_PATH}"
    curl -L "${INSTALLER_URL}" -o "${INSTALLER_PATH}"
fi

if [[ ! -x "${CONDA_ROOT}/bin/conda" ]]; then
    echo "Installing Miniconda to ${CONDA_ROOT}"
    bash "${INSTALLER_PATH}" -b -p "${CONDA_ROOT}"
fi

source "${CONDA_ROOT}/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "${CONDA_ENV}"; then
    echo "Creating conda env ${CONDA_ENV}"
    conda create -n "${CONDA_ENV}" "python=${PYTHON_VERSION}" -y
fi

conda activate "${CONDA_ENV}"
python -m pip install --upgrade pip
pip install -r requirements.txt

echo "Bootstrap complete."
echo "Conda root : ${CONDA_ROOT}"
echo "Conda env  : ${CONDA_ENV}"
echo "Python     : $(which python)"
