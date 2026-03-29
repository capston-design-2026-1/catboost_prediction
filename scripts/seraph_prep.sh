#!/usr/bin/env bash
#
# Seraph batch job: localize raw Borg data and build processed parquet datasets.
# Usage:
#   sbatch scripts/seraph_prep.sh
#   SERAPH_USER=zoo BORG_CELLS=b,c sbatch scripts/seraph_prep.sh

#SBATCH -J catboost-prep
#SBATCH -p batch_ce_ugrad
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 1-00:00
#SBATCH -o /data/%u/capstone/outputs/logs/slurm-%A.out

set -euo pipefail

SERAPH_USER="${SERAPH_USER:-$USER}"
PROJECT_DIR="${PROJECT_DIR:-/data/${SERAPH_USER}/capstone/catboost_prediction}"
PERSISTENT_RAW_DIR="${PERSISTENT_RAW_DIR:-/data/${SERAPH_USER}/capstone/borg_raw}"
LOCAL_ROOT="${LOCAL_ROOT:-/local_datasets/${SERAPH_USER}}"
LOCAL_RAW_DIR="${LOCAL_RAW_DIR:-${LOCAL_ROOT}/borg_raw}"
LOCAL_PROCESSED_DIR="${LOCAL_PROCESSED_DIR:-${LOCAL_ROOT}/catboost_processed}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/${SERAPH_USER}/capstone/outputs}"
CONDA_SH="${CONDA_SH:-/data/${SERAPH_USER}/anaconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-catboost_prediction}"

mkdir -p "${OUTPUT_ROOT}/logs" "${LOCAL_RAW_DIR}" "${LOCAL_PROCESSED_DIR}"

source "${CONDA_SH}"
conda activate "${CONDA_ENV}"

cd "${PROJECT_DIR}"

if [[ -d "${PERSISTENT_RAW_DIR}" ]]; then
    rsync -ah --delete "${PERSISTENT_RAW_DIR}/" "${LOCAL_RAW_DIR}/"
fi

export BORG_RAW_DIR="${LOCAL_RAW_DIR}"
export CATBOOST_PROCESSED_DIR="${LOCAL_PROCESSED_DIR}"
export CATBOOST_OUTPUT_DIR="${OUTPUT_ROOT}/prep_${SLURM_JOB_ID}"

python -m src.data_flattener
python -m src.make_dataset
python -m src.make_labels
