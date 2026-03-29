#!/usr/bin/env bash
#
# Seraph batch job: train/eval on GPU with precomputed forecaster parquet files.
# Usage:
#   SKIP_PREP=1 sbatch scripts/seraph_train_gpu.sh
#   BORG_CELLS=b HORIZONS=15m,30m CATBOOST_GPU_DEVICES=0 sbatch scripts/seraph_train_gpu.sh

#SBATCH -J catboost-gpu
#SBATCH -p batch_ce_ugrad
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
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
SKIP_PREP="${SKIP_PREP:-1}"
CELLS="${BORG_CELLS:-b}"
HORIZONS="${HORIZONS:-}"
VALID_FRACTION="${CATBOOST_VALID_FRACTION:-0.2}"
GPU_DEVICES="${CATBOOST_GPU_DEVICES:-0}"

mkdir -p "${OUTPUT_ROOT}/logs" "${LOCAL_RAW_DIR}" "${LOCAL_PROCESSED_DIR}"

source "${CONDA_SH}"
conda activate "${CONDA_ENV}"

cd "${PROJECT_DIR}"

if [[ -d "${PERSISTENT_RAW_DIR}" ]]; then
    rsync -ah --delete "${PERSISTENT_RAW_DIR}/" "${LOCAL_RAW_DIR}/"
fi

export BORG_RAW_DIR="${LOCAL_RAW_DIR}"
export CATBOOST_PROCESSED_DIR="${LOCAL_PROCESSED_DIR}"
export CATBOOST_OUTPUT_DIR="${OUTPUT_ROOT}/run_${SLURM_JOB_ID}"
export BORG_CELLS="${CELLS}"
export CATBOOST_VALID_FRACTION="${VALID_FRACTION}"
export CATBOOST_TASK_TYPE="GPU"
export CATBOOST_GPU_DEVICES="${GPU_DEVICES}"

args=(python run_pipeline.py --cells "${CELLS}")
if [[ -n "${HORIZONS}" ]]; then
    args+=(--horizons "${HORIZONS}")
fi
if [[ "${SKIP_PREP}" == "1" ]]; then
    args+=(--skip-prep)
fi

"${args[@]}"
