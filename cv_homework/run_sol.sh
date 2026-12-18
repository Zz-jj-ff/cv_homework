#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
set -a
source "${CV_API_ENV:-$HOME/.config/cv-homework/api.env}"
set +a
export CUDA_VISIBLE_DEVICES="${SIM_GPU:-${CUDA_VISIBLE_DEVICES-0}}" PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "${ROBOTWIN_PYTHON:-python}" -B -m cv_homework.sol_batch "$@"
