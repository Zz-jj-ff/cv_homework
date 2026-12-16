#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="${SIM_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
py="${ROBOTWIN_PYTHON:-/mnt_scalelab/zanxin/A800_miniconda3/envs/RoboTwin/bin/python}"
[[ -x "$py" ]] || py="$(command -v python)"
exec "$py" -B -m cv_homework.eval80.cli "$@"
