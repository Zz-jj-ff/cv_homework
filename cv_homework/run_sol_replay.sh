#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
if [[ -n "${CV_API_ENV:-}" && " $* " != *" --dry-run "* ]]; then
  set -a
  source "$CV_API_ENV"
  set +a
fi
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "${ROBOTWIN_PYTHON:-python}" -B -m cv_homework.sol_replay "$@"
