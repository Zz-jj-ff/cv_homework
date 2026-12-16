#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export ROBOTWIN_PLANNER=mplib ROBOTWIN_MPLIB_PLANNER=mplib_RRT ROBOTWIN_MPLIB_DIRECT_ONLY=1
export ROBOTWIN_RENDERER=dozen OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "${1:-audit}" in
  run)
    curl -fsS --noproxy '*' http://127.0.0.1:8001/v1/models | grep -F qwen4-35b-a3b-q4km
    python -B -m cv_homework.v9_suite freeze
    for seed in 601 602 603; do
        python -B -m cv_homework.v9_suite "$seed" >"cv_homework/outputs/v9_dev/$seed.log" 2>&1
    done ;;
  audit) ;;
  *) echo "Use run or audit"; exit 2 ;;
esac
python -B -m cv_homework.v9_report
python -B -m cv_homework.v9_contrast > cv_homework/outputs/v9_dev/contrast.log
python -B -m cv_homework.v9_gallery
