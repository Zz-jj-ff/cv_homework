#!/usr/bin/env bash
# Invoke from the release repository with the prepared RoboTwin checkout.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "${1:?Usage: bash repro/smoke_test.sh PREPARED_ROBOTWIN}"
export ROBOTWIN_PYTHON="${ROBOTWIN_PYTHON:-$(command -v python)}"
"$ROBOTWIN_PYTHON" -B "$here/check_environment.py"
./cv_homework/run_param.sh plan
./cv_homework/run_eval80.sh plan
"$ROBOTWIN_PYTHON" -B -m cv_homework.v10_dev status
"$ROBOTWIN_PYTHON" -B -m unittest cv_homework.param.test_skills cv_homework.param.test_legacy \
  cv_homework.eval80.test_batch cv_homework.test_v9 cv_homework.test_v10 cv_homework.test_course8
unset CV_API_ENV
./cv_homework/run_sol_replay.sh --dry-run --seeds 601 602 603 --methods V9-no-vision V9 Direct-no-vision Direct
OBJECT_MODEL=qwen ./cv_homework/run_final7.sh plan
"$ROBOTWIN_PYTHON" -B -m unittest cv_homework.object_skill.test_object cv_homework.aware.test_aware \
  cv_homework.p3.test_p3 cv_homework.final7.test_final
