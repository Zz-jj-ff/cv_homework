#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
workspace="$(pwd -P)/.object_tmp"
mkdir -p "$workspace"/{tmp,cache,mpl,torch,cuda}
export TMPDIR="$workspace/tmp" TEMP="$workspace/tmp" TMP="$workspace/tmp" XDG_CACHE_HOME="$workspace/cache" MPLCONFIGDIR="$workspace/mpl" TORCH_HOME="$workspace/torch" CUDA_CACHE_PATH="$workspace/cuda"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="${SIM_GPU:-${CUDA_VISIBLE_DEVICES-0}}"
export OBJECT_MODEL="${OBJECT_MODEL:-sol}"
module=cv_homework.object_skill.run
if [[ "${1:-}" == probe ]]; then
    shift
    module=cv_homework.object_skill.probe
elif [[ "$OBJECT_MODEL" == sol ]]; then
    set -a
    source "${CV_API_ENV:-$HOME/.config/cv-homework/api.env}"
    set +a
elif [[ "$OBJECT_MODEL" != qwen ]]; then
    echo 'Expected OBJECT_MODEL=sol or qwen' >&2
    exit 2
fi
exec "${ROBOTWIN_PYTHON:-python}" -B -m "$module" "$@"
