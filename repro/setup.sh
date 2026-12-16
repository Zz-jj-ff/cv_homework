#!/usr/bin/env bash
# Install the tracked source overlay into a fresh RoboTwin checkout.
set -euo pipefail
src="$(cd "$(dirname "$0")/.." && pwd)"
dst="${1:?Usage: bash repro/setup.sh NEW_DIRECTORY [ROBOTWIN_GIT_SOURCE]}"
upstream="${2:-https://github.com/RoboTwin-Platform/RoboTwin.git}"
commit=ea8b21121ebb3cd201ff5b3fe361944ac94eda3f
if [[ -e "$dst" || -L "$dst" ]]; then
    echo "Destination already exists. Choose a new directory." >&2
    exit 2
fi
git clone --quiet --no-checkout --no-hardlinks -- "$upstream" "$dst"
git -C "$dst" -c core.autocrlf=false checkout --quiet --detach "$commit"
git -C "$dst" apply --check "$src/repro/robotwin.patch"
git -C "$dst" apply "$src/repro/robotwin.patch"
git -C "$src" archive HEAD -- cv_homework dagger_takeover/local_qwen3_vl_server.py | tar -xf - -C "$dst"
python3 - "$dst" <<'PY'
import hashlib, json, sys
from pathlib import Path
root=Path(sys.argv[1])
manifest=json.loads((root/'cv_homework/param/frozen.json').read_text())
for path,digest in manifest['sources'].items():
    if hashlib.sha256((root/path).read_bytes()).hexdigest()!=digest:
        raise SystemExit(f'Frozen source mismatch: {path}')
print(f"Verified {len(manifest['sources'])} frozen sources in {root}")
PY
