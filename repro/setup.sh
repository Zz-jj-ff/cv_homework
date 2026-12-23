#!/usr/bin/env bash
# Install the source overlay from a Git checkout or an extracted release ZIP.
set -euo pipefail
src="$(cd "$(dirname "$0")/.." && pwd)"
dst="${1:?Usage: bash repro/setup.sh NEW_DIRECTORY [ROBOTWIN_GIT_SOURCE]}"
upstream="${2:-https://github.com/RoboTwin-Platform/RoboTwin.git}"
commit=ea8b21121ebb3cd201ff5b3fe361944ac94eda3f
legacy=local_qwen3_vl_server.py
# An extracted ZIP may itself be inside an unrelated Git working tree.
if [[ -e "$src/.git" ]]; then
    if ! git -C "$src" cat-file -e "HEAD:repro/legacy/$legacy" 2>/dev/null; then
        echo "Missing legacy verification file in HEAD. Use a complete release commit." >&2
        exit 2
    fi
elif [[ ! -d "$src/cv_homework" || ! -f "$src/repro/legacy/$legacy" || ! -f "$src/repro/robotwin.patch" ]]; then
    echo "Incomplete release. Extract the full ZIP before running setup." >&2
    exit 2
fi
if [[ -e "$dst" || -L "$dst" ]]; then
    echo "Destination already exists. Choose a new directory." >&2
    exit 2
fi
git clone --quiet --no-checkout --no-hardlinks -- "$upstream" "$dst"
git -C "$dst" -c core.autocrlf=false checkout --quiet --detach "$commit"
# Preserve the same LF bytes as checkout for the frozen source hashes.
git -C "$dst" -c core.autocrlf=false apply --check "$src/repro/robotwin.patch"
git -C "$dst" -c core.autocrlf=false apply "$src/repro/robotwin.patch"
# v2_suite and its descendants hash the original server path, even for Sol.
mkdir -p "$dst/dagger_takeover"
if [[ -e "$src/.git" ]]; then
    git -C "$src" archive HEAD -- cv_homework | tar -xf - -C "$dst"
    git -C "$src" show "HEAD:repro/legacy/$legacy" > "$dst/dagger_takeover/$legacy"
else
    cp -R "$src/cv_homework" "$dst/"
    cp "$src/repro/legacy/$legacy" "$dst/dagger_takeover/$legacy"
    # Some ZIP extractors discard executable bits needed by smoke_test.sh.
    chmod +x "$dst"/cv_homework/run_*.sh
fi
python3 - "$dst" <<'PY'
import hashlib, json, sys
from pathlib import Path
root=Path(sys.argv[1])
for name in ('param','object_skill','aware','p3','final7'):
    manifest=json.loads((root/'cv_homework'/name/'frozen.json').read_text())
    for path,digest in manifest['sources'].items():
        if hashlib.sha256((root/path).read_bytes()).hexdigest()!=digest:
            raise SystemExit(f'Frozen source mismatch: {path}')
    print(f"{name}: verified {len(manifest['sources'])} frozen sources")
PY
