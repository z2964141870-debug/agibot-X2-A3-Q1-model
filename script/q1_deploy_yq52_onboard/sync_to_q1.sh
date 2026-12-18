#!/usr/bin/env bash
set -euo pipefail

# Sync onboard/ + models/ to Q1 and rebuild ARM64 libyq52_fast_math.so & libyq52_hal_cpp.so.
# Uses standard SSH/rsync (configure SSH keys or enter host prompt interactively).
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
Q1_HOST="${1:-run@10.1.1.100}"
Q1_DEST="/home/run/q1_deploy_yq52_onboard"

ssh -o StrictHostKeyChecking=no "$Q1_HOST" "mkdir -p '$Q1_DEST/onboard' '$Q1_DEST/models'"
if command -v rsync >/dev/null 2>&1; then
  rsync -avz --delete \
    --exclude '*.so' --exclude 'logs/' --exclude '__pycache__/' --exclude '.gate3-*' --exclude 'build_aarch64/' \
    "$ROOT_DIR/onboard/" "$Q1_HOST:$Q1_DEST/onboard/"
  rsync -avz --delete "$ROOT_DIR/models/" "$Q1_HOST:$Q1_DEST/models/"
else
  scp -r -o StrictHostKeyChecking=no "$ROOT_DIR/models" "$Q1_HOST:$Q1_DEST/"
  scp -r -o StrictHostKeyChecking=no "$ROOT_DIR/onboard/code" "$ROOT_DIR/onboard/config" \
    "$ROOT_DIR/onboard/"*.sh "$Q1_HOST:$Q1_DEST/onboard/"
fi

ssh -o StrictHostKeyChecking=no "$Q1_HOST" \
  "rm -f '$Q1_DEST/onboard/code/libyq52_fast_math.so' '$Q1_DEST/onboard/code/libyq52_hal_cpp.so' && bash '$Q1_DEST/onboard/build_fast_math.sh' && bash '$Q1_DEST/onboard/build_hal_cpp.sh' && bash '$Q1_DEST/onboard/switch_model.sh' --list"
