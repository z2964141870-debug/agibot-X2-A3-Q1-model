#!/usr/bin/env bash
set -euo pipefail

ONBOARD_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SRC="$ONBOARD_DIR/code/yq52_fast_math.cpp"
OUT="$ONBOARD_DIR/code/libyq52_fast_math.so"

ARCH_FLAGS=(-O3)
if [[ "$(uname -m)" == "aarch64" ]]; then
  ARCH_FLAGS=(-O3 -march=armv8-a)
fi

g++ "${ARCH_FLAGS[@]}" -std=c++17 -shared -fPIC -Wall -Wextra -Werror "$SRC" -o "$OUT" -lm
echo "Built $OUT ($(uname -m))"
