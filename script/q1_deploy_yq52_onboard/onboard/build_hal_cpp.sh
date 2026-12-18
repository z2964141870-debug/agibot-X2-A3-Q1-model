#!/usr/bin/env bash
set -euo pipefail

ONBOARD_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$ONBOARD_DIR/hal_cpp/build_$(uname -m)"

set +u
source /opt/ros/humble/setup.bash
AIMDK_SETUP="${AIMDK_WS_SETUP:-$HOME/ros2_ws_aimdk/install/setup.bash}"
source "$AIMDK_SETUP"
set -u

EXTRA_CMAKE=()
AIMDK_ROOT="$(dirname -- "$(dirname -- "$AIMDK_SETUP")")"
if [[ -d "$AIMDK_ROOT/install/share/aimdk_msgs/cmake" ]]; then
  EXTRA_CMAKE+=("-Daimdk_msgs_DIR=$AIMDK_ROOT/install/share/aimdk_msgs/cmake" "-DCMAKE_PREFIX_PATH=$AIMDK_ROOT/install:${CMAKE_PREFIX_PATH:-}")
elif [[ -d "$AIMDK_ROOT/install/aimdk_msgs/share/aimdk_msgs/cmake" ]]; then
  EXTRA_CMAKE+=("-Daimdk_msgs_DIR=$AIMDK_ROOT/install/aimdk_msgs/share/aimdk_msgs/cmake")
fi

cmake -S "$ONBOARD_DIR/hal_cpp" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release "${EXTRA_CMAKE[@]}"
cmake --build "$BUILD_DIR" -j4
cp "$BUILD_DIR/libyq52_hal_cpp.so" "$ONBOARD_DIR/code/libyq52_hal_cpp.so"
echo "Built $ONBOARD_DIR/code/libyq52_hal_cpp.so ($(uname -m))"
