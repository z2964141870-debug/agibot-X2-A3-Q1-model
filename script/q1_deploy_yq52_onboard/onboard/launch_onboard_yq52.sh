#!/usr/bin/env bash
set -euo pipefail

read_only=0
has_duration=0
has_directory=0
show_help=0
allow_bare_tty=0
for arg in "$@"; do
  case "$arg" in
    --exit-passive|--exit-passive=*)
      echo "SAFETY BLOCK: --exit-passive is prohibited in every mode." >&2
      exit 2 ;;
    --duration|--duration=*) has_duration=1 ;;
    --readonly) read_only=1 ;;
    --record-dir|--record-dir=*) has_directory=1 ;;
    --allow-bare-tty) allow_bare_tty=1 ;;
    -h|--help) show_help=1 ;;
  esac
done
if (( has_duration && ! read_only )); then
  echo "SAFETY BLOCK: --duration requires --readonly." >&2
  exit 2
fi
if (( ! read_only && ! show_help && ! allow_bare_tty )) && [[ -z "${TMUX:-}" && -z "${STY:-}" ]]; then
  echo "SAFETY BLOCK: Active onboard launch must run inside tmux/screen (use bash launch_onboard_tmux.sh)" >&2
  echo "so pulling the Ethernet cable & dropping SSH cannot kill the standing policy." >&2
  exit 2
fi

ONBOARD_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$ONBOARD_DIR"

export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export LD_LIBRARY_PATH="$ONBOARD_DIR/code:${LD_LIBRARY_PATH:-}"
export ROS_LOG_DIR="$ONBOARD_DIR/logs/ros"
mkdir -p -- "$ROS_LOG_DIR"

if [[ ! -f "$ONBOARD_DIR/code/libyq52_fast_math.so" ]]; then
  echo "Missing code/libyq52_fast_math.so; run bash build_fast_math.sh first." >&2
  exit 1
fi
if [[ ! -f "$ONBOARD_DIR/code/libyq52_hal_cpp.so" ]]; then
  echo "Missing code/libyq52_hal_cpp.so; run bash build_hal_cpp.sh first." >&2
  exit 1
fi

set +u
source /opt/ros/humble/setup.bash
source "${AIMDK_WS_SETUP:-$HOME/ros2_ws_aimdk/install/setup.bash}"
set -u
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
if [[ -z "${FASTRTPS_DEFAULT_PROFILES_FILE:-}" && -f /robot/software/entry/cfg/develop/ros_dds_configuration.xml ]]; then
  export FASTRTPS_DEFAULT_PROFILES_FILE=/robot/software/entry/cfg/develop/ros_dds_configuration.xml
fi

if (( ! show_help && ! has_directory )); then
  set -- --record-dir "$ONBOARD_DIR/logs/real_yq52_onboard_$(date +%Y%m%d_%H%M%S)" "$@"
fi

TASKSET=()
if [[ -n "${RK3576_CPU_CORE:-}" && "$(uname -m)" == "aarch64" ]] && command -v taskset >/dev/null 2>&1; then
  TASKSET=(taskset -c "$RK3576_CPU_CORE")
fi

exec "${TASKSET[@]}" /usr/bin/python3 -B "$ONBOARD_DIR/code/q1_onboard_yq52_bridge.py" "$@"
