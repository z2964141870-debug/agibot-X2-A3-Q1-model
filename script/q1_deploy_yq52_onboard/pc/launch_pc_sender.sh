#!/usr/bin/env bash
set -euo pipefail

PC_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

need_pxrea=1
hotspot_mode="auto" # auto -> enabled when $PC_DIR/.auto_hotspot exists (default on portable laptop)
forward_args=()

for arg in "$@"; do
  case "$arg" in
    --hotspot)
      hotspot_mode="on"
      ;;
    --no-hotspot)
      hotspot_mode="off"
      ;;
    mock|--source=mock|--no-pico|--fgp-only|--source=none)
      need_pxrea=0
      forward_args+=("$arg")
      ;;
    *)
      forward_args+=("$arg")
      ;;
  esac
done

# Note: also handle `--source mock` / `--source none` two-token form
prev_tok=""
for arg in ${forward_args[@]+"${forward_args[@]}"}; do
  if [[ "$prev_tok" == "--source" && ( "$arg" == "mock" || "$arg" == "none" ) ]]; then
    need_pxrea=0
  fi
  prev_tok="$arg"
done

# Bring up wired Q1 NIC (10.1.1.99 -> 10.1.1.100) automatically whenever Ethernet cable has carrier
ETH_DEV="$(nmcli -t -f DEVICE,TYPE,STATE dev status 2>/dev/null | awk -F: '$2=="ethernet" && $3!="unavailable"{print $1; exit}' || true)"
if [[ -n "$ETH_DEV" ]] && nmcli -t -f NAME con show 2>/dev/null | grep -Fxq "q1-wired"; then
  ACTIVE_ETH_CON="$(nmcli -t -f NAME,DEVICE con show --active 2>/dev/null | awk -F: -v d="$ETH_DEV" '$2==d{print $1; exit}' || true)"
  if [[ "$ACTIVE_ETH_CON" != "q1-wired" ]]; then
    echo "[PC-NET] Detected Q1 cable on $ETH_DEV -> switching to q1-wired (10.1.1.99)..."
    (sudo -n nmcli con up q1-wired || nmcli con up q1-wired) >/dev/null 2>&1 || true
  fi
fi

use_hotspot=0
if [[ "$hotspot_mode" == "on" ]]; then
  use_hotspot=1
elif [[ "$hotspot_mode" == "auto" && "$need_pxrea" -eq 1 && -f "$PC_DIR/.auto_hotspot" ]]; then
  use_hotspot=1
fi

if (( use_hotspot )); then
  hs_rc=0
  bash "$PC_DIR/setup_pico_hotspot.sh" || hs_rc=$?
  if [[ "$hs_rc" -ne 0 && "$hs_rc" -ne 10 ]]; then
    exit "$hs_rc"
  fi
fi

start_robotics_service() {
  if command -v tmux >/dev/null 2>&1; then
    echo "[PC-FE] Starting RoboticsServiceProcess in tmux session 'pico_service'..."
    tmux kill-session -t pico_service 2>/dev/null || true
    tmux new-session -d -s pico_service \
      'cd /opt/apps/roboticsservice && export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$PWD:$PWD/lib:$PWD/SDK/x64" QT_PLUGIN_PATH="$PWD/plugins/:${QT_PLUGIN_PATH:-}" QT_QML_PATH="$PWD/qml/:${QT_QML_PATH:-}" && exec ./RoboticsServiceProcess'
  elif [[ -x /opt/apps/roboticsservice/RoboticsServiceProcess ]]; then
    echo "[PC-FE] Starting RoboticsServiceProcess in background (/tmp/pico_robotics_service.log)..."
    (
      cd /opt/apps/roboticsservice
      export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$PWD:$PWD/lib:$PWD/SDK/x64"
      export QT_PLUGIN_PATH="$PWD/plugins/:${QT_PLUGIN_PATH:-}"
      export QT_QML_PATH="$PWD/qml/:${QT_QML_PATH:-}"
      nohup ./RoboticsServiceProcess >/tmp/pico_robotics_service.log 2>&1 &
    )
  fi
  sleep 2
}

if (( need_pxrea )); then
  # Stop any legacy sender that may compete for PXREA SDK callbacks
  pkill -TERM -f '[q]1_pico_xrobo_sender\.py' 2>/dev/null || true
  if ! pgrep -f '[R]oboticsService' >/dev/null 2>&1; then
    start_robotics_service
  fi
fi

exec /usr/bin/python3 -B "$PC_DIR/pc_pico_frontend_sender.py" ${forward_args[@]+"${forward_args[@]}"}
