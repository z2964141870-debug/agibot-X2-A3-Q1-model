#!/usr/bin/env bash
set -euo pipefail

# Launch the local PC Serial FGP Mocap server ($HOME/projects/FGP_mocap)
# Default: CH340/CH341 USB serial @ 460800 bps -> HTTP API & Viewer at http://127.0.0.1:8090/viewer
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${FGP_ROOT:-}" ]]; then
  for cand in "$HOME/projects/FGP_mocap" "$SCRIPT_DIR/../../FGP_mocap" "$SCRIPT_DIR/../FGP_mocap" "$HOME/FGP_mocap"; do
    if [[ -f "$cand/run.sh" ]]; then
      FGP_ROOT="$(cd -- "$cand" && pwd)"
      break
    fi
  done
fi
FGP_ROOT="${FGP_ROOT:-$HOME/projects/FGP_mocap}"
if [[ ! -f "$FGP_ROOT/run.sh" ]]; then
  echo "[ERROR] Missing FGP_mocap project at $FGP_ROOT (set FGP_ROOT=/path/to/FGP_mocap)" >&2
  exit 1
fi
unset CUDA_VISIBLE_DEVICES || true

echo "=== [FGP Serial Suit Service] ==="
ls -l /dev/ttyUSB* /dev/ttyACM* 2>/dev/null || echo "[WARN] No /dev/ttyUSB* detected yet — plug in the CH340 serial receiver (service will auto-detect or click Reconnect in Web UI)."
echo "Web Viewer & 3+3s T-pose Calibration UI: http://127.0.0.1:8090/viewer"
echo "---------------------------------"

cd "$FGP_ROOT"
if [[ $# -eq 0 ]]; then
  if pgrep -f '[f]gp_linux.*8090' >/dev/null 2>&1 || pgrep -f '[f]gp_linux live' >/dev/null 2>&1; then
    echo "[INFO] Stopping previous fgp_linux process holding port 8090..."
    pkill -TERM -f '[f]gp_linux.*8090' 2>/dev/null || true
    pkill -TERM -f '[f]gp_linux live' 2>/dev/null || true
    sleep 1.2
    if pgrep -f '[f]gp_linux.*8090' >/dev/null 2>&1 || pgrep -f '[f]gp_linux live' >/dev/null 2>&1; then
      pkill -KILL -f '[f]gp_linux.*8090' 2>/dev/null || true
      pkill -KILL -f '[f]gp_linux live' 2>/dev/null || true
      sleep 0.3
    fi
  fi
  exec bash run.sh live --transport serial --serial-port auto --baud 460800 --serial-protocol auto
else
  exec bash run.sh "$@"
fi
