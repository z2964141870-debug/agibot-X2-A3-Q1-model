#!/usr/bin/env bash
set -euo pipefail

# Turn off the 'pico' AP hotspot and reconnect laptop Wi-Fi to normal client internet.
HOTSPOT_CON="${PICO_HOTSPOT_CON:-pico-hotspot}"
PREV_STATE_FILE="/tmp/pico_prev_wifi_conn"

run_nmcli() {
  if [[ $EUID -eq 0 ]]; then
    nmcli "$@"
  elif sudo -n nmcli --version >/dev/null 2>&1; then
    sudo -n nmcli "$@"
  else
    nmcli "$@" 2>/dev/null || sudo nmcli "$@"
  fi
}

WIFI_DEV="$(nmcli -t -f DEVICE,TYPE dev status | awk -F: '$2=="wifi"{print $1; exit}')"
run_nmcli con down "$HOTSPOT_CON" >/dev/null 2>&1 || true

TARGET_CON="${1:-}"
if [[ -z "$TARGET_CON" && -f "$PREV_STATE_FILE" ]]; then
  TARGET_CON="$(cat "$PREV_STATE_FILE" || true)"
fi

if [[ -n "$TARGET_CON" ]]; then
  echo "[PC-WIFI] Reconnecting Wi-Fi to '$TARGET_CON'..."
  if run_nmcli --wait 15 con up "$TARGET_CON"; then
    exit 0
  fi
fi

if [[ -n "$WIFI_DEV" ]]; then
  echo "[PC-WIFI] Auto-connecting $WIFI_DEV to available saved Wi-Fi..."
  run_nmcli dev connect "$WIFI_DEV"
fi
