#!/usr/bin/env bash
set -euo pipefail

# Switch laptop Wi-Fi into direct AP Hotspot mode for PICO teleop:
#   SSID:     pico
#   Password: 88888888
#   PC IP:    10.42.0.1 (enter 10.42.0.1 in PICO XRoboToolkit)

HOTSPOT_CON="${PICO_HOTSPOT_CON:-pico-hotspot}"
HOTSPOT_SSID="${PICO_HOTSPOT_SSID:-pico}"
HOTSPOT_PASS="${PICO_HOTSPOT_PASS:-88888888}"
HOTSPOT_CIDR="${PICO_HOTSPOT_CIDR:-10.42.0.1/24}"
HOTSPOT_IP="${HOTSPOT_CIDR%/*}"
BAND_PREF="${PICO_HOTSPOT_BAND:-auto}" # auto (try 5GHz ch149 then 2.4GHz ch6), 5g, or 2g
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
if [[ -z "$WIFI_DEV" ]]; then
  echo "[PC-HOTSPOT] ERROR: No Wi-Fi interface found on this machine." >&2
  exit 1
fi

# Also bring up wired Q1 NIC (10.1.1.99 -> 10.1.1.100) automatically if cable is plugged in
ETH_DEV="$(nmcli -t -f DEVICE,TYPE,STATE dev status | awk -F: '$2=="ethernet" && $3!="unavailable"{print $1; exit}')"
if [[ -n "$ETH_DEV" ]] && nmcli -t -f NAME con show | grep -Fxq "q1-wired"; then
  ACTIVE_ETH_CON="$(nmcli -t -f NAME,DEVICE con show --active | awk -F: -v d="$ETH_DEV" '$2==d{print $1; exit}')"
  if [[ "$ACTIVE_ETH_CON" != "q1-wired" ]]; then
    echo "[PC-NET] Ethernet cable detected on $ETH_DEV -> activating q1-wired (10.1.1.99)..."
    run_nmcli con up q1-wired >/dev/null 2>&1 || true
  fi
fi

# Check if pico-hotspot is already active on WIFI_DEV
CUR_CON="$(nmcli -t -f NAME,DEVICE con show --active | awk -F: -v d="$WIFI_DEV" '$2==d{print $1; exit}')"
CUR_MODE="$(iw dev "$WIFI_DEV" info 2>/dev/null | awk '$1=="type"{print $2; exit}' || true)"
CUR_SSID="$(iw dev "$WIFI_DEV" info 2>/dev/null | awk '$1=="ssid"{print $2; exit}' || true)"

if [[ "$CUR_CON" == "$HOTSPOT_CON" && "$CUR_MODE" == "AP" && "$CUR_SSID" == "$HOTSPOT_SSID" ]]; then
  echo "[PC-HOTSPOT] Hotspot already active on $WIFI_DEV -> SSID: $HOTSPOT_SSID | 密码: $HOTSPOT_PASS | 电脑 IP: $HOTSPOT_IP"
  exit 0
fi

# Save previous client Wi-Fi connection so restore_wifi.sh can reconnect indoors
if [[ -n "$CUR_CON" && "$CUR_CON" != "$HOTSPOT_CON" && "$CUR_CON" != "Hotspot" ]]; then
  printf '%s\n' "$CUR_CON" > "$PREV_STATE_FILE"
fi

run_nmcli radio wifi on >/dev/null 2>&1 || true

configure_profile() {
  local band="$1"
  local chan="$2"
  if ! nmcli -t -f NAME con show | grep -Fxq "$HOTSPOT_CON"; then
    run_nmcli con add type wifi ifname "$WIFI_DEV" con-name "$HOTSPOT_CON" autoconnect no ssid "$HOTSPOT_SSID" >/dev/null
  fi
  run_nmcli con modify "$HOTSPOT_CON" \
    connection.interface-name "$WIFI_DEV" \
    connection.autoconnect no \
    802-11-wireless.mode ap \
    802-11-wireless.ssid "$HOTSPOT_SSID" \
    802-11-wireless.band "$band" \
    802-11-wireless.channel "$chan" \
    802-11-wireless.powersave 2 \
    802-11-wireless-security.key-mgmt wpa-psk \
    802-11-wireless-security.proto rsn \
    802-11-wireless-security.pairwise ccmp \
    802-11-wireless-security.group ccmp \
    802-11-wireless-security.psk "$HOTSPOT_PASS" \
    ipv4.method shared \
    ipv4.addresses "$HOTSPOT_CIDR" \
    ipv6.method ignore >/dev/null
}

activated=0
if [[ "$BAND_PREF" == "5g" || "$BAND_PREF" == "auto" ]]; then
  configure_profile "a" "149"
  if run_nmcli --wait 12 con up "$HOTSPOT_CON" >/dev/null 2>&1; then
    activated=1
  elif [[ "$BAND_PREF" == "5g" ]]; then
    echo "[PC-HOTSPOT] ERROR: 5 GHz AP channel 149 failed on $WIFI_DEV" >&2
    exit 1
  fi
fi

if (( ! activated )); then
  configure_profile "bg" "6"
  run_nmcli --wait 15 con up "$HOTSPOT_CON" >/dev/null
fi

# Disable kernel Wi-Fi power_save on the live interface for low-jitter PICO UDP
if command -v iw >/dev/null 2>&1; then
  sudo -n iw dev "$WIFI_DEV" set power_save off >/dev/null 2>&1 || iw dev "$WIFI_DEV" set power_save off >/dev/null 2>&1 || true
fi

FREQ_INFO="$(iw dev "$WIFI_DEV" info 2>/dev/null | awk '/channel/{print $2" ("$3" "$4")"; exit}' || echo "AP")"
echo "=================================================================="
echo "[PC-HOTSPOT] 笔记本热点已开启 ($WIFI_DEV | ch $FREQ_INFO)"
echo "  Wi-Fi 名称 (SSID) : $HOTSPOT_SSID"
echo "  Wi-Fi 密码        : $HOTSPOT_PASS"
echo "  PICO 连接电脑 IP  : $HOTSPOT_IP"
echo "  (回室内恢复普通联网可执行: bash pc/restore_wifi.sh)"
echo "=================================================================="
exit 10
