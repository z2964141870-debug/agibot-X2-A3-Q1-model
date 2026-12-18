#!/usr/bin/env bash
set -euo pipefail

ONBOARD_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SESSION="q1_onboard"

if [[ -n "${TMUX:-}" || -n "${STY:-}" ]]; then
  exec bash "$ONBOARD_DIR/launch_onboard_yq52.sh" "$@"
fi

ARGS_QUOTED=""
if [[ $# -eq 0 ]]; then
  ARGS_QUOTED="--stand-start"
else
  for a in "$@"; do
    ARGS_QUOTED+=" $(printf '%q' "$a")"
  done
fi

if command -v tmux >/dev/null 2>&1; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "tmux session '$SESSION' is already running! Attach with: tmux attach -t $SESSION" >&2
    exit 1
  fi
  tmux new-session -d -s "$SESSION" \
    "cd $(printf '%q' "$ONBOARD_DIR") && mkdir -p logs && set -o pipefail && bash launch_onboard_yq52.sh${ARGS_QUOTED} 2>&1 | tee logs/last_session.log; ec=\${PIPESTATUS[0]}; echo \"[q1_onboard exited rc=\$ec — log: $ONBOARD_DIR/logs/last_session.log]\"; read -r -t 60 -p 'Press Enter to close (auto-closes in 60s)...' || true"
  echo "Started Q1 onboard controller inside tmux '$SESSION' (detach Ctrl-b d). Attaching..."
  exec tmux attach -t "$SESSION"
elif command -v screen >/dev/null 2>&1; then
  if screen -ls | grep -q "[.]$SESSION[[:space:]]"; then
    echo "screen session '$SESSION' is already running! Attach with: screen -r $SESSION" >&2
    exit 1
  fi
  screen -dmS "$SESSION" bash -lc \
    "cd $(printf '%q' "$ONBOARD_DIR") && mkdir -p logs && set -o pipefail && bash launch_onboard_yq52.sh${ARGS_QUOTED} 2>&1 | tee logs/last_session.log; ec=\${PIPESTATUS[0]}; echo \"[q1_onboard exited rc=\$ec — log: $ONBOARD_DIR/logs/last_session.log]\"; read -r -t 60 -p 'Press Enter to close (auto-closes in 60s)...' || true"
  echo "Started Q1 onboard controller inside screen '$SESSION' (detach Ctrl-a d; cable unplug will NOT kill policy). Attaching..."
  exec screen -r "$SESSION"
else
  echo "Neither tmux nor screen is installed on $(hostname). Install one or pass --allow-bare-tty under nohup/setsid." >&2
  exit 1
fi
