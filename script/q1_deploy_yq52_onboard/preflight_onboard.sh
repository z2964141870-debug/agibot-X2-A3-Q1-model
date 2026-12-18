#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

bash "$ROOT_DIR/onboard/build_fast_math.sh"
/usr/bin/python3 -B "$ROOT_DIR/scripts/preflight_onboard.py" --gates 1,2
GATE3_PY="/home/yu/projects/jittor-lab/.venv/bin/python"
if [[ ! -x "$GATE3_PY" ]]; then
  for cand in "$HOME/anaconda3/envs/twist/bin/python" "$HOME/miniconda3/bin/python" "/usr/bin/python3"; do
    if [[ -x "$cand" ]]; then
      GATE3_PY="$cand"
      break
    fi
  done
fi
"$GATE3_PY" -B "$ROOT_DIR/scripts/preflight_onboard.py" --gates 3
echo "ONBOARD_GATES_1_TO_3_PASS"
