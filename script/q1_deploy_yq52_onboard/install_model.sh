#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1

if [[ $# -lt 2 || $# -gt 4 ]]; then
  echo "Usage: CUDA_VISIBLE_DEVICES='' bash install_model.sh <alias> /abs/path/to/model.onnx [summary] [--no-int8 | --default-int8]" >&2
  exit 2
fi

ALIAS="$1"
SRC_ONNX="$2"
shift 2
SUMMARY="Installed ONNX checkpoint $ALIAS"
MAKE_INT8="1"
DEFAULT_INT8="0"
if [[ $# -gt 0 && "$1" != --* ]]; then
  SUMMARY="$1"
  shift
fi
if [[ $# -gt 1 ]]; then
  echo "Expected one optional summary and at most one INT8 option." >&2
  exit 2
fi
case "${1:-}" in
  --no-int8) MAKE_INT8="0" ;;
  --default-int8) DEFAULT_INT8="1" ;;
  "") ;;
  *) echo "Unknown option: $1" >&2; exit 2 ;;
esac
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REG="$ROOT_DIR/models/registry.json"
PY_BIN="/home/yu/projects/jittor-lab/.venv/bin/python"
if [[ ! -x "$PY_BIN" ]]; then
  PY_BIN="/usr/bin/python3"
fi

CUDA_VISIBLE_DEVICES="" "$PY_BIN" - "$ROOT_DIR" "$REG" "$ALIAS" "$SRC_ONNX" "$SUMMARY" "$MAKE_INT8" "$DEFAULT_INT8" <<'PY'
import hashlib, json, shutil, sys
from pathlib import Path
import numpy as np
import onnxruntime as ort

root = Path(sys.argv[1])
reg_p = Path(sys.argv[2])
alias, src_s, summary, make_int8 = sys.argv[3], sys.argv[4], sys.argv[5], (sys.argv[6] == "1")
default_int8 = sys.argv[7] == "1"
src = Path(src_s)
if not src.is_file():
    raise FileNotFoundError(src)
src_meta = src.with_suffix(".meta.json")
if not src_meta.is_file():
    raise FileNotFoundError(f"Missing companion metadata: {src_meta}")

so = ort.SessionOptions()
so.intra_op_num_threads = so.inter_op_num_threads = 1
sess = ort.InferenceSession(str(src), so, providers=["CPUExecutionProvider"])
exp_yq = [("obs_history", [10, 72]), ("goal610", [610]), ("feedback166", [166])]
exp_v52 = [("obs_history", [10, 72]), ("motion_goal_530", [530])]
got_in = [(t.name, t.shape[1:]) for t in sess.get_inputs()]
if got_in not in (exp_yq, exp_v52) or [(t.name, t.shape[1:]) for t in sess.get_outputs()] != [("action", [22])]:
    raise ValueError(f"Incompatible ONNX tensor contract: {got_in}")
rng = np.random.default_rng(0)
feed = {"obs_history": rng.normal(size=(1, 10, 72)).astype(np.float32)}
if got_in == exp_v52:
    feed["motion_goal_530"] = rng.normal(size=(1, 530)).astype(np.float32)
else:
    feed["goal610"] = rng.normal(size=(1, 610)).astype(np.float32)
    feed["feedback166"] = rng.normal(size=(1, 166)).astype(np.float32)
y = sess.run(["action"], feed)[0]
assert y.shape == (1, 22) and np.isfinite(y).all()

dst = root / "models" / f"{alias}.onnx"
dst_meta = root / "models" / f"{alias}.meta.json"
shutil.copy2(src, dst)
shutil.copy2(src_meta, dst_meta)
sha = hashlib.sha256(dst.read_bytes()).hexdigest()
meta = json.loads(dst_meta.read_text(encoding="utf-8"))

reg = json.loads(reg_p.read_text(encoding="utf-8"))
reg["models"][alias] = {
    "onnx": dst.name,
    "meta": dst_meta.name,
    "sha256": sha,
    "size_mb": round(dst.stat().st_size / 1e6, 2),
    "schema": meta.get("schema", "unknown"),
    "stage": meta.get("stage", meta.get("source_stage")),
    "iter": meta.get("iteration", meta.get("source_iter")),
    "variant": meta.get("variant"),
    "summary": summary,
}

active_alias = alias
if make_int8 and not alias.endswith("_int8"):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    i8_alias = f"{alias}_int8"
    dst8 = root / "models" / f"{i8_alias}.onnx"
    dst8_meta = root / "models" / f"{i8_alias}.meta.json"
    quantize_dynamic(str(dst), str(dst8), weight_type=QuantType.QUInt8)
    sha8 = hashlib.sha256(dst8.read_bytes()).hexdigest()
    meta8 = dict(meta)
    meta8["quantization"] = "dynamic_uint8"
    meta8["fp32_parent_sha256"] = sha
    meta8["onnx_sha256"] = sha8
    dst8_meta.write_text(json.dumps(meta8, indent=2) + "\n", encoding="utf-8")
    reg["models"][i8_alias] = {
        "onnx": dst8.name,
        "meta": dst8_meta.name,
        "sha256": sha8,
        "size_mb": round(dst8.stat().st_size / 1e6, 2),
        "schema": meta.get("schema", "unknown"),
        "stage": meta.get("stage", meta.get("source_stage")),
        "iter": meta.get("iteration", meta.get("source_iter")),
        "variant": f"{meta.get('variant')}_int8",
        "summary": f"[INT8 fast] {summary}",
    }
    if default_int8:
        active_alias = i8_alias

reg["default"] = active_alias
reg_p.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
print(f"Installed & activated '{active_alias}' (sha={reg['models'][active_alias]['sha256'][:12]})")
PY
