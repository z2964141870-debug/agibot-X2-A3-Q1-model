#!/usr/bin/env bash
set -euo pipefail

ONBOARD_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "$ONBOARD_DIR/.." && pwd)"
REG="$ROOT_DIR/models/registry.json"

CUDA_VISIBLE_DEVICES="" /usr/bin/python3 - "$ROOT_DIR" "$REG" "$@" <<'PY'
import hashlib, json, sys
from pathlib import Path

root = Path(sys.argv[1])
reg_p = Path(sys.argv[2])
args = sys.argv[3:]
reg = json.loads(reg_p.read_text(encoding="utf-8"))
models = reg["models"]

if not args or args[0] in ("--list", "-l", "list"):
    cur = reg.get("default")
    print(f"Registry: {reg_p} (active default = {cur})")
    for k, m in models.items():
        mark = "*" if k == cur else " "
        print(f"  [{mark}] {k:16s}  {m['size_mb']:5.2f} MB  {m['schema']:24s}  iter={str(m.get('iter')):>5s}  {m['summary']}")
    raise SystemExit(0)

target = args[0]
if target not in models:
    print(f"Unknown model alias '{target}'. Available: {', '.join(models)}", file=sys.stderr)
    raise SystemExit(2)

m = models[target]
op = root / "models" / m["onnx"]
if not op.is_file():
    print(f"Missing ONNX file: {op}", file=sys.stderr)
    raise SystemExit(2)
sha = hashlib.sha256(op.read_bytes()).hexdigest()
if sha != m["sha256"]:
    print(f"SHA256 mismatch for {op}: expected {m['sha256']}, got {sha}", file=sys.stderr)
    raise SystemExit(2)

reg["default"] = target
reg_p.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
print(f"Switched default onboard model -> {target} ({op.name}, sha256={sha[:12]})")
PY
