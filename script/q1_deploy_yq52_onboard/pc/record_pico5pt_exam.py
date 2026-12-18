#!/usr/bin/env python3
"""Lossless raw 5-point PICO 24x7 benchmark recorder (zero IK / zero 50 Hz resampling).

Captures every native callback packet from /opt/apps/roboticsservice/SDK/x64/libPXREARobotSDK.so
directly into canonical `pico_tracker.jsonl` (`rec_20261215` schema, `unity_yup` `body_joints_24_7`)
so the exact same raw human motion exam can benchmark `v5.2`, `YQ-52`, `YQ-53A`, and `YQ-53B`
across any frontend or 500 Hz MuJoCo hard-floor evaluator.

Controls while recording:
  - Right controller `A` button (or PC keyboard `Enter`): drop a timestamped phase marker
  - `Ctrl+C`: flush, fsync, write `session.json`, and print full quality report
"""
from __future__ import annotations

import argparse
from collections import deque
import ctypes
from datetime import datetime
import json
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import threading
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

SDK_SO = Path("/opt/apps/roboticsservice/SDK/x64/libPXREARobotSDK.so")
_LEGACY_OUT = Path("/home/yu/projects/SuperMimicHP/runs/recordings_5060")
DEFAULT_OUT_ROOT = _LEGACY_OUT if _LEGACY_OUT.parent.exists() else (Path.home() / "dual_recordings" / "recordings_5060")

PXREAServerConnect = 1 << 2
PXREAServerDisconnect = 1 << 3
PXREADeviceFind = 1 << 4
PXREADeviceMissing = 1 << 5
PXREADeviceConnect = 1 << 9
PXREADeviceStateJson = 1 << 25
PXREAFullMask = 0xFFFFFFFF

# SMPL-24 indices in `body_joints_24_7` (Unity Y-up: X=right, Y=up, Z=forward):
# 0=Pelvis, 1=L_Hip, 2=R_Hip, 4=L_Knee, 5=R_Knee, 7=L_Ankle, 8=R_Ankle, 15=Head
KEY5_INDICES = (0, 4, 5, 7, 8)
KEY5_NAMES = ("pelvis", "L_knee", "R_knee", "L_ankle", "R_ankle")

PHASE_HINTS = (
    "Phase 0: 自然直立静止 3~5s (标定基准)",
    "Phase 1: 常速前进 / 后退 / 左右转向行走",
    "Phase 2: 大跨步慢走 + 左右单腿独立站立各 2~3s (单腿 5Hz 稳定性大考)",
    "Phase 3: 快步小跑 + 急停静止",
    "Phase 4: 深蹲 / 单膝跪 / 双膝跪 / 趴下爬行 -> 实时起身 (YQ-53B 多接触大考)",
    "Phase 5+: 自由加试动作",
)


class PXREADevStateJson(ctypes.Structure):
    _fields_ = [("devID", ctypes.c_char * 32), ("stateJson", ctypes.c_char * 16352)]


CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p)


def parse_tracking_json_lossless(
    raw_str: str,
) -> tuple[list[list[float]] | None, np.ndarray | None, dict[str, bool], dict[str, float], int]:
    """Parse PXREA Tracking JSON preserving full float precision for JSONL + float64 array for QC."""
    top = json.loads(raw_str)
    inner = top
    if isinstance(top, dict) and top.get("functionName") == "Tracking" and isinstance(top.get("value"), str):
        inner = json.loads(top["value"])
    btns = {"x": False, "y": False, "a": False, "b": False}
    axes = {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0}
    if not isinstance(inner, dict):
        return None, None, btns, axes, 0

    ctrl = inner.get("Controller")
    if isinstance(ctrl, dict):
        left = ctrl.get("left")
        if isinstance(left, dict):
            btns["x"] = bool(left.get("primaryButton", False))
            btns["y"] = bool(left.get("secondaryButton", False))
            ax = left.get("axis2D") or left.get("thumbstick")
            if isinstance(ax, (list, tuple)) and len(ax) >= 2:
                axes["lx"], axes["ly"] = float(ax[0]), float(ax[1])
        right = ctrl.get("right")
        if isinstance(right, dict):
            btns["a"] = bool(right.get("primaryButton", False))
            btns["b"] = bool(right.get("secondaryButton", False))
            ax = right.get("axis2D") or right.get("thumbstick")
            if isinstance(ax, (list, tuple)) and len(ax) >= 2:
                axes["rx"], axes["ry"] = float(ax[0]), float(ax[1])

    hw_ns = int(inner.get("timeStampNs") or 0)
    body_obj = inner.get("Body")
    if not isinstance(body_obj, dict):
        return None, None, btns, axes, hw_ns
    joints = body_obj.get("joints")
    if not isinstance(joints, list) or len(joints) != 24:
        return None, None, btns, axes, hw_ns

    rows_list: list[list[float]] = []
    arr = np.empty((24, 7), dtype=np.float64)
    for i, item in enumerate(joints):
        p_str = item.get("p") if isinstance(item, dict) else None
        if not isinstance(p_str, str):
            return None, None, btns, axes, hw_ns
        parts = p_str.split(",")
        if len(parts) != 7:
            return None, None, btns, axes, hw_ns
        vals = [float(x) for x in parts]
        rows_list.append(vals)
        arr[i] = vals
    if not np.isfinite(arr).all():
        return None, None, btns, axes, hw_ns
    return rows_list, arr, btns, axes, hw_ns


class LosslessPXREAClient:
    """High-capacity event-driven ctypes receiver for zero-drop raw PICO recording."""

    def __init__(self, max_queue: int = 8192) -> None:
        if not SDK_SO.is_file():
            raise FileNotFoundError(f"Missing XRoboToolkit SDK library: {SDK_SO}")
        self.lib = ctypes.CDLL(str(SDK_SO))
        self.lib.PXREAInit.argtypes = [ctypes.c_void_p, CB_TYPE, ctypes.c_uint]
        self.lib.PXREAInit.restype = ctypes.c_int
        self.lib.PXREADeinit.argtypes = []
        self.lib.PXREADeinit.restype = ctypes.c_int
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._queue: deque[tuple[int, int, str]] = deque()
        self._max_queue = int(max_queue)
        self.queue_overflow_drops = 0
        self.server_connected = False
        self.devices: set[str] = set()
        self._cb_ref = CB_TYPE(self._on_callback)
        rc = self.lib.PXREAInit(None, self._cb_ref, PXREAFullMask)
        if rc != 0:
            raise RuntimeError(f"PXREAInit failed with rc={rc}")

    def _on_callback(self, ctx, cb_type, status, user_data) -> None:
        mono_ns = time.monotonic_ns()
        unix_ns = time.time_ns()
        if cb_type == PXREAServerConnect:
            self.server_connected = True
        elif cb_type == PXREAServerDisconnect:
            self.server_connected = False
        elif cb_type == PXREADeviceFind and user_data:
            self.devices.add(ctypes.string_at(ctypes.c_char_p(user_data)).decode("utf-8", errors="replace"))
        elif cb_type == PXREADeviceStateJson and user_data:
            dsj = ctypes.cast(user_data, ctypes.POINTER(PXREADevStateJson)).contents
            raw = ctypes.string_at(dsj.stateJson).decode("utf-8", errors="replace")
            with self._lock:
                if len(self._queue) >= self._max_queue:
                    self._queue.popleft()
                    self.queue_overflow_drops += 1
                self._queue.append((mono_ns, unix_ns, raw))
            self._event.set()

    def wait_and_drain(self, timeout_s: float = 0.05) -> list[tuple[int, int, str]]:
        self._event.wait(timeout=timeout_s)
        self._event.clear()
        with self._lock:
            if not self._queue:
                return []
            items = list(self._queue)
            self._queue.clear()
            return items

    def close(self) -> None:
        try:
            self.lib.PXREADeinit()
        except Exception:
            pass


def find_competing_pico_processes() -> list[tuple[int, str]]:
    me = os.getpid()
    found: list[tuple[int, str]] = []
    try:
        out = subprocess.check_output(["ps", "-eo", "pid=,args="], text=True)
    except Exception:
        return found
    for line in out.splitlines():
        s = line.strip()
        if not s:
            continue
        parts = s.split(None, 1)
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        cmd = parts[1]
        if pid == me:
            continue
        if ("pc_pico_frontend_sender.py" in cmd or "record_pico5pt_exam.py" in cmd) and "grep" not in cmd:
            found.append((pid, cmd))
    return found


def head_up_cos_unity(quat_xyzw: np.ndarray) -> float:
    """Cosine of head tilt away from Unity Y-up vertical `[0, 1, 0]`."""
    qx, qy, qz, qw = (float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2]), float(quat_xyzw[3]))
    n2 = qx * qx + qy * qy + qz * qz + qw * qw
    if n2 < 1e-8:
        return 0.0
    s = 2.0 / n2
    # R_11 entry of quaternion rotation matrix (maps local Y-up to world Y-up)
    r_yy = 1.0 - s * (qx * qx + qz * qz)
    return float(max(-1.0, min(1.0, r_yy)))


def atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--tag", default="pico5pt_exam", help="Directory suffix tag (default: pico5pt_exam)")
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT, help="Parent folder for recordings")
    ap.add_argument("--out-dir", type=Path, default=None, help="Explicit output directory override")
    ap.add_argument("--max-seconds", type=float, default=None, help="Optional auto-stop duration in seconds")
    ap.add_argument("--jump-thresh-m", type=float, default=0.18, help="Single-frame 3D jump threshold (meters)")
    ap.add_argument("--kill-competing", action="store_true", help="Automatically SIGTERM competing pc_pico_frontend_sender.py")
    ap.add_argument("--mock-jsonl", type=Path, default=None, help="Offline smoke-test replay input JSONL")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.mock_jsonl is None:
        competing = find_competing_pico_processes()
        if competing:
            if args.kill_competing:
                for pid, cmd in competing:
                    print(f"[PREFLIGHT] Stopping competing SDK holder PID {pid}: {cmd}", flush=True)
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                time.sleep(0.4)
            else:
                print("[ERROR] 检测到另一个进程正在占用 PICO PXREA SDK：", file=sys.stderr)
                for pid, cmd in competing:
                    print(f"  PID {pid}: {cmd}", file=sys.stderr)
                print("请先关闭该终端 (Ctrl+C)，或加上 `--kill-competing` 参数自动关闭它！", file=sys.stderr)
                return 2

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir if args.out_dir is not None else (args.out_root / f"rec_{stamp}_{args.tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    pico_path = out_dir / "pico_tracker.jsonl"
    markers_path = out_dir / "markers.jsonl"
    session_path = out_dir / "session.json"

    stop_requested = False

    def _handle_sig(_signum, _frame) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    client: LosslessPXREAClient | None = None
    mock_stream = None
    if args.mock_jsonl is not None:
        mock_stream = args.mock_jsonl.open("r", encoding="utf-8")
        print(f"[REC] Mock smoke-test source: {args.mock_jsonl}", flush=True)
    else:
        client = LosslessPXREAClient()
        print(f"[REC] Connected to {SDK_SO}", flush=True)

    print("=" * 78, flush=True)
    print(f"[5-Point PICO 大考无损录制已就绪] 输出目录: {out_dir}", flush=True)
    print("提示: 头显请正常戴在头上；右手柄按 `A` 键（或在电脑终端按 `Enter`）可打阶段标记；按 `Ctrl+C` 结束并保存。", flush=True)
    for hint in PHASE_HINTS[:5]:
        print(f"  - {hint}", flush=True)
    print("=" * 78, flush=True)

    started_unix_s = time.time()
    t0_mono_ns = time.monotonic_ns()
    last_hud_ns = t0_mono_ns
    last_session_flush_ns = t0_mono_ns

    seq = 0
    raw_callbacks = 0
    parse_errors = 0
    dup_hw_packets = 0
    last_hw_ns = -1
    last_change_ns = t0_mono_ns
    prev_arr: np.ndarray | None = None
    prev_a_btn = False
    last_marker_ns = 0

    dt_ms_all: list[float] = []
    dt_ms_window: deque[float] = deque(maxlen=120)
    prev_frame_ns: int | None = None

    jump_count = 0
    max_step_per_key5 = np.zeros(len(KEY5_INDICES), dtype=np.float64)
    neck_warn_frames = 0
    upright_check_frames = 0
    markers: list[dict] = []
    phase_idx = 0

    stdin_playable = sys.stdin is not None and sys.stdin.isatty()

    def build_session_dict(now_unix_s: float) -> dict:
        dur_s = max(1e-6, now_unix_s - started_unix_s)
        dt_np = np.asarray(dt_ms_all, dtype=np.float64) if dt_ms_all else np.zeros(0, dtype=np.float64)
        return {
            "schema": "pico5pt_raw_exam_v1",
            "coord": "unity_yup",
            "tag": args.tag,
            "started_unix_s": started_unix_s,
            "ended_unix_s": now_unix_s,
            "duration_s": round(dur_s, 3),
            "sdk_so": str(SDK_SO) if args.mock_jsonl is None else f"mock:{args.mock_jsonl}",
            "files": {
                "pico": str(pico_path),
                "markers": str(markers_path),
            },
            "stats": {
                "pico_raw_callbacks": raw_callbacks,
                "pico_body_pkts": seq,
                "pico_dup_hw_pkts": dup_hw_packets,
                "pico_errors": parse_errors,
                "sdk_queue_overflow_drops": 0 if client is None else client.queue_overflow_drops,
                "effective_hz": round(seq / dur_s, 2) if seq > 0 else 0.0,
                "dt_ms_p50": round(float(np.percentile(dt_np, 50)), 2) if dt_np.size else 0.0,
                "dt_ms_p95": round(float(np.percentile(dt_np, 95)), 2) if dt_np.size else 0.0,
                "dt_ms_p99": round(float(np.percentile(dt_np, 99)), 2) if dt_np.size else 0.0,
                "dt_ms_max": round(float(np.max(dt_np)), 2) if dt_np.size else 0.0,
                "jump_thresh_m": float(args.jump_thresh_m),
                "jump_count": jump_count,
                "max_single_frame_step_m": {
                    name: round(float(val), 4) for name, val in zip(KEY5_NAMES, max_step_per_key5)
                },
                "upright_check_frames": upright_check_frames,
                "hmd_low_or_tilted_frames": neck_warn_frames,
                "num_markers": len(markers),
            },
            "markers": markers,
        }

    def record_marker(trigger: str, mono_ns: int, hw_ns: int, mf) -> None:
        nonlocal phase_idx, last_marker_ns
        if mono_ns - last_marker_ns < 350_000_000:  # 350 ms debounce
            return
        last_marker_ns = mono_ns
        phase_idx += 1
        hint = PHASE_HINTS[min(phase_idx, len(PHASE_HINTS) - 1)]
        elapsed_s = (mono_ns - t0_mono_ns) * 1e-9
        m_rec = {
            "marker_idx": phase_idx,
            "trigger": trigger,
            "phase_label": hint,
            "elapsed_s": round(elapsed_s, 3),
            "seq": seq,
            "recorded_monotonic_ns": mono_ns,
            "hw_source_ns": hw_ns,
        }
        markers.append(m_rec)
        mf.write(json.dumps(m_rec, ensure_ascii=False) + "\n")
        mf.flush()
        print(f"\n>>> [MARKER #{phase_idx} @ {elapsed_s:6.2f}s | frame={seq} | via {trigger}] {hint}", flush=True)

    try:
        with pico_path.open("w", encoding="utf-8") as pf, markers_path.open("w", encoding="utf-8") as mf:
            while not stop_requested:
                now_mono_ns = time.monotonic_ns()
                elapsed_s = (now_mono_ns - t0_mono_ns) * 1e-9
                if args.max_seconds is not None and elapsed_s >= args.max_seconds:
                    break

                # Optional keyboard Enter marker (non-blocking)
                if stdin_playable:
                    rdy, _, _ = select.select([sys.stdin], [], [], 0.0)
                    if rdy:
                        _ = sys.stdin.readline()
                        record_marker("keyboard_enter", now_mono_ns, last_hw_ns if last_hw_ns > 0 else now_mono_ns, mf)

                batches: list[tuple[int, int, list[list[float]], np.ndarray, dict[str, bool], dict[str, float], int]] = []
                if client is not None:
                    raw_items = client.wait_and_drain(timeout_s=0.05)
                    for arr_mono_ns, arr_unix_ns, raw_str in raw_items:
                        raw_callbacks += 1
                        try:
                            j_list, arr, btns, axes, hw_ns = parse_tracking_json_lossless(raw_str)
                        except Exception:
                            parse_errors += 1
                            continue
                        if j_list is None or arr is None:
                            continue
                        batches.append((arr_mono_ns, arr_unix_ns, j_list, arr, btns, axes, hw_ns))
                elif mock_stream is not None:
                    line = mock_stream.readline()
                    if not line:
                        break
                    raw_callbacks += 1
                    d = json.loads(line)
                    b = d.get("body_joints_24_7")
                    if b is None:
                        continue
                    arr = np.asarray(b, dtype=np.float64)
                    if arr.shape != (24, 7) or not np.isfinite(arr).all():
                        parse_errors += 1
                        continue
                    arr_mono_ns = time.monotonic_ns()
                    arr_unix_ns = time.time_ns()
                    hw_ns = int(d.get("hw_source_ns") or d.get("source_ns") or arr_unix_ns)
                    btns = dict({"x": False, "y": False, "a": False, "b": False}, **(d.get("buttons") or {}))
                    axes = dict({"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0}, **(d.get("axes") or {}))
                    batches.append((arr_mono_ns, arr_unix_ns, b, arr, btns, axes, hw_ns))
                    time.sleep(0.002)

                for arr_mono_ns, arr_unix_ns, j_list, arr, btns, axes, hw_ns in batches:
                    a_now = bool(btns.get("a", False))
                    if a_now and not prev_a_btn:
                        record_marker("controller_A", arr_mono_ns, hw_ns or arr_unix_ns, mf)
                    prev_a_btn = a_now

                    if hw_ns > 0 and hw_ns == last_hw_ns:
                        dup_hw_packets += 1
                        continue
                    if hw_ns > 0:
                        last_hw_ns = hw_ns

                    eff_ns = hw_ns if hw_ns > 0 else arr_mono_ns
                    if prev_frame_ns is not None and eff_ns > prev_frame_ns:
                        dt_ms = (eff_ns - prev_frame_ns) * 1e-6
                        if 0.5 <= dt_ms <= 500.0:
                            dt_ms_all.append(dt_ms)
                            dt_ms_window.append(dt_ms)
                    prev_frame_ns = eff_ns

                    pose_changed = True
                    if prev_arr is not None:
                        pose_changed = bool(np.max(np.abs(arr - prev_arr)) > 1e-6)
                        diffs5 = np.linalg.norm(arr[list(KEY5_INDICES), :3] - prev_arr[list(KEY5_INDICES), :3], axis=1)
                        max_step_per_key5 = np.maximum(max_step_per_key5, diffs5)
                        worst_i = int(np.argmax(diffs5))
                        if float(diffs5[worst_i]) > args.jump_thresh_m:
                            jump_count += 1
                            t_jump = (arr_mono_ns - t0_mono_ns) * 1e-9
                            print(
                                f"\n[WARN JUMP #{jump_count} @ {t_jump:6.2f}s frame={seq}] "
                                f"{KEY5_NAMES[worst_i]} 单帧跳变 {diffs5[worst_i]*100:.1f} cm (> {args.jump_thresh_m*100:.0f} cm)",
                                flush=True,
                            )
                    if pose_changed:
                        last_change_ns = arr_mono_ns
                    unchanged_ms = round((arr_mono_ns - last_change_ns) * 1e-6, 2)

                    # Check HMD worn-on-head when user is standing upright (Unity Y-up: col 1 is vertical Y)
                    pel_y = float(arr[0, 1])
                    ank_min_y = float(min(arr[7, 1], arr[8, 1]))
                    head_dy = float(arr[15, 1] - pel_y)
                    head_cos = head_up_cos_unity(arr[15, 3:7])
                    if pel_y - ank_min_y > 0.62:
                        upright_check_frames += 1
                        if head_dy < 0.53 or head_cos < math.cos(math.radians(38.0)):
                            neck_warn_frames += 1

                    prev_arr = arr.copy()
                    src_ns = hw_ns if hw_ns > 0 else arr_unix_ns
                    row = {
                        "recorded_monotonic_ns": arr_mono_ns,
                        "recorded_unix_ns": arr_unix_ns,
                        "type": "pico_body_24",
                        "coord": "unity_yup",
                        "seq": seq,
                        "source_ns": src_ns,
                        "hw_source_ns": src_ns,
                        "pose_changed": pose_changed,
                        "unchanged_ms": unchanged_ms,
                        "body_joints_24_7": j_list,
                        "recalibrate": bool(btns.get("y", False)),
                        "buttons": btns,
                        "axes": axes,
                        "phase_idx": phase_idx,
                        "phase_label": PHASE_HINTS[min(phase_idx, len(PHASE_HINTS) - 1)],
                    }
                    pf.write(json.dumps(row, separators=(",", ":")) + "\n")
                    seq += 1

                now_hud = time.monotonic_ns()
                if now_hud - last_hud_ns >= 1_000_000_000:
                    pf.flush()
                    el = (now_hud - t0_mono_ns) * 1e-9
                    if seq == 0:
                        srv = "connected" if (client and client.server_connected) else "waiting"
                        print(f"\r[等待 PICO 数据流... {el:5.1f}s | PXREA={srv}] 请确认头显与 XRoboToolkit 已连接发送", end="", flush=True)
                    else:
                        w_np = np.asarray(dt_ms_window, dtype=np.float64) if dt_ms_window else np.array([22.2])
                        p50 = float(np.percentile(w_np, 50))
                        p99 = float(np.percentile(w_np, 99))
                        fps = 1000.0 / max(1e-3, float(np.mean(w_np)))
                        assert prev_arr is not None
                        head_dy_now = float(prev_arr[15, 1] - prev_arr[0, 1])
                        pel_h_now = float(prev_arr[0, 1] - min(prev_arr[7, 1], prev_arr[8, 1]))
                        ank_spread_cm = abs(float(prev_arr[7, 1] - prev_arr[8, 1])) * 100.0
                        hmd_tag = "HMD:戴头OK" if (pel_h_now <= 0.62 or head_dy_now >= 0.53) else "WARN:HMD偏低(勿挂脖!)"
                        print(
                            f"\r[REC {el:6.1f}s] frames={seq:5d} | {fps:4.1f}Hz (dt P50={p50:4.1f}ms P99={p99:4.1f}ms) | "
                            f"pel_h={pel_h_now*100:4.0f}cm ank_dz={ank_spread_cm:4.1f}cm head_dy={head_dy_now*100:4.0f}cm [{hmd_tag}] | "
                            f"jumps={jump_count} phase=#{phase_idx}",
                            end="",
                            flush=True,
                        )
                    last_hud_ns = now_hud

                if now_hud - last_session_flush_ns >= 5_000_000_000:
                    atomic_write_json(session_path, build_session_dict(time.time()))
                    last_session_flush_ns = now_hud

            pf.flush()
            os.fsync(pf.fileno())
            mf.flush()
            os.fsync(mf.fileno())
    finally:
        if client is not None:
            client.close()
        if mock_stream is not None:
            mock_stream.close()

    summary = build_session_dict(time.time())
    atomic_write_json(session_path, summary)
    st = summary["stats"]
    print("\n" + "=" * 78, flush=True)
    print(f"[录制完成] 已无损落盘: {out_dir}", flush=True)
    print(
        f"  总时长: {summary['duration_s']:.2f} s | 有效骨骼帧: {st['pico_body_pkts']} | "
        f"平均帧率: {st['effective_hz']:.2f} Hz | dt P50/P99: {st['dt_ms_p50']:.1f} / {st['dt_ms_p99']:.1f} ms",
        flush=True,
    )
    print(
        f"  5点跳变次数 (>{args.jump_thresh_m*100:.0f}cm): {st['jump_count']} | "
        f"各点最大单帧步长(m): {st['max_single_frame_step_m']}",
        flush=True,
    )
    print(f"  阶段标记数: {st['num_markers']} | 主文件: {pico_path}", flush=True)
    print("=" * 78, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
