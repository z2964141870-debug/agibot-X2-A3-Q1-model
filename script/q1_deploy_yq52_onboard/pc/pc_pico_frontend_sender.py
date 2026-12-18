#!/usr/bin/env python3
"""PC-side PICO + Serial FGP Suit SMPL+IK frontend sender -> 864-byte binary UDP to Q1 onboard policy.

Supports simultaneous or standalone streaming of:
  1. Serial FGP suit (`--fgp-url http://127.0.0.1:8090`, started via `bash pc/launch_fgp_serial.sh`)
     -> `t` key (on Q1 or PC terminal) or Right `B` button engages `human_smpl`
  2. PICO 5-point / 24-joint motion tracker (`libPXREARobotSDK.so`, or `--no-pico` for FGP-only)
     -> `v` key (on Q1 or PC terminal) or Right `A` button engages `pico_tracker`
  3. Stand hold (`p` key or Left `X` button) & Recalibrate (`c` key or Left `Y` button)
"""
from __future__ import annotations

import argparse
from collections import deque
import ctypes
from dataclasses import replace
import http.client
import json
import math
import os
from pathlib import Path
import select
import socket
import sys
import termios
import threading
import time
import tty
from urllib.parse import urlparse

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

PC_DIR = Path(__file__).resolve().parent
ROOT_DIR = PC_DIR.parent
ONBOARD_CODE = ROOT_DIR / "onboard/code"
if str(ONBOARD_CODE) not in sys.path:
    sys.path.insert(0, str(ONBOARD_CODE))

import morphmimic_v4_runtime_np as v52  # noqa: E402
from q1_fgp_smpl_v7 import FGPSMPLStreamV7  # noqa: E402
import yq52_pure_np_frontend as fe  # noqa: E402
from teleop_config import DEFAULT_LIMITS_YAML, load_teleop_limits  # noqa: E402
from yq52_wire_proto import pack_buttons_mask, pack_pose_frame  # noqa: E402


def _orth_mean_so3(mats: list[np.ndarray]) -> np.ndarray:
    M = np.mean(np.stack(mats, axis=0), axis=0)
    U, _, Vt = np.linalg.svd(M)
    if np.linalg.det(U @ Vt) < 0.0:
        U[:, -1] *= -1.0
    return (U @ Vt).astype(np.float64)


class _PacedPoseEmitter:
    """Bounded 2-frame 50 Hz micro-buffer + per-tick IK slew guard eliminating 30/45 Hz vs 50 Hz beat stutter."""

    def __init__(
        self,
        *,
        max_buffer_ticks: int = 2,
        max_dq_rad: float = 0.22,
        coast_decay: float = 0.35,
        coast_max_dq_rad: float = 0.04,
    ) -> None:
        self._fk_model = fe.STAND_FK_MODEL if hasattr(fe, "STAND_FK_MODEL") else fe.Q1FeasibleProjector()
        self._diag_tmpl = fe.STAND_POSE_Q1.diag
        self.max_buffer_ticks = max(1, int(max_buffer_ticks))
        self.max_dq_rad = float(max_dq_rad)
        self.coast_decay = float(coast_decay)
        self.coast_max_dq_rad = float(coast_max_dq_rad)
        self.queue: deque[v52.TimelineFrameNP] = deque(maxlen=8)
        self.prev_q: np.ndarray | None = None
        self.prev_dq: np.ndarray = np.zeros(22, dtype=np.float32)
        self.last_pose: fe.ProjectedPoseQ1 | None = None

    def reset(self) -> None:
        self.queue.clear()
        self.prev_q = None
        self.prev_dq.fill(0.0)
        self.last_pose = None

    def push_frames(self, frames: list[v52.TimelineFrameNP]) -> None:
        for fr in frames:
            if fr.ik_q is not None and fr.ik_p is not None and fr.ik_R is not None:
                self.queue.append(fr)
        while len(self.queue) > self.max_buffer_ticks + 1:
            self.queue.popleft()

    def pop_pose(self, age_s: float) -> fe.ProjectedPoseQ1 | None:
        while len(self.queue) > self.max_buffer_ticks:
            self.queue.popleft()

        if self.queue:
            fr = self.queue.popleft()
            p32 = np.asarray(fr.ik_p, dtype=np.float32).copy()
            R32 = np.asarray(fr.ik_R, dtype=np.float32).copy()
            q_raw = np.asarray(fr.ik_q, dtype=np.float32)
            if self.prev_q is None:
                q32 = q_raw.copy()
                self.prev_dq.fill(0.0)
            else:
                dq = np.clip(q_raw - self.prev_q, -self.max_dq_rad, self.max_dq_rad).astype(np.float32)
                q32 = (self.prev_q + dq).astype(np.float32)
                self.prev_dq = dq
            self.prev_q = q32.copy()
            self.last_pose = self._make_pose(p32, R32, q32, age_s)
            return self.last_pose

        # 1-tick beat gap (e.g. 45 Hz vs 50 Hz): gently coast half-step instead of dead-freeze + double-jump
        if self.last_pose is not None and self.prev_q is not None:
            coast_dq = np.clip(self.coast_decay * self.prev_dq, -self.coast_max_dq_rad, self.coast_max_dq_rad).astype(np.float32)
            self.prev_dq *= self.coast_decay
            if float(np.max(np.abs(coast_dq))) > 1e-5:
                q32 = np.clip(self.prev_q + coast_dq, fe.Q_LO_NP, fe.Q_HI_NP).astype(np.float32)
                self.prev_q = q32.copy()
                self.last_pose = self._make_pose(self.last_pose.p.copy(), self.last_pose.R.copy(), q32, age_s)
            else:
                self.last_pose = replace(self.last_pose, age_s=float(max(0.0, age_s)))
            return self.last_pose
        return None

    def _make_pose(self, p32: np.ndarray, R32: np.ndarray, q32: np.ndarray, age_s: float) -> fe.ProjectedPoseQ1:
        bp, br = self._fk_model.fk14_canonical(p32, R32, q32)
        sole_gaps = fe.five_sphere_min_gaps(bp, br).astype(np.float32)
        contact = np.clip(1.0 - sole_gaps / 0.025, 0.0, 1.0).astype(np.float32)
        diag = replace(self._diag_tmpl, proj_sole_min_gap_m=sole_gaps, trust=1.0)
        return fe.ProjectedPoseQ1(
            p=p32,
            R=R32,
            q=q32,
            body_p14=bp.astype(np.float32),
            body_R14=br.astype(np.float32),
            contact=contact,
            age_s=float(max(0.0, age_s)),
            trust=1.0,
            diag=diag,
        )


class PicoV52Input:
    """100% original pure v5.2 MorphMimicTeleopPipelineNP + PureNumpyQ1IK frontend with anti-stutter pacing."""

    def __init__(
        self,
        *,
        ik_iters: int | None = None,
        upright_pitch_guard: bool | None = None,
        limits_cfg: dict | None = None,
    ) -> None:
        cfg = load_teleop_limits() if limits_cfg is None else limits_cfg
        pc_cfg = cfg["pc_pacing_and_calibration"]
        self.fresh_s = float(pc_cfg["stream_fresh_timeout_ms"]) * 1e-3
        self.calib_hold_s = float(pc_cfg["pico_calib_hold_s"])
        self.calib_max_tilt_deg = float(pc_cfg["pico_calib_max_tilt_deg"])
        self.calib_min_pelvis_z_m = float(pc_cfg["pico_calib_min_pelvis_above_ankle_m"])
        self.calib_max_ank_dz_m = float(pc_cfg["pico_calib_max_ankle_z_diff_m"])

        self.pipe = v52.MorphMimicTeleopPipelineNP(
            dt=0.02,
            use_ik=True,
            ik_iters=ik_iters,
            lazy_ik=False,
            fgp_foot_lift_boost=False,
            upright_pitch_guard=upright_pitch_guard,
            fgp_auto_debias=False,
            limits_cfg=cfg,
        )
        self.emitter = _PacedPoseEmitter(
            max_buffer_ticks=int(pc_cfg["paced_max_buffer_ticks"]),
            max_dq_rad=float(pc_cfg["paced_max_dq_rad_per_tick"]),
            coast_decay=float(pc_cfg["paced_coast_decay"]),
            coast_max_dq_rad=float(pc_cfg["paced_coast_max_dq_rad"]),
        )
        self.calibrated = False
        self.neutral_since: float | None = None
        self.neutral_buf: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
        self.anchor: np.ndarray | None = None
        self.last_valid = -math.inf

    def fresh(self, now: float) -> bool:
        age = now - self.last_valid
        # Allow small negative skew when SDK C++ callback timestamps arrive just after main() reads now
        return -0.10 <= age < self.fresh_s

    def ingest(self, row: dict, now: float) -> bool:
        b = row.get("body_joints_24_7")
        if b is None:
            return False
        arr = np.asarray(b, dtype=np.float32)
        if arr.shape != (24, 7) or not np.isfinite(arr).all():
            return False
        rb14, Rp, Rt, ll = v52.parse_pico24_frame(arr)
        interrupted = self.neutral_since is not None and not self.fresh(now)
        self.last_valid = float(now)

        if self.calibrated:
            emitted = self.pipe.push_raw(float(now), rb14, Rp, Rt, ll, recalibrate=False)
            self.emitter.push_frames(emitted)
            return True

        ank_z = rb14[[3, 6], 2]
        upright = (
            float(Rp[2, 2]) >= math.cos(math.radians(self.calib_max_tilt_deg))
            and float(rb14[0, 2] - ank_z.mean()) >= self.calib_min_pelvis_z_m
            and float(np.ptp(ank_z)) <= self.calib_max_ank_dz_m
        )
        if not upright:
            self.neutral_since = None
            self.neutral_buf.clear()
            return False

        pts5 = rb14[[0, 3, 6, 10, 13]].copy()
        if interrupted or (
            self.neutral_since is not None
            and self.anchor is not None
            and np.any(np.linalg.norm(pts5 - self.anchor, axis=1) > [0.08, 0.08, 0.08, 0.15, 0.15])
        ):
            self.neutral_since = float(now)
            self.anchor = pts5
            self.neutral_buf = [(rb14, Rp, Rt, ll)]
            return True

        if self.neutral_since is None:
            self.neutral_since = float(now)
            self.anchor = pts5
        self.neutral_buf.append((rb14, Rp, Rt, ll))

        if now >= self.neutral_since + self.calib_hold_s:
            rb14_m = np.mean([x[0] for x in self.neutral_buf], axis=0)
            Rp_m = _orth_mean_so3([x[1] for x in self.neutral_buf])
            Rt_m = _orth_mean_so3([x[2] for x in self.neutral_buf])
            ll_m = float(np.mean([x[3] for x in self.neutral_buf]))
            self.pipe.reset()
            self.emitter.reset()
            em0 = self.pipe.push_raw(float(now) - 0.02, rb14_m, Rp_m, Rt_m, ll_m, recalibrate=True)
            em1 = self.pipe.push_raw(float(now), rb14, Rp, Rt, ll, recalibrate=False)
            self.emitter.push_frames(em0 + em1)
            self.neutral_buf.clear()
            self.calibrated = True
        return True

    def sample(self, now: float) -> fe.ProjectedPoseQ1 | None:
        if not self.calibrated or not self.fresh(now):
            return None
        return self.emitter.pop_pose(float(max(0.0, now - self.last_valid)))


class FGPV52Input:
    """PC Serial FGP Suit HTTP Keep-Alive receiver (`http://127.0.0.1:8090/api/smpl`) -> pure v5.2 IK pose."""

    def __init__(
        self,
        url: str,
        *,
        poll_period_s: float = 0.008,
        fresh_ms: float | None = None,
        upright_pitch_guard: bool | None = None,
        fgp_auto_debias: bool | None = None,
        fgp_foot_lift_boost: bool | None = None,
        limits_cfg: dict | None = None,
    ) -> None:
        cfg = load_teleop_limits() if limits_cfg is None else limits_cfg
        pc_cfg = cfg["pc_pacing_and_calibration"]
        eff_fresh_ms = float(pc_cfg["stream_fresh_timeout_ms"] if fresh_ms is None else fresh_ms)
        eff_timeout_ms = max(float(pc_cfg["fgp_http_timeout_ms"]), eff_fresh_ms + 30.0)

        parsed = urlparse(url.rstrip("/") + "/api/smpl")
        self.url = parsed.geturl()
        self._scheme = parsed.scheme
        self._host = parsed.hostname or "127.0.0.1"
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        self._path = parsed.path or "/api/smpl"
        self.poll_period_s = float(poll_period_s)
        self.fresh_s = eff_fresh_ms * 1e-3

        self.stream = FGPSMPLStreamV7(
            0.02,
            outage_grace_ms=eff_fresh_ms,
            timeout_ms=eff_timeout_ms,
            lazy_v4_ik=False,
            fgp_foot_lift_boost=fgp_foot_lift_boost,
            upright_pitch_guard=upright_pitch_guard,
            fgp_auto_debias=fgp_auto_debias,
            limits_cfg=cfg,
        )
        # Ensure v4_pipe solves IK eagerly on every emitted 50 Hz frame
        self.stream.v4_pipe.lazy_ik = False
        self.emitter = _PacedPoseEmitter(
            max_buffer_ticks=int(pc_cfg["paced_max_buffer_ticks"]),
            max_dq_rad=float(pc_cfg["paced_max_dq_rad_per_tick"]),
            coast_decay=float(pc_cfg["paced_coast_decay"]),
            coast_max_dq_rad=float(pc_cfg["paced_coast_max_dq_rad"]),
        )

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._conn: http.client.HTTPConnection | None = None
        self._thread: threading.Thread | None = None
        self._tl_seen_id: int | None = None
        self._last_identity: tuple[str, int] | None = None

        self.calibrated = False
        self.segment = 0
        self.last_valid_s = -math.inf
        self.last_source_ns = 0
        self.pose_changed = False
        self.recal_edge = False
        self.server_online = False

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll_loop, name="pc_fgp_http_poller", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._close_conn()

    def _close_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _fetch_json(self) -> dict:
        if self._conn is None:
            cls = http.client.HTTPSConnection if self._scheme == "https" else http.client.HTTPConnection
            self._conn = cls(self._host, self._port, timeout=0.15)
        self._conn.request("GET", self._path, headers={"Connection": "keep-alive"})
        resp = self._conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise OSError(f"HTTP {resp.status}")
        return json.loads(body)

    def ingest_payload(self, payload: dict, arrival_ns: int) -> None:
        now_s = arrival_ns * 1e-9
        with self._lock:
            self.server_online = True
            prev_seg = self.stream.segment
            prev_acc = self.stream.events["accepted_frames"]
            prev_len = len(self.stream.v4_pipe._tl_buf)

            self.stream.push_response(payload, arrival_ns)

            if self.stream.previous is None or self.stream.segment != prev_seg:
                cur_id = self.stream.identity
                if (
                    self.calibrated
                    and self._last_identity is not None
                    and cur_id is not None
                    and cur_id != self._last_identity
                ):
                    self.recal_edge = True
                if cur_id is not None:
                    self._last_identity = cur_id
                self.emitter.reset()
                self._tl_seen_id = None
                if self.stream.previous is None:
                    self.calibrated = False
                    return
                self.segment = self.stream.segment
            elif self.stream.identity is not None:
                self._last_identity = self.stream.identity

            if self.stream.events["accepted_frames"] > prev_acc:
                self.last_valid_s = now_s
                self.last_source_ns = int(self.stream.last_source_ns or arrival_ns)
                self.pose_changed = True
                tl = list(self.stream.v4_pipe._tl_buf)
                if tl:
                    if self._tl_seen_id is None:
                        new_frames = tl[-2:]
                    else:
                        idx_seen = -1
                        for i in range(len(tl) - 1, -1, -1):
                            if id(tl[i]) == self._tl_seen_id:
                                idx_seen = i
                                break
                        new_frames = tl[idx_seen + 1 :] if idx_seen >= 0 else tl[-max(1, len(tl) - prev_len) :]
                    self._tl_seen_id = id(tl[-1])
                    self.emitter.push_frames(new_frames)
                if len(self.stream.history) >= 10 and len(self.stream.v4_pipe._tl_buf) >= 2:
                    self.calibrated = True

    def _poll_loop(self) -> None:
        next_t = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            if now < next_t:
                self._stop.wait(next_t - now)
                continue
            try:
                payload = self._fetch_json()
                self.ingest_payload(payload, time.monotonic_ns())
                next_t = max(next_t + self.poll_period_s, time.monotonic())
            except Exception:
                self._close_conn()
                with self._lock:
                    self.server_online = False
                    self.calibrated = False
                    self.stream.invalidate("http_error")
                    self.emitter.reset()
                    self._tl_seen_id = None
                # Gentle 0.30s backoff when FGP_mocap service is not yet started
                next_t = time.monotonic() + 0.30

    def sample_packet_fields(self, now_s: float) -> tuple[fe.ProjectedPoseQ1 | None, bool, bool, bool, int, bool]:
        """Return (pose, calibrated, recal_edge, pose_changed, hw_source_ns, server_online)."""
        with self._lock:
            age_s = now_s - self.last_valid_s
            # Background poller writes last_valid_s asynchronously after main() takes now_s;
            # negative skew up to 100 ms means a frame just arrived, NOT a stale link!
            fresh = (-0.10 <= age_s < self.fresh_s)
            if not fresh:
                self.calibrated = False
            recal = self.recal_edge
            self.recal_edge = False
            chg = self.pose_changed
            self.pose_changed = False
            hw_ns = self.last_source_ns
            online = self.server_online
            if not self.calibrated or not fresh:
                return None, False, recal, False, hw_ns, online
            pose = self.emitter.pop_pose(max(0.0, age_s))
            return pose, (pose is not None), recal, chg, hw_ns, online


SDK_SO = Path("/opt/apps/roboticsservice/SDK/x64/libPXREARobotSDK.so")

PXREAServerConnect = 1 << 2
PXREAServerDisconnect = 1 << 3
PXREADeviceFind = 1 << 4
PXREADeviceMissing = 1 << 5
PXREADeviceConnect = 1 << 9
PXREADeviceStateJson = 1 << 25
PXREAFullMask = 0xFFFFFFFF


class PXREADevStateJson(ctypes.Structure):
    _fields_ = [("devID", ctypes.c_char * 32), ("stateJson", ctypes.c_char * 16352)]


CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p)


def parse_tracking_json(raw_str: str) -> tuple[np.ndarray | None, dict, int]:
    """Parse direct or Tracking-wrapped PXREA JSON -> (body_24_7, buttons, hw_ns)."""
    top = json.loads(raw_str)
    inner = top
    if isinstance(top, dict) and top.get("functionName") == "Tracking" and isinstance(top.get("value"), str):
        inner = json.loads(top["value"])
    btns = {"x": False, "y": False, "a": False, "b": False}
    ctrl = inner.get("Controller") if isinstance(inner, dict) else None
    if isinstance(ctrl, dict):
        left = ctrl.get("left")
        if isinstance(left, dict):
            btns["x"] = bool(left.get("primaryButton", False))
            btns["y"] = bool(left.get("secondaryButton", False))
        right = ctrl.get("right")
        if isinstance(right, dict):
            btns["a"] = bool(right.get("primaryButton", False))
            btns["b"] = bool(right.get("secondaryButton", False))
    hw_ns = int(inner.get("timeStampNs") or 0) if isinstance(inner, dict) else 0
    body_obj = inner.get("Body") if isinstance(inner, dict) else None
    if not isinstance(body_obj, dict):
        return None, btns, hw_ns
    joints = body_obj.get("joints")
    if not isinstance(joints, list) or len(joints) != 24:
        return None, btns, hw_ns
    arr = np.empty((24, 7), dtype=np.float32)
    for i, item in enumerate(joints):
        p_str = item.get("p") if isinstance(item, dict) else None
        if not isinstance(p_str, str):
            return None, btns, hw_ns
        parts = p_str.split(",")
        if len(parts) != 7:
            return None, btns, hw_ns
        arr[i] = [float(x) for x in parts]
    if not np.isfinite(arr).all():
        return None, btns, hw_ns
    return arr, btns, hw_ns


class PXREAClient:
    """Thread-safe ctypes receiver around RoboticsServiceProcess SDK."""

    def __init__(self) -> None:
        if not SDK_SO.is_file():
            raise FileNotFoundError(f"Missing XRoboToolkit SDK library: {SDK_SO}")
        self.lib = ctypes.CDLL(str(SDK_SO))
        self.lib.PXREAInit.argtypes = [ctypes.c_void_p, CB_TYPE, ctypes.c_uint]
        self.lib.PXREAInit.restype = ctypes.c_int
        self.lib.PXREADeinit.argtypes = []
        self.lib.PXREADeinit.restype = ctypes.c_int
        self._lock = threading.Lock()
        self._queue: deque[tuple[int, str]] = deque(maxlen=8)
        self.server_connected = False
        self.devices: set[str] = set()
        self._cb_ref = CB_TYPE(self._on_callback)
        rc = self.lib.PXREAInit(None, self._cb_ref, PXREAFullMask)
        if rc != 0:
            raise RuntimeError(f"PXREAInit failed with rc={rc}")

    def _on_callback(self, ctx, cb_type, status, user_data):
        now_ns = time.monotonic_ns()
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
                self._queue.append((now_ns, raw))

    def drain(self) -> list[tuple[int, str]]:
        with self._lock:
            items = list(self._queue)
            self._queue.clear()
        return items

    def close(self) -> None:
        try:
            self.lib.PXREADeinit()
        except Exception:
            pass


def load_mock_jsonl(path: Path) -> list[tuple[float, np.ndarray]]:
    rows = []
    first_ns = None
    with path.open(encoding="utf-8") as stream:
        for idx, line in enumerate(stream):
            if not line.strip():
                continue
            d = json.loads(line)
            body = d.get("body_joints_24_7")
            if body is None:
                continue
            arr = np.asarray(body, dtype=np.float32)
            if arr.shape != (24, 7) or not np.isfinite(arr).all():
                continue
            t_ns = d.get("recorded_monotonic_ns")
            if first_ns is None:
                first_ns = t_ns
            t_s = ((t_ns - first_ns) * 1e-9) if (t_ns is not None and first_ns is not None) else (idx / 90.0)
            rows.append((t_s, arr))
    if not rows:
        raise ValueError(f"No valid 24x7 body frames in {path}")
    return rows


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--frontend", choices=("v52", "yq52"), default="v52",
                    help="PICO frontend IK pipeline: 'v52' (default) or 'yq52'")
    ap.add_argument("--source", choices=("pxrea", "mock", "none"), default="pxrea")
    ap.add_argument("--no-pico", "--fgp-only", dest="no_pico", action="store_true",
                    help="Disable PICO SDK polling (run FGP serial suit only)")
    ap.add_argument("--fgp-url", default="http://127.0.0.1:8090",
                    help="Local FGP_mocap HTTP URL (default http://127.0.0.1:8090; pass '' or --no-fgp to disable)")
    ap.add_argument("--no-fgp", action="store_true", help="Disable FGP HTTP polling")
    ap.add_argument("--pico-neck-hmd", choices=("auto", "always", "never"), default="auto",
                    help="Neck-hung headset compensation for yq52 frontend (default auto)")
    ap.add_argument("--config", type=Path, default=DEFAULT_LIMITS_YAML,
                    help=f"Teleop limits YAML config (default {DEFAULT_LIMITS_YAML})")
    ap.add_argument("--pitch-guard", action="store_true",
                    help="Optional eng6 upright pitch clamp override (default from teleop_limits.yaml)")
    ap.add_argument("--mock-jsonl", type=Path, help="Recorded pico_tracker.jsonl for --source mock")
    ap.add_argument("--mock-inject-a-at", type=float, default=2.0, help="Seconds in mock mode to pulse A button")
    ap.add_argument("--q1-ip", default="10.1.1.100")
    ap.add_argument("--port", type=int, default=19878)
    ap.add_argument("--hz", type=float, default=50.0)
    ap.add_argument("--stop-after-s", type=float, default=None, help="Optional sender stop time (for tests only)")
    ap.add_argument("--a-mode", default="pico_tracker")
    ap.add_argument("--b-mode", default="human_smpl")
    ap.add_argument("--x-mode", default="stand_hold")
    args = ap.parse_args(argv)
    if args.no_pico:
        args.source = "none"
    if args.source == "mock":
        if not args.mock_jsonl:
            ap.error("--mock-jsonl is required with --source mock")
        if not args.no_fgp and args.fgp_url == "http://127.0.0.1:8090":
            # Keep deterministic offline mock tests isolated unless an explicit FGP URL was requested
            args.no_fgp = True
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    addr = (args.q1_ip, args.port)
    period_ns = round(1e9 / args.hz)

    limits_cfg = load_teleop_limits(args.config)
    tp_cfg = limits_cfg["torso_pelvis_orientation"]
    pc_cfg = limits_cfg["pc_pacing_and_calibration"]
    guard_override = True if args.pitch_guard else None
    eff_guard = bool(True if guard_override else tp_cfg["upright_pitch_guard"])

    def make_pico_input():
        if args.frontend == "v52":
            return PicoV52Input(upright_pitch_guard=guard_override, limits_cfg=limits_cfg)
        return fe.PicoInput(pico_neck_hmd=args.pico_neck_hmd)

    try:
        import subprocess
        git_rev = subprocess.check_output(
            ["git", "-C", str(ROOT_DIR), "rev-parse", "--short=10", "HEAD"],
            stderr=subprocess.DEVNULL, text=True, timeout=1.0,
        ).strip()
    except Exception:
        git_rev = "untracked"
    print(
        f"[PC-FE VERSION] git=Q1@{git_rev} | frontend={args.frontend}_pure | "
        f"pitch_guard={eff_guard} | fgp_auto_debias={tp_cfg['fgp_auto_debias']} | "
        f"torso_pitch=[{tp_cfg['torso_pitch_min_deg']:g},{tp_cfg['torso_pitch_max_deg']:g}]deg | "
        f"pelvis_pitch=[{tp_cfg['pelvis_pitch_min_deg']:g},{tp_cfg['pelvis_pitch_max_deg']:g}]deg | "
        f"max_dq={pc_cfg['paced_max_dq_rad_per_tick']:g}rad/tick | config={Path(args.config).resolve()}",
        flush=True,
    )

    pico_input = make_pico_input() if args.source != "none" else None
    prev_buttons = {"x": False, "y": False, "a": False, "b": False}
    last_ctrl_ns = 0
    prev_body = None
    seq_pico = 0
    seq_fgp = 0
    tick_idx = 0
    last_pico_cal = False
    last_fgp_cal = False
    last_fgp_online = False
    mode_map = {"x": args.x_mode, "a": args.a_mode, "b": args.b_mode}

    client = None
    mock_rows = None
    mock_idx = 0
    mock_cycle = 0
    mock_span = 0.0
    if args.source == "pxrea":
        try:
            client = PXREAClient()
            print(f"[PC-FE] PICO PXREA connected -> Q1 {addr} @ {args.hz:g} Hz frontend={args.frontend}", flush=True)
        except Exception as exc:
            print(f"[PC-FE] PICO SDK unavailable ({exc}); continuing with FGP stream only.", flush=True)
            pico_input = None
    elif args.source == "mock":
        mock_rows = load_mock_jsonl(args.mock_jsonl)
        mock_span = max(0.02, mock_rows[-1][0] + 1.0 / 90.0)
        print(f"[PC-FE] Mock {len(mock_rows)} frames ({mock_span:.2f}s) -> Q1 {addr} @ {args.hz:g} Hz frontend={args.frontend}", flush=True)
    else:
        print(f"[PC-FE] PICO disabled (--no-pico) -> Q1 {addr} @ {args.hz:g} Hz", flush=True)

    fgp_input: FGPV52Input | None = None
    if not args.no_fgp and args.fgp_url:
        fgp_input = FGPV52Input(args.fgp_url, upright_pitch_guard=guard_override, limits_cfg=limits_cfg)
        fgp_input.start()
        print(f"[PC-FE] Serial FGP HTTP poller active ({fgp_input.url}) | Web T-pose UI: {args.fgp_url.rstrip('/')}/viewer", flush=True)

    kb_fd = None
    kb_old_term = None
    if sys.stdin.isatty() and args.stop_after_s is None:
        try:
            kb_fd = sys.stdin.fileno()
            kb_old_term = termios.tcgetattr(kb_fd)
            tty.setcbreak(kb_fd)
            print("[PC-FE] Keys (on PC or Q1): p=stand_hold, t=FGP suit, v=PICO, c=recalibrate (Ctrl-C to stop sender)", flush=True)
        except Exception:
            kb_fd = None
            kb_old_term = None

    t0_ns = time.monotonic_ns()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    net_unreachable = False
    last_net_warn_s = -1e9

    def safe_sendto(payload: bytes) -> None:
        nonlocal net_unreachable, last_net_warn_s
        try:
            sock.sendto(payload, addr)
            if net_unreachable:
                net_unreachable = False
                print(f"[PC-FE t={(time.monotonic_ns() - t0_ns) * 1e-9:.1f}s] Q1 Ethernet link restored -> {addr} @ {args.hz:g} Hz", flush=True)
        except OSError as exc:
            now_warn_s = (time.monotonic_ns() - t0_ns) * 1e-9
            if (not net_unreachable) or (now_warn_s - last_net_warn_s >= 5.0):
                print(f"[PC-FE t={now_warn_s:.1f}s] WARN: Q1 link {addr} unreachable ({exc}); keeping sender alive until cable recovers...", flush=True)
                last_net_warn_s = now_warn_s
            net_unreachable = True

    try:
        while True:
            tick_ns = t0_ns + tick_idx * period_ns
            tick_idx += 1
            now_ns = time.monotonic_ns()
            if now_ns < tick_ns:
                time.sleep((tick_ns - now_ns) * 1e-9)
                now_ns = time.monotonic_ns()

            now_s = now_ns * 1e-9
            elapsed_s = (now_ns - t0_ns) * 1e-9
            if args.stop_after_s is not None and elapsed_s >= args.stop_after_s:
                print(f"[PC-FE] Reached --stop-after-s={args.stop_after_s:g}, exiting cleanly.", flush=True)
                return 0

            # Optional non-blocking PC keyboard mode requests (p / t / v / c)
            kb_mode_req = None
            kb_recal = False
            if kb_fd is not None:
                try:
                    if select.select([kb_fd], [], [], 0)[0]:
                        raw_k = os.read(kb_fd, 16).decode("ascii", errors="ignore").lower()
                        for ch in raw_k:
                            if ch == "p":
                                kb_mode_req = "stand_hold"
                                print(f"[PC-FE t={elapsed_s:.1f}s] Key 'p' -> request stand_hold", flush=True)
                            elif ch == "t":
                                kb_mode_req = "human_smpl"
                                print(f"[PC-FE t={elapsed_s:.1f}s] Key 't' -> request human_smpl (FGP suit)", flush=True)
                            elif ch == "v":
                                kb_mode_req = "pico_tracker"
                                print(f"[PC-FE t={elapsed_s:.1f}s] Key 'v' -> request pico_tracker", flush=True)
                            elif ch == "c":
                                kb_recal = True
                except OSError:
                    kb_fd = None

            # 1) Process & transmit PICO stream (if enabled)
            buttons = prev_buttons.copy() if (client is not None and (now_ns - last_ctrl_ns) < 220_000_000) else {"x": False, "y": False, "a": False, "b": False}
            hw_ns = now_ns
            pose_changed = False

            if pico_input is not None:
                if client is not None:
                    items = client.drain()
                    for arr_ns, raw_str in items:
                        try:
                            body, b_cur, hw_cur = parse_tracking_json(raw_str)
                        except Exception:
                            continue
                        buttons = b_cur
                        last_ctrl_ns = arr_ns
                        hw_ns = hw_cur or arr_ns
                        if body is not None:
                            if prev_body is None or float(np.max(np.abs(body - prev_body))) > 1e-5:
                                pose_changed = True
                                prev_body = body.copy()
                            row = {
                                "type": "pico_body_24",
                                "coord": "unity_yup",
                                "source_ns": hw_ns,
                                "hw_source_ns": hw_cur,
                                "body_joints_24_7": body.tolist(),
                            }
                            pico_input.ingest(row, arr_ns * 1e-9)
                    now_ns = time.monotonic_ns()
                    now_s = now_ns * 1e-9
                elif mock_rows is not None:
                    while True:
                        rel_t, body = mock_rows[mock_idx]
                        pkt_t_s = mock_cycle * mock_span + rel_t
                        if pkt_t_s > elapsed_s:
                            break
                        hw_cur = t0_ns + round(pkt_t_s * 1e9)
                        hw_ns = hw_cur
                        if prev_body is None or float(np.max(np.abs(body - prev_body))) > 1e-5:
                            pose_changed = True
                            prev_body = body.copy()
                        row = {
                            "type": "pico_body_24",
                            "coord": "unity_yup",
                            "source_ns": hw_cur,
                            "hw_source_ns": hw_cur,
                            "body_joints_24_7": body.tolist(),
                        }
                        pico_input.ingest(row, t0_ns * 1e-9 + pkt_t_s)
                        mock_idx += 1
                        if mock_idx >= len(mock_rows):
                            mock_idx = 0
                            mock_cycle += 1
                    if args.mock_inject_a_at is not None and args.mock_inject_a_at <= elapsed_s < args.mock_inject_a_at + 0.15:
                        buttons["a"] = True

                rising = {k for k, down in buttons.items() if down and not prev_buttons.get(k)}
                prev_buttons = buttons.copy()
                recal_edge = ("y" in rising) or kb_recal
                mode_req = kb_mode_req
                if recal_edge:
                    pico_input = make_pico_input()
                    last_pico_cal = False
                    print(f"[PC-FE t={elapsed_s:.1f}s] Recalibrate -> reset {args.frontend} PICO calibration", flush=True)
                elif mode_req is None:
                    for key in ("x", "b", "a"):
                        if key in rising:
                            mode_req = mode_map[key]
                            break

                pose = pico_input.sample(now_s) if pico_input.calibrated else None
                if not pico_input.calibrated:
                    last_pico_cal = False
                elif not last_pico_cal and pose is not None:
                    last_pico_cal = True
                    deg = np.degrees(pose.q)
                    print(f"[PC-FE t={elapsed_s:.1f}s] PICO neutral ready! (deg) "
                          f"L_knee/R_knee={deg[3]:.1f}/{deg[9]:.1f} "
                          f"L_hip_p/R_hip_p={deg[0]:.1f}/{deg[6]:.1f}", flush=True)

                seq_pico += 1
                pkt_pico = pack_pose_frame(
                    seq=seq_pico,
                    pc_tx_ns=now_ns,
                    hw_source_ns=hw_ns,
                    pose=pose,
                    calibrated=pico_input.calibrated,
                    recalibrate_edge=recal_edge,
                    pose_changed=pose_changed,
                    mode_req=mode_req,
                    buttons_mask=pack_buttons_mask(buttons),
                    source="pico",
                )
                safe_sendto(pkt_pico)
                kb_mode_req = None  # consumed

            # 2) Process & transmit Serial FGP suit stream (if enabled)
            if fgp_input is not None:
                fgp_now_ns = time.monotonic_ns()
                fgp_pose, fgp_cal, fgp_recal, fgp_chg, fgp_hw_ns, fgp_online = fgp_input.sample_packet_fields(fgp_now_ns * 1e-9)
                if fgp_online and not last_fgp_online:
                    print(f"[PC-FE t={elapsed_s:.1f}s] Connected to FGP_mocap server ({fgp_input.url}). Waiting for T-pose tracking...", flush=True)
                elif not fgp_online and last_fgp_online:
                    print(f"[PC-FE t={elapsed_s:.1f}s] FGP_mocap server disconnected.", flush=True)
                last_fgp_online = fgp_online

                if fgp_cal and not last_fgp_cal and fgp_pose is not None:
                    deg = np.degrees(fgp_pose.q)
                    print(f"[PC-FE t={elapsed_s:.1f}s] FGP serial suit tracking READY (seg={fgp_input.segment})! "
                          f"L_knee/R_knee={deg[3]:.1f}/{deg[9]:.1f} | Press 't' (or B) to engage!", flush=True)
                elif not fgp_cal and last_fgp_cal:
                    print(f"[PC-FE t={elapsed_s:.1f}s] FGP tracking paused / re-calibrating.", flush=True)
                last_fgp_cal = fgp_cal

                # Transmit FGP frame whenever FGP server is online OR a PC keyboard command needs delivery in FGP-only mode
                if fgp_online or fgp_recal or kb_mode_req is not None or pico_input is None:
                    seq_fgp += 1
                    pkt_fgp = pack_pose_frame(
                        seq=seq_fgp,
                        pc_tx_ns=fgp_now_ns,
                        hw_source_ns=fgp_hw_ns or fgp_now_ns,
                        pose=fgp_pose,
                        calibrated=fgp_cal,
                        recalibrate_edge=fgp_recal,
                        pose_changed=fgp_chg,
                        mode_req=kb_mode_req,
                        buttons_mask=0,
                        source="fgp",
                    )
                    safe_sendto(pkt_fgp)
    except KeyboardInterrupt:
        return 0
    finally:
        if kb_fd is not None and kb_old_term is not None:
            try:
                termios.tcsetattr(kb_fd, termios.TCSADRAIN, kb_old_term)
            except Exception:
                pass
        sock.close()
        if fgp_input is not None:
            fgp_input.close()
        if client is not None:
            client.close()


if __name__ == "__main__":
    raise SystemExit(main())
