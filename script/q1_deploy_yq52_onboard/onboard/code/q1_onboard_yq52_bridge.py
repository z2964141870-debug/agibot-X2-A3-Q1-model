#!/usr/bin/python3
"""Q1 onboard 500 Hz / 50 Hz YQ-52 controller receiving 864-byte PC frontend frames.

Cable-disconnect safe: SIGHUP-immune in active mode, automatic stand_hold failover if
remote PC UDP pauses >220 ms. Keyboard: p/X stand, v/A pico_tracker, c/Y recalibrate,
q then x within 5 s to confirm damped exit.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import select
import signal
import socket
import sys
import termios
import threading
import time
import tty

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

from q1_kinematics_np import quat_xyzw_to_mat
from q1_onboard_policy import Feedback, Policy, configure_policy_rt, prefer_performance_cores
from q1_runtime_recorder import Q1RuntimeRecorder
from teleop_config import DEFAULT_LIMITS_YAML, load_teleop_limits
from yq52_pure_np_frontend import (
    Q1_JOINT_NAMES, KP_NP, KD_NP, EFF_NP, STATIC_LO_NP, STATIC_HI_NP,
)
from yq52_wire_proto import FRAME_BYTES, unpack_pose_frame

ONBOARD_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_ROOT = ONBOARD_ROOT.parent
REGISTRY_PATH = BUNDLE_ROOT / "models/registry.json"

POLICY_DT = 0.020
HAL_DT = 0.002
PICO_STALE_S = 0.220
STAND = "stand_hold"
TRACK = "pico_tracker"
FGP = "human_smpl"
IMU_TOPIC = "/aima/hal/imu/state"
STATE_TOPIC = "/aima/hal/joint/state"
COMMAND_TOPIC = "/aima/hal/joint/command"
NAME_INDEX = {name: i for i, name in enumerate(Q1_JOINT_NAMES)}
DAMP_KP, DAMP_KD = np.zeros(22, np.float32), np.full(22, 5.0, np.float32)


def resolve_model(model_alias: str | None, onnx_path: Path | None) -> tuple[str, Path, dict]:
    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    models = reg["models"]
    if onnx_path is not None:
        resolved = onnx_path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"ONNX file not found: {resolved}")
        sha = hashlib.sha256(resolved.read_bytes()).hexdigest()
        for alias, entry in models.items():
            if entry["sha256"] == sha:
                return alias, resolved, entry
        raise ValueError(f"ONNX sha256 {sha} is not registered in {REGISTRY_PATH}")

    alias = model_alias or reg["default"]
    if alias not in models:
        raise KeyError(f"Unknown model alias '{alias}', available: {', '.join(models)}")
    entry = models[alias]
    resolved = (BUNDLE_ROOT / "models" / entry["onnx"]).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Registered ONNX missing: {resolved}")
    sha = hashlib.sha256(resolved.read_bytes()).hexdigest()
    if sha != entry["sha256"]:
        raise ValueError(f"SHA256 mismatch for {alias}: expected {entry['sha256']}, got {sha}")
    return alias, resolved, entry


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=DEFAULT_LIMITS_YAML,
                        help=f"Teleop limits YAML config (default {DEFAULT_LIMITS_YAML})")
    parser.add_argument("--model", default=None, help="Model alias from models/registry.json (default active)")
    parser.add_argument("--onnx", type=Path, default=None, help="Explicit ONNX path (must match registry sha256)")
    parser.add_argument("--threads", type=int, default=None, help="ORT intra_op threads (default 1)")
    parser.add_argument("--vel-ema-alpha", type=float, default=None,
                        help="Override onboard_policy_and_safety.vel_ema_alpha from teleop_limits.yaml")
    parser.add_argument("--target-ema-alpha", type=float, default=None,
                        help="Override onboard_policy_and_safety.target_ema_alpha from teleop_limits.yaml")
    parser.add_argument("--max-ramp-steps", type=int, default=None,
                        help="Override onboard_policy_and_safety.max_ramp_steps (1..10) from teleop_limits.yaml")
    parser.add_argument("--readonly", action="store_true", help="Run inference with no HAL command publisher")
    parser.add_argument("--stand-start", action="store_true", help="Prepare a standing reference from HAL feedback")
    parser.add_argument("--duration", type=float, help="Positive seconds, ONLY allowed with --readonly")
    parser.add_argument("--exit-passive", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--pico-udp-port", type=int, default=19878)
    parser.add_argument("--bind-ip", default="0.0.0.0")
    parser.add_argument("--record-dir", type=Path,
                        default=ONBOARD_ROOT / time.strftime("logs/real_yq52_onboard_%Y%m%d_%H%M%S"))
    parser.add_argument("--com-support-guard", action="store_true")
    parser.add_argument("--allow-bare-tty", action="store_true", help="Allow active launch outside tmux")
    args = parser.parse_args(argv)
    if args.exit_passive:
        parser.error("--exit-passive is prohibited")
    if args.duration is not None and (not args.readonly or not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration requires --readonly and a finite positive value")
    if not 1 <= args.pico_udp_port <= 65535:
        parser.error("UDP port must be 1..65535")
    try:
        args.teleop_limits = load_teleop_limits(args.config)
    except Exception as exc:
        parser.error(str(exc))
    ob_cfg = args.teleop_limits["onboard_policy_and_safety"]
    if args.vel_ema_alpha is None:
        args.vel_ema_alpha = float(ob_cfg["vel_ema_alpha"])
    if args.target_ema_alpha is None:
        args.target_ema_alpha = float(ob_cfg["target_ema_alpha"])
    if args.max_ramp_steps is None:
        args.max_ramp_steps = int(ob_cfg["max_ramp_steps"])
    args.stale_s = float(ob_cfg["cable_unplug_failover_ms"]) * 1e-3
    args.v52_max_tilt_rad = math.radians(float(ob_cfg["v52_emergency_ref_tilt_max_deg"]))
    if not (0.0 < args.vel_ema_alpha <= 1.0 and 0.0 < args.target_ema_alpha <= 1.0):
        parser.error("EMA alphas must be in (0, 1]")
    args.max_ramp_steps = max(1, min(10, args.max_ramp_steps))
    args.run_duration = args.duration if args.readonly else None
    return args


def start_recorder(path, metadata, *, skip_streams=()):
    base = Path(path).expanduser().resolve()
    allowed_roots = (ONBOARD_ROOT.resolve(), BUNDLE_ROOT.resolve())
    if not any(r in base.parents for r in allowed_roots):
        raise ValueError("Record directory must be inside this deployment bundle")
    index = 1
    while True:
        directory = base if index == 1 else base.with_name(f"{base.name}_run{index:02d}")
        recorder = Q1RuntimeRecorder(directory, metadata, skip_streams=skip_streams)
        try:
            recorder.start()
            return recorder
        except FileExistsError:
            index += 1


def next_deadline(deadline, now, period):
    deadline += period
    return now + period if deadline - now < 0.5 * period else deadline


def valid_feedback(fb, now):
    return fb is not None and fb.stamp_ns > 0 and now <= min(fb.imu_s, fb.joint_s) + 0.080


def project_command(target, fb, previous):
    center = fb.q + (KD_NP / KP_NP) * fb.qd
    radius = (EFF_NP - np.float32(3e-5)) / KP_NP
    lo = np.maximum(np.maximum(STATIC_LO_NP, previous - 0.20), center - radius)
    hi = np.minimum(np.minimum(STATIC_HI_NP, previous + 0.20), center + radius)
    if np.any(lo > hi) or not np.isfinite(target).all():
        raise ValueError("No feasible 500 Hz target")
    return np.clip(target, lo, hi)


class RemotePoseReceiver:
    """Tracks freshness, calibration flag, and latest projected reference from PC UDP frames."""

    def __init__(self, *, stale_s: float = PICO_STALE_S) -> None:
        self.stale_s = float(stale_s)
        self.last_pose = None
        self.calibrated = False
        self.last_valid_pose_s = -math.inf
        self.last_rx_s = -math.inf
        self.last_seq = -1

    def reset(self) -> None:
        self.last_pose = None
        self.calibrated = False
        self.last_valid_pose_s = -math.inf

    def fresh(self, now: float) -> bool:
        return self.last_pose is not None and now < self.last_valid_pose_s + self.stale_s

    def sample(self, now: float):
        if not self.fresh(now) or not self.calibrated:
            return None
        return self.last_pose


class Runtime:
    """50 Hz policy + 500 Hz HAL ramp controller with automatic cable-disconnect stand_hold."""

    def __init__(self, *, onnx: Path, stand_start=False, com_support_guard=False,
                 threads=None, recorder=None, publish=None, readonly=False,
                 external_hal=False, log=print, vel_ema_alpha: float = 0.80,
                 target_ema_alpha: float = 0.80, max_ramp_steps: int = 10,
                 stale_s: float = PICO_STALE_S, v52_max_tilt_rad: float = 0.5585):
        self.stale_s = float(stale_s)
        self.policy = Policy(onnx, stand_start, com_support_guard, threads=threads,
                             vel_ema_alpha=vel_ema_alpha, target_ema_alpha=target_ema_alpha,
                             v52_max_tilt_rad=v52_max_tilt_rad)
        self.max_ramp_steps = max(1, min(10, max_ramp_steps))
        self.recorder, self.publish = recorder, publish
        self.readonly, self.external_hal, self.log = readonly, external_hal, log
        if not readonly and not external_hal and publish is None:
            raise ValueError("Active controller requires a command sink")
        self.pico = RemotePoseReceiver(stale_s=self.stale_s)
        self.fgp = RemotePoseReceiver(stale_s=self.stale_s)
        self.mode = STAND
        self.last_switch = -math.inf
        self.exit_until = -math.inf
        self.buttons = {}
        self.stop_reason = None
        self.lock = threading.Lock()
        self.target = self.desired = self.ramp_start = None
        self.active_ramp_steps = self.substep = 0
        self.next_policy_tick = None
        self.est_compute_s = 0.004
        self.last_cmd_stamp_ns = self.sequence = 0
        self.last_feedback = None
        self.sent_active_command = False
        self.closed = False
        self.events = []

    @property
    def standing_up(self):
        return self.policy.standing_up

    @property
    def calibrated(self):
        return self.fgp.calibrated if self.mode == FGP else self.pico.calibrated

    def active_pose(self, now: float):
        if self.mode == FGP:
            return self.fgp.sample(now)
        return self.pico.sample(now)

    @property
    def policy_ticks(self):
        return self.policy.ticks

    def _record(self, stream, **fields):
        if self.recorder is not None:
            self.recorder.record(stream, fields)

    def _notice(self, message):
        self.log(message)
        self.events = (self.events + [message])[-32:]

    def _hold(self, now, reason):
        if self.mode != STAND:
            self.mode = STAND
            self._notice(f"{reason} -> {STAND}")
        self.last_switch = now

    def key(self, key, now):
        if self.stop_reason:
            return
        if key == "p":
            self._hold(now, "stand requested")
        elif key == "c":
            self._hold(now, "recalibration")
            self.pico.reset()
            self._notice("Stand upright and still for at least 1.2 s to recalibrate PICO.")
        elif key == "t":
            if self.mode == FGP:
                return
            if now < self.exit_until:
                reason = "exit armed"
            elif self.standing_up or not self.policy_ticks:
                reason = "standing startup unfinished"
            elif now - self.fgp.last_rx_s >= self.stale_s:
                reason = "PC FGP link stale"
            elif not self.fgp.calibrated:
                reason = "FGP suit waiting T-pose tracking (http://127.0.0.1:8090/viewer)"
            elif not self.fgp.fresh(now):
                reason = "stale FGP body"
            elif now - self.last_switch < 0.25:
                reason = "0.25 s debounce"
            else:
                self.mode = FGP
                self.last_switch = now
                self._notice("Engaged human_smpl (FGP suit)")
                return
            self._notice(f"Refused human_smpl ({reason})")
        elif key == "v":
            if self.mode == TRACK:
                return
            if now < self.exit_until:
                reason = "exit armed"
            elif self.standing_up or not self.policy_ticks:
                reason = "standing startup unfinished"
            elif now - self.pico.last_rx_s >= self.stale_s:
                reason = "PC link stale"
            elif not self.calibrated:
                reason = "PICO calibrating (hold upright 1.2s)"
            elif not self.pico.fresh(now):
                reason = "stale PICO body"
            elif now - self.last_switch < 0.25:
                reason = "0.25 s debounce"
            else:
                self.mode = TRACK
                self.last_switch = now
                self._notice("Engaged pico_tracker")
                return
            self._notice(f"Refused pico_tracker ({reason})")
        elif key == "q":
            self._hold(now, "exit armed")
            self.exit_until = now + 5.0
            self._notice("Confirm the gantry/spotter physically holds Q1, then press keyboard x within 5 s.")
        elif key == "x":
            if now < self.exit_until:
                self.stop_reason = "confirmed_exit"
            else:
                self._notice("Ignored keyboard x outside the q confirmation window.")

    def wire_packet(self, pkt: dict, now: float):
        if not isinstance(pkt, dict) or self.stop_reason:
            return
        src = pkt.get("source", "pico")
        rx = self.fgp if src == "fgp" else self.pico
        seq = int(pkt.get("seq", -1))
        if seq >= 0 and seq <= rx.last_seq:
            return
        rx.last_seq = seq
        rx.last_rx_s = now

        buttons = pkt.get("buttons", {})
        rising = set()
        if src == "pico":
            rising = {k for k in "abxy" if buttons.get(k) is True and not self.buttons.get(k)}
            self.buttons = {k: buttons.get(k) is True for k in "abxy"}

        recalibrate = bool(pkt.get("recalibrate_edge")) or ("y" in rising)
        mode_req = pkt.get("mode_request")
        hold = ("x" in rising) or (mode_req == STAND)

        if src == "fgp":
            if recalibrate:
                self.fgp.reset()
                if self.mode == FGP:
                    self._hold(now, "FGP recalibration")
            elif hold:
                self.key("p", now)
        else:
            if recalibrate:
                self.key("c", now)
            elif hold:
                self.key("p", now)

        was_ready = rx.calibrated
        cal = bool(pkt.get("calibrated", False))
        has_pose = bool(pkt.get("has_pose", False)) and pkt.get("pose") is not None
        if has_pose and cal:
            rx.last_pose = pkt["pose"]
            rx.last_valid_pose_s = now
            rx.calibrated = True
            if not was_ready:
                if src == "fgp":
                    self._notice("FGP suit tracking ready. Press t (or B) to engage.")
                else:
                    self._notice("PICO neutral ready. Press A or v to engage.")
        else:
            rx.calibrated = cal
            if was_ready and not cal:
                if src == "fgp" and self.mode == FGP:
                    self._hold(now, "FGP session/T-pose changed")
                elif src != "fgp" and self.mode == TRACK:
                    self._hold(now, "PICO session changed")

        if not (recalibrate or hold or self.buttons.get("x") or self.buttons.get("y")):
            if ("b" in rising) or (mode_req == FGP):
                self.key("t", now)
            elif ("a" in rising) or (mode_req == TRACK):
                self.key("v", now)

        self._record(
            "fgp" if src == "fgp" else "pico_tracker",
            seq=seq,
            arrival_s=now,
            pc_tx_ns=pkt.get("pc_tx_ns"),
            hw_source_ns=pkt.get("hw_source_ns"),
            has_pose=has_pose,
            calibrated=rx.calibrated,
            mode=self.mode,
        )

    def check_pico(self, now):
        ms = round(self.stale_s * 1000.0)
        if self.mode == TRACK and (not self.pico.fresh(now) or not self.pico.calibrated):
            self._hold(now, f"PC link / PICO timeout (>{ms} ms)")
        elif self.mode == FGP and (not self.fgp.fresh(now) or not self.fgp.calibrated):
            self._hold(now, f"PC link / FGP timeout (>{ms} ms)")

    def ramp_steps(self, tick_wake_s: float, finished: float) -> int:
        # Both publications follow inference. Estimate the next one's offset from its tick.
        compute_s = min(max(finished - tick_wake_s, 0.0), 0.012)
        self.est_compute_s += 0.3 * (compute_s - self.est_compute_s)
        if self.next_policy_tick <= finished:
            self.next_policy_tick = finished + POLICY_DT
            return self.max_ramp_steps
        rem_to_next_pub = (self.next_policy_tick + self.est_compute_s) - finished
        return max(1, min(self.max_ramp_steps, round(rem_to_next_pub / HAL_DT)))

    def policy_tick(self, fb, now, *, clock=None):
        self.check_pico(now)
        if self.next_policy_tick is None:
            self.next_policy_tick = now
        if now + 1e-9 < self.next_policy_tick or self.stop_reason:
            return
        self.next_policy_tick = next_deadline(self.next_policy_tick, now, POLICY_DT)
        if not valid_feedback(fb, now):
            return
        start = time.perf_counter_ns()
        pose = self.active_pose(now)
        with self.lock:
            previous = self.target if self.target is not None else fb.q
        starting = self.standing_up
        desired = self.policy.evaluate(fb, previous, self.mode, pose)
        if not np.isfinite(desired).all():
            raise FloatingPointError("Nonfinite actuator target")
        finished = now if clock is None else clock()
        steps = self.ramp_steps(now, finished)
        with self.lock:
            if self.target is None:
                self.target = fb.q.copy()
            self.ramp_start = self.target
            self.desired = desired
            self.substep = 0
            self.active_ramp_steps = steps
        self._record(
            "policy_50hz",
            sample_monotonic_ns=round(now * 1e9),
            mode=self.mode,
            step=self.policy_ticks,
            stand_start=starting,
            stand_status=self.policy.stand_status if starting else None,
            R_imu=fb.R,
            q=fb.q,
            qd=fb.qd,
            omega_body=fb.omega,
            prev_hal_target=previous,
            desired_target=desired,
            action=self.policy.raw,
            bridge=self.policy.telemetry,
            calibrated=self.calibrated,
            pico_fresh=self.pico.fresh(now),
            reference_q=self.policy.references.last.q,
            active_ramp_steps=steps,
            ort_ms=self.policy.ort_ms,
            total_ms=(time.perf_counter_ns() - start) * 1e-6,
            events=self.events,
        )
        self.events = []

    def _send(self, target, kp, kd, *, damping=False):
        fb = self.last_feedback
        stamp = max(fb.stamp_ns, self.last_cmd_stamp_ns + 1)
        self.last_cmd_stamp_ns = stamp
        self.publish(target, kp, kd, stamp)
        if not damping:
            self.sent_active_command = True
        self._record(
            "command_500hz",
            send_monotonic_ns=time.monotonic_ns(),
            hal_stamp_ns=stamp,
            sequence=self.sequence,
            mode="damping" if damping else self.mode,
            target=target,
            desired_target=self.desired,
            stiffness=kp,
            damping=kd,
        )
        self.sequence += 1

    def sender_tick(self, fb, now):
        if self.stop_reason:
            return
        if not valid_feedback(fb, now):
            if self.sent_active_command:
                self.stop_reason = "feedback_stale"
                self.damp()
            return
        self.last_feedback = fb
        self._record(
            "state_500hz",
            sample_monotonic_ns=round(now * 1e9),
            mode=self.mode,
            imu_rotation=fb.R,
            omega_body=fb.omega,
            q=fb.q,
            qd=fb.qd,
            effort=fb.effort,
            joint_state_sequence=getattr(fb.header, "sequence", None),
            hal_stamp_ns=fb.stamp_ns,
        )
        with self.lock:
            if self.desired is None:
                return
            self.substep = min(self.active_ramp_steps, self.substep + 1)
            alpha = self.substep / self.active_ramp_steps
            ramp = (1.0 - alpha) * self.ramp_start + alpha * self.desired
            self.target = project_command(ramp, fb, self.target)
        if not self.readonly and not self.stop_reason:
            self._send(self.target, KP_NP, KD_NP)

    def tick(self, fb, now):
        self.policy_tick(fb, now)
        self.sender_tick(fb, now)

    def damp(self):
        if self.readonly or self.external_hal or not self.sent_active_command:
            return
        self.sent_active_command = False
        failures = []
        for i in range(5):
            if i:
                time.sleep(HAL_DT)
            try:
                self._send(self.target, DAMP_KP, DAMP_KD, damping=True)
            except Exception as exc:
                failures.append(exc)
        if failures:
            raise RuntimeError(f"{len(failures)} damping publications failed") from failures[0]

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.stop_reason = self.stop_reason or "shutdown"
        try:
            self.damp()
        finally:
            if self.recorder is not None:
                self.recorder.close(stop_reason=self.stop_reason)


class OnboardBinaryUDP:
    """Receives 864-byte binary YQ52 frames sent by the PC frontend."""

    def __init__(self, bind_ip: str, port: int):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.bind((bind_ip, port))
            self.sock.setblocking(False)
        except BaseException:
            self.sock.close()
            raise

    def drain(self, runtime: Runtime, clock=time.monotonic) -> int:
        count = 0
        for _ in range(16):
            try:
                data = self.sock.recv(2048)
            except BlockingIOError:
                break
            if len(data) != FRAME_BYTES:
                continue
            now = clock()
            pkt = unpack_pose_frame(data, make_pose=True)
            if pkt is None:
                continue
            runtime.wire_packet(pkt, now)
            count += 1
        return count

    def close(self):
        self.sock.close()


class HalCppClient:
    """Zero-GIL C++17 rclcpp 500 Hz HAL engine wrapper loaded via ctypes."""

    _F32_PTR = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")

    def __init__(self) -> None:
        so_path = ONBOARD_ROOT / "code/libyq52_hal_cpp.so"
        if not so_path.is_file():
            raise FileNotFoundError(f"Missing C++ HAL library {so_path}; run bash onboard/build_hal_cpp.sh")
        lib = ctypes.CDLL(str(so_path))
        self.lib = lib

        lib.yq52_hal_start.argtypes = [
            ctypes.c_int, ctypes.c_char_p,
            self._F32_PTR, self._F32_PTR, self._F32_PTR, self._F32_PTR, self._F32_PTR,
        ]
        lib.yq52_hal_start.restype = ctypes.c_int

        lib.yq52_hal_get_snapshot.argtypes = [
            self._F32_PTR, self._F32_PTR, self._F32_PTR, self._F32_PTR, self._F32_PTR,
            self._F32_PTR, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]
        lib.yq52_hal_get_snapshot.restype = ctypes.c_int

        lib.yq52_hal_set_target.argtypes = [self._F32_PTR, ctypes.c_int, ctypes.c_char_p]
        lib.yq52_hal_set_target.restype = ctypes.c_int

        lib.yq52_hal_get_stats.argtypes = [
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        lib.yq52_hal_get_stats.restype = None
        lib.yq52_hal_get_diag.argtypes = [
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        lib.yq52_hal_get_diag.restype = None
        lib.yq52_hal_get_trigger.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)]
        lib.yq52_hal_get_trigger.restype = None
        lib.yq52_hal_damp_and_stop.argtypes = []
        lib.yq52_hal_damp_and_stop.restype = None

        self._R = np.empty((3, 3), dtype=np.float32)
        self._omega = np.empty(3, dtype=np.float32)
        self._q = np.empty(22, dtype=np.float32)
        self._qd = np.empty(22, dtype=np.float32)
        self._eff = np.empty(22, dtype=np.float32)
        self._tgt = np.empty(22, dtype=np.float32)
        self._has_tgt = ctypes.c_int(0)
        self._stamp = ctypes.c_int64(0)
        self._imu_age = ctypes.c_double(0.0)
        self._joint_age = ctypes.c_double(0.0)

    def start(self, *, readonly: bool, log_dir: str) -> None:
        rc = self.lib.yq52_hal_start(
            1 if readonly else 0,
            log_dir.encode("utf-8"),
            np.ascontiguousarray(STATIC_LO_NP, np.float32),
            np.ascontiguousarray(STATIC_HI_NP, np.float32),
            np.ascontiguousarray(KP_NP, np.float32),
            np.ascontiguousarray(KD_NP, np.float32),
            np.ascontiguousarray(EFF_NP, np.float32),
        )
        if rc != 0:
            raise RuntimeError(f"yq52_hal_start failed rc={rc}")

    def snapshot(self, now: float) -> tuple[Feedback | None, np.ndarray | None]:
        valid = self.lib.yq52_hal_get_snapshot(
            self._R.ravel(), self._omega, self._q, self._qd, self._eff,
            self._tgt, ctypes.byref(self._has_tgt), ctypes.byref(self._stamp),
            ctypes.byref(self._imu_age), ctypes.byref(self._joint_age),
        )
        if not valid:
            return None, None
        fb = Feedback(
            self._R.copy(),
            self._omega.copy(),
            self._q.copy(),
            self._qd.copy(),
            int(self._stamp.value),
            now - float(self._imu_age.value),
            now - float(self._joint_age.value),
            self._eff.copy(),
            None,
        )
        cur_tgt = self._tgt.copy() if self._has_tgt.value else None
        return fb, cur_tgt

    def set_target(self, desired: np.ndarray, ramp_steps: int, mode_name: str) -> None:
        rc = self.lib.yq52_hal_set_target(
            np.ascontiguousarray(desired, np.float32),
            int(ramp_steps),
            mode_name.encode("utf-8"),
        )
        if rc != 0:
            raise RuntimeError(f"yq52_hal_set_target failed rc={rc}")

    def stats(self) -> dict[str, int]:
        s_cnt, c_cnt, d_cnt = ctypes.c_int64(), ctypes.c_int64(), ctypes.c_int64()
        i_rx, j_rx = ctypes.c_int64(), ctypes.c_int64()
        wd, oob = ctypes.c_int(), ctypes.c_int()
        self.lib.yq52_hal_get_stats(
            ctypes.byref(s_cnt), ctypes.byref(c_cnt), ctypes.byref(d_cnt),
            ctypes.byref(i_rx), ctypes.byref(j_rx), ctypes.byref(wd), ctypes.byref(oob),
        )
        return {
            "state_500hz_cpp": int(s_cnt.value),
            "command_500hz_cpp": int(c_cnt.value),
            "damping_cpp": int(d_cnt.value),
            "imu_rx": int(i_rx.value),
            "joint_rx": int(j_rx.value),
            "watchdog_tripped": int(wd.value),
            "pd_oob_cpp": int(oob.value),
        }

    def diag(self) -> dict:
        sc, ij, ia_us, ja_us = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        self.lib.yq52_hal_get_diag(ctypes.byref(sc), ctypes.byref(ij), ctypes.byref(ia_us), ctypes.byref(ja_us))
        names = {0: "none", 1: "feedback_stale", 2: "infeasible_target", 3: "policy_stale"}
        diag = {
            "stop_code": int(sc.value),
            "stop_code_name": names.get(int(sc.value), f"code_{sc.value}"),
            "infeasible_joint": int(ij.value),
            "max_imu_age_ms": round(float(ia_us.value) / 1000.0, 2),
            "max_joint_age_ms": round(float(ja_us.value) / 1000.0, 2),
        }

        if sc.value == 2:
            fields = ("trig_q", "trig_qd", "trig_prev", "trig_req", "trig_lo", "trig_hi")
            values, substep = (ctypes.c_float * len(fields))(), ctypes.c_int()
            self.lib.yq52_hal_get_trigger(values, ctypes.byref(substep))
            diag.update(zip(fields, values))
            diag["trig_substep"] = substep.value
        return diag

    def damp_and_stop(self) -> None:
        self.lib.yq52_hal_damp_and_stop()


def run_live(args, alias: str, onnx_path: Path, model_entry: dict):
    prefer_performance_cores()
    keyboard = sys.stdin.fileno() if sys.stdin.isatty() else None
    originals = {}
    stop_flag = [False]
    runtime = recorder = udp = settings = hal = None

    def request_stop(signum, _frame):
        stop_flag[0] = True
        if runtime is not None:
            runtime.stop_reason = runtime.stop_reason or f"signal_{signum}"

    hal = HalCppClient()
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            originals[sig] = signal.signal(sig, request_stop)
        if not args.readonly:
            originals[signal.SIGHUP] = signal.signal(signal.SIGHUP, signal.SIG_IGN)
        else:
            originals[signal.SIGHUP] = signal.signal(signal.SIGHUP, request_stop)

        udp = OnboardBinaryUDP(args.bind_ip, args.pico_udp_port)
        recorder = start_recorder(
            args.record_dir,
            {
                "mode": "onboard_split_b_cpp_hal",
                "model_alias": alias,
                "model_entry": model_entry,
                "onnx": str(onnx_path),
                "readonly": args.readonly,
                "stand_start": args.stand_start,
                "pico_udp_port": args.pico_udp_port,
                "com_support_guard": args.com_support_guard,
                "run_duration": args.run_duration,
                "vel_ema_alpha": args.vel_ema_alpha,
                "target_ema_alpha": args.target_ema_alpha,
                "max_ramp_steps": args.max_ramp_steps,
                "stale_s": args.stale_s,
                "teleop_limits_path": str(Path(args.config).resolve()),
                "teleop_limits": args.teleop_limits,
            },
            skip_streams=("state_500hz", "command_500hz"),
        )
        runtime = Runtime(
            onnx=onnx_path,
            stand_start=args.stand_start,
            com_support_guard=args.com_support_guard,
            threads=args.threads,
            vel_ema_alpha=args.vel_ema_alpha,
            target_ema_alpha=args.target_ema_alpha,
            max_ramp_steps=args.max_ramp_steps,
            stale_s=args.stale_s,
            v52_max_tilt_rad=args.v52_max_tilt_rad,
            recorder=recorder,
            readonly=args.readonly,
            external_hal=True,
            log=lambda s: print(s, flush=True),
        )
        runtime.policy.warmup(3)
        hal.start(readonly=args.readonly, log_dir=str(recorder.directory))
        configure_policy_rt(7, 60)

        # Wait for FastDDS participant discovery to settle (continuous <20ms IMU+Joint for >=0.6s after >=1.2s)
        settle_t0 = time.monotonic()
        cont_good_t0 = None
        while not stop_flag[0]:
            now_s = time.monotonic()
            if args.run_duration is not None and now_s - settle_t0 >= args.run_duration:
                runtime.stop_reason = "readonly_duration"
                break
            udp.drain(runtime)
            fb_s, _ = hal.snapshot(now_s)
            if fb_s is not None and (now_s - fb_s.imu_s) < 0.020 and (now_s - fb_s.joint_s) < 0.020:
                if cont_good_t0 is None:
                    cont_good_t0 = now_s
                if (now_s - settle_t0) >= 1.2 and (now_s - cont_good_t0) >= 0.6:
                    st_s = hal.stats()
                    print(
                        f"Q1 HAL FastDDS settled (imu_rx={st_s['imu_rx']}, joint_rx={st_s['joint_rx']}, "
                        f"state_500hz={st_s['state_500hz_cpp']}); starting control.",
                        flush=True,
                    )
                    break
            else:
                cont_good_t0 = None
            time.sleep(0.005)

        if keyboard is not None:
            settings = termios.tcgetattr(keyboard)
            termios.tcflush(keyboard, termios.TCIFLUSH)
            tty.setcbreak(keyboard)
        print(
            f"Q1 ONBOARD ({alias} | {model_entry['schema']} | sha={model_entry['sha256'][:12]} | "
            f"vel_ema={args.vel_ema_alpha:.2f} tgt_ema={args.target_ema_alpha:.2f} ramp={args.max_ramp_steps}) | "
            f"readonly={args.readonly} | C++_HAL=500Hz | UDP {args.bind_ip}:{args.pico_udp_port} | logs={recorder.directory}",
            flush=True,
        )
        print("p/X stand, t/B FGP suit, v/A PICO, c/Y recalibrate. Support robot before keyboard q then x.", flush=True)
        if keyboard is None and not args.readonly:
            raise RuntimeError("Active operation needs an interactive terminal (use tmux/screen!) for q and x")

        started = time.monotonic()
        runtime.next_policy_tick = started
        gc.collect()
        gc.disable()
        while not stop_flag[0] and not runtime.stop_reason:
            now = time.monotonic()
            if args.run_duration is not None and now - started >= args.run_duration:
                runtime.stop_reason = "readonly_duration"
                break
            st = hal.stats()
            if not args.readonly and st["watchdog_tripped"]:
                dg = hal.diag()
                jidx = dg.get("infeasible_joint", -1)
                jname = Q1_JOINT_NAMES[jidx] if 0 <= jidx < len(Q1_JOINT_NAMES) else None
                runtime.stop_reason = f"infeasible_target({jname})" if dg.get("stop_code") == 2 and jname else dg.get("stop_code_name", "feedback_stale")
                break

            runtime.check_pico(now)
            udp.drain(runtime)
            if keyboard is not None:
                try:
                    if select.select([keyboard], [], [], 0)[0]:
                        raw_keys = os.read(keyboard, 32)
                        if not raw_keys:
                            keyboard = None
                        else:
                            for key in raw_keys.decode("ascii", errors="ignore").lower():
                                runtime.key(key, time.monotonic())
                except OSError:
                    keyboard = None

            now = time.monotonic()
            if now + 1e-9 >= runtime.next_policy_tick and not runtime.stop_reason:
                runtime.next_policy_tick = next_deadline(runtime.next_policy_tick, now, POLICY_DT)
                fb, cur_target = hal.snapshot(now)
                if fb is not None:
                    tick_start = time.perf_counter_ns()
                    pose = runtime.active_pose(now)
                    previous = cur_target if cur_target is not None else fb.q
                    starting = runtime.standing_up
                    desired = runtime.policy.evaluate(fb, previous, runtime.mode, pose)
                    if not np.isfinite(desired).all():
                        raise FloatingPointError("Nonfinite actuator target")
                    steps = runtime.ramp_steps(now, time.monotonic())
                    hal.set_target(desired, steps, runtime.mode)
                    runtime._record(
                        "policy_50hz",
                        sample_monotonic_ns=round(now * 1e9),
                        mode=runtime.mode,
                        step=runtime.policy_ticks,
                        stand_start=starting,
                        stand_status=runtime.policy.stand_status if starting else None,
                        R_imu=fb.R,
                        q=fb.q,
                        qd=fb.qd,
                        omega_body=fb.omega,
                        prev_hal_target=previous,
                        desired_target=desired,
                        action=runtime.policy.raw,
                        bridge=runtime.policy.telemetry,
                        calibrated=runtime.calibrated,
                        pico_fresh=runtime.pico.fresh(now),
                        fgp_fresh=runtime.fgp.fresh(now),
                        reference_q=runtime.policy.references.last.q,
                        active_ramp_steps=steps,
                        ort_ms=runtime.policy.ort_ms,
                        total_ms=(time.perf_counter_ns() - tick_start) * 1e-6,
                        events=runtime.events,
                    )
                    runtime.events = []

            rem_sleep = runtime.next_policy_tick - time.monotonic()
            if rem_sleep > 0:
                time.sleep(min(rem_sleep, 0.002))
    except BaseException:
        if runtime is not None:
            runtime.stop_reason = runtime.stop_reason or "bridge_error"
        raise
    finally:
        gc.enable()
        cpp_stats = {}
        cpp_diag = {}
        try:
            hal.damp_and_stop()
            cpp_stats = hal.stats()
            cpp_diag = hal.diag()
        finally:
            try:
                if settings is not None:
                    termios.tcsetattr(keyboard, termios.TCSADRAIN, settings)
            finally:
                try:
                    if runtime is not None:
                        runtime.close()
                        sum_p = recorder.directory / "summary.json"
                        if sum_p.is_file() and cpp_stats:
                            sdata = json.loads(sum_p.read_text(encoding="utf-8"))
                            sdata["cpp_hal_stats"] = cpp_stats
                            sdata["cpp_hal_diag"] = cpp_diag
                            sum_p.write_text(json.dumps(sdata, indent=2) + "\n", encoding="utf-8")
                        print(
                            f"Q1 stopped ({runtime.stop_reason}) | policy_ticks={runtime.policy_ticks} "
                            f"cpp_state_500hz={cpp_stats.get('state_500hz_cpp', 0)} "
                            f"cpp_cmd_500hz={cpp_stats.get('command_500hz_cpp', 0)} "
                            f"cpp_damp={cpp_stats.get('damping_cpp', 0)} "
                            f"diag={cpp_diag} "
                            f"dropped={dict(recorder.dropped)}",
                            flush=True,
                        )
                    elif recorder is not None:
                        recorder.close(stop_reason="startup_failed")
                finally:
                    if udp is not None:
                        udp.close()
                    for sig, original in originals.items():
                        signal.signal(sig, original)
    return 0 if runtime.stop_reason in ("confirmed_exit", "readonly_duration", "signal_2") else 1


def main(argv=None):
    args = parse_args(argv)
    alias, onnx_path, model_entry = resolve_model(args.model, args.onnx)
    return run_live(args, alias, onnx_path, model_entry)


if __name__ == "__main__":
    raise SystemExit(main())
