#!/usr/bin/env python3
"""Offline verification suite for Q1 Architecture B (Gates 1-3)."""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
import onnxruntime as ort

BUNDLE = Path(__file__).resolve().parents[1]
ONBOARD = BUNDLE / "onboard"
PICO_BUNDLE = Path("/home/yu/projects/Q1_deploy/q1_deploy_yq52_pico")
YUANQI_SCRIPTS = Path("/home/yu/projects/yuanqi/scripts")
RECORDING = Path(
    "/home/yu/projects/SuperMimicHP/runs/HPMIMIC_BFM_Q1/v4_morphmimic_q1"
    "/q1_deploy_bfm2_v5_2_eng6_jittor/logs/real_bfm2_v5_20261209_205722_run02/pico_tracker.jsonl"
)

sys.path[:0] = [str(ONBOARD / "code"), str(BUNDLE / "pc")]


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def run_gate1() -> dict:
    reg_p = BUNDLE / "models/registry.json"
    reg = json.loads(reg_p.read_text(encoding="utf-8"))
    models = reg["models"]
    require(reg["default"] in models and len(models) >= 8, f"Expected at least 8 models with a registered default, got {list(models)}")
    require(
        reg["default"] == "yq52_s2_ema",
        f"GOLDEN BASELINE LOCK VIOLATION: registry.json default must be 'yq52_s2_ema', got '{reg['default']}'",
    )

    # Golden frontend lock: verify pure v5.2 waist-bow unlocked (no eng6 pitch_guard / fgp_auto_debias)
    from pc_pico_frontend_sender import PicoV52Input, FGPV52Input
    from q1_fgp_smpl_v7 import FGPSMPLStreamV7
    import morphmimic_v4_runtime_np as v52
    import math

    pico_v52 = PicoV52Input()
    fgp_v52 = FGPV52Input("http://127.0.0.1:8090")
    fgp_stream = FGPSMPLStreamV7(0.02)
    require(not pico_v52.pipe.upright_pitch_guard and not pico_v52.pipe.fgp_auto_debias,
            "GOLDEN BASELINE LOCK VIOLATION: PicoV52Input must have upright_pitch_guard=False, fgp_auto_debias=False")
    require(not fgp_v52.stream.v4_pipe.upright_pitch_guard and not fgp_v52.stream.v4_pipe.fgp_auto_debias and not fgp_v52.stream.v4_pipe.fgp_foot_lift_boost,
            "GOLDEN BASELINE LOCK VIOLATION: FGPV52Input must have pure v5.2 flags (guard=False, auto_debias=False, boost=False)")
    require(not fgp_stream.v4_pipe.upright_pitch_guard and not fgp_stream.v4_pipe.fgp_auto_debias,
            "GOLDEN BASELINE LOCK VIOLATION: FGPSMPLStreamV7 default must have guard=False, auto_debias=False")

    # Verify 45-deg straight-leg forward bow yields >= 15 deg Q1 IK pelvis pitch (not clamped to 4-6 deg)
    b14_stand = np.array([
        [0.0, 0.0, 0.90], [0.0, 0.10, 0.88], [0.0, 0.10, 0.48], [0.0, 0.10, 0.06],
        [0.0, -0.10, 0.88], [0.0, -0.10, 0.48], [0.0, -0.10, 0.06], [0.0, 0.0, 1.20],
        [0.0, 0.18, 1.38], [0.0, 0.22, 1.12], [0.0, 0.24, 0.88],
        [0.0, -0.18, 1.38], [0.0, -0.22, 1.12], [0.0, -0.24, 0.88],
    ], dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)
    bow_ang = math.radians(45.0)
    Ry_bow = np.array([[math.cos(bow_ang), 0.0, math.sin(bow_ang)], [0.0, 1.0, 0.0], [-math.sin(bow_ang), 0.0, math.cos(bow_ang)]], dtype=np.float64)
    b14_bow = b14_stand.copy()
    for ui in range(7, 14):
        b14_bow[ui] = b14_stand[0] + Ry_bow @ (b14_stand[ui] - b14_stand[0])
    default_bow_deg = {}
    for label, pipe_test in (("PICO_v52", pico_v52.pipe), ("FGP_v52", fgp_v52.stream.v4_pipe)):
        pipe_test.push_raw(0.0, b14_stand, I3, I3, 0.84, recalibrate=True)
        em = []
        for k in range(1, 20):
            em = pipe_test.push_raw(k * 0.02, b14_bow, I3, Ry_bow, 0.84, recalibrate=False)
        require(bool(em) and em[-1].ik_R is not None, f"{label} bow test failed to emit IK frame")
        bow_pitch_deg = math.degrees(math.asin(np.clip(-float(em[-1].ik_R[2, 0]), -1.0, 1.0)))
        require(bow_pitch_deg >= 15.0, f"{label} straight-leg 45deg bow pitch clamped too low: {bow_pitch_deg:.2f} deg (<15.0 deg)")
        default_bow_deg[label] = bow_pitch_deg

    # Live YAML config contract: PyYAML == zero-dep fallback, live edit changes IK bow & onboard EMA, typo/P0 blocked!
    import teleop_config as tc
    from q1_onboard_yq52_bridge import parse_args as parse_bridge_args

    yaml_text = tc.DEFAULT_LIMITS_YAML.read_text(encoding="utf-8")
    require(tc.load_teleop_limits() == tc.DEFAULT_TELEOP_LIMITS, "teleop_limits.yaml diverged from DEFAULT_TELEOP_LIMITS")
    require(tc._fallback_yaml_load(yaml_text) == tc.DEFAULT_TELEOP_LIMITS, "Built-in zero-dep YAML parser parity failed")

    with tempfile.TemporaryDirectory() as tmp_cfg_d:
        custom_yaml = Path(tmp_cfg_d) / "custom_limits.yaml"
        custom_yaml.write_text(
            "torso_pelvis_orientation:\n"
            "  torso_pitch_max_deg: 32.0\n"
            "  torso_pitch_gain: 0.90\n"
            "  pelvis_pitch_max_deg: 15.0\n"
            "  pelvis_pitch_gain: 0.42\n"
            "pc_pacing_and_calibration:\n"
            "  paced_max_dq_rad_per_tick: 0.16\n"
            "onboard_policy_and_safety:\n"
            "  vel_ema_alpha: 0.65\n"
            "  target_ema_alpha: 0.72\n"
            "  max_ramp_steps: 7\n"
            "  cable_unplug_failover_ms: 185.0\n",
            encoding="utf-8",
        )
        custom_cfg = tc.load_teleop_limits(custom_yaml)
        pico_deeper = PicoV52Input(limits_cfg=custom_cfg)
        require(abs(pico_deeper.emitter.max_dq_rad - 0.16) < 1e-6, "YAML paced_max_dq_rad_per_tick override ignored")
        pico_deeper.pipe.push_raw(0.0, b14_stand, I3, I3, 0.84, recalibrate=True)
        for k in range(1, 20):
            em_d = pico_deeper.pipe.push_raw(k * 0.02, b14_bow, I3, Ry_bow, 0.84, recalibrate=False)
        deep_bow_deg = math.degrees(math.asin(np.clip(-float(em_d[-1].ik_R[2, 0]), -1.0, 1.0)))
        require(
            deep_bow_deg >= default_bow_deg["PICO_v52"] + 4.5,
            f"Editing teleop_limits.yaml failed to increase waist bow ({default_bow_deg['PICO_v52']:.2f} -> {deep_bow_deg:.2f} deg)",
        )
        b_args = parse_bridge_args(["--config", str(custom_yaml)])
        require(
            abs(b_args.vel_ema_alpha - 0.65) < 1e-6
            and abs(b_args.target_ema_alpha - 0.72) < 1e-6
            and b_args.max_ramp_steps == 7
            and abs(b_args.stale_s - 0.185) < 1e-6,
            "Onboard bridge failed to apply teleop_limits.yaml values",
        )

        bad_typo = Path(tmp_cfg_d) / "bad_typo.yaml"
        bad_typo.write_text("torso_pelvis_orientation:\n  torso_pitch_max_degg: 30.0\n", encoding="utf-8")
        typo_caught = False
        try:
            tc.load_teleop_limits(bad_typo)
        except KeyError:
            typo_caught = True
        require(typo_caught, "Unknown typo key in teleop_limits.yaml was NOT caught!")

        bad_p0 = Path(tmp_cfg_d) / "bad_p0.yaml"
        bad_p0.write_text("hardware_p0_readonly:\n  hal_500hz_max_step_rad_per_2ms: 0.50\n", encoding="utf-8")
        p0_caught = False
        try:
            tc.load_teleop_limits(bad_p0)
        except ValueError:
            p0_caught = True
        require(p0_caught, "Mutation of hardware_p0_readonly was NOT blocked!")

    model_checks = {}
    rng = np.random.default_rng(1)
    probe_yq = {
        "obs_history": rng.normal(size=(1, 10, 72)).astype(np.float32),
        "goal610": rng.normal(size=(1, 610)).astype(np.float32),
        "feedback166": rng.normal(size=(1, 166)).astype(np.float32),
    }
    probe_v52 = {
        "obs_history": probe_yq["obs_history"],
        "motion_goal_530": rng.normal(size=(1, 530)).astype(np.float32),
    }
    for alias, entry in models.items():
        op = BUNDLE / "models" / entry["onnx"]
        mp = BUNDLE / "models" / entry["meta"]
        require(op.is_file() and mp.is_file(), f"Missing model files for {alias}")
        sha = hashlib.sha256(op.read_bytes()).hexdigest()
        require(sha == entry["sha256"], f"SHA mismatch for {alias}")
        so = ort.SessionOptions()
        so.intra_op_num_threads = so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(op), so, providers=["CPUExecutionProvider"])
        in_names = [t.name for t in sess.get_inputs()]
        probe = probe_v52 if in_names == ["obs_history", "motion_goal_530"] else probe_yq
        y = sess.run(["action"], probe)[0]
        require(y.shape == (1, 22) and np.isfinite(y).all(), f"Invalid ONNX output for {alias}")
        model_checks[alias] = {"sha256": sha[:12], "size_mb": entry["size_mb"]}

    # Wire protocol round-trip & corruption check
    import yq52_pure_np_frontend as fe
    import yq52_wire_proto as wp

    raw = wp.pack_pose_frame(
        seq=42, pc_tx_ns=10_000, hw_source_ns=9_000, pose=fe.STAND_POSE_Q1,
        calibrated=True, recalibrate_edge=False, pose_changed=True,
        mode_req="pico_tracker", buttons_mask=wp.BTN_A,
    )
    require(len(raw) == 864, f"Wrong frame size {len(raw)}")
    unp = wp.unpack_pose_frame(raw)
    require(unp is not None and unp["mode_request"] == "pico_tracker" and unp["calibrated"], "Unpack failed")
    bad = bytearray(raw)
    bad[100] ^= 0x5A
    require(wp.unpack_pose_frame(bytes(bad)) is None, "Corrupted CRC32 frame accepted!")
    require(wp.unpack_pose_frame(raw[:-1]) is None, "Truncated frame accepted!")

    # P0 CLI safety blocks
    from q1_onboard_yq52_bridge import parse_args, resolve_model

    active = parse_args([])
    require(active.run_duration is None, "Active mode must have no time limit")
    require(resolve_model(active.model, active.onnx)[0] == reg["default"], "Unexpected active model")
    bridge = ONBOARD / "code/q1_onboard_yq52_bridge.py"
    r1 = subprocess.run(["/usr/bin/python3", "-B", str(bridge), "--exit-passive"], capture_output=True, text=True)
    require(r1.returncode != 0, "--exit-passive was NOT blocked!")
    r2 = subprocess.run(["/usr/bin/python3", "-B", str(bridge), "--duration", "5"], capture_output=True, text=True)
    require(r2.returncode != 0, "Active --duration was NOT blocked!")
    launcher = ONBOARD / "launch_onboard_yq52.sh"
    env_no_tmux = {k: v for k, v in os.environ.items() if k != "TMUX"}
    r3 = subprocess.run(["bash", str(launcher), "--stand-start"], env=env_no_tmux, capture_output=True, text=True)
    require(r3.returncode != 0 and "tmux" in r3.stderr.lower(), "Bare-TTY active launch was NOT blocked!")

    print(f"[Gate 1 PASS] {len(model_checks)}/{len(models)} models SHA+ORT OK | 864B wire+CRC OK | P0 safety blocks OK")
    return {"gate1": {"default": reg["default"], "models": model_checks, "wire_bytes": 864, "p0_blocks": True}}


def _recorded_packets(start_s: float = 40.0, duration_s: float = 8.0):
    rows = []
    with RECORDING.open(encoding="utf-8") as stream:
        first_ns = json.loads(stream.readline())["recorded_monotonic_ns"]
        start_ns = first_ns + round(start_s * 1e9)
        stream.seek(0)
        for line in stream:
            row = json.loads(line)
            t = row["recorded_monotonic_ns"]
            if t < start_ns:
                continue
            if not rows:
                start_ns = t
            el = (t - start_ns) * 1e-9
            if el >= duration_s:
                break
            rows.append((el, row))
    bot = []
    with RECORDING.with_name("policy_50hz.jsonl").open(encoding="utf-8") as stream:
        it = map(json.loads, stream)
        last, up = None, next(it, None)
        for i in range(400):
            now = start_ns + i * 20_000_000
            while up is not None and up["sample_monotonic_ns"] <= now:
                last, up = up, next(it, None)
            require(last is not None and now - last["sample_monotonic_ns"] <= 80_000_000, f"Missing feedback tick {i}")
            bot.append(tuple(np.asarray(last[k], dtype=np.float32) for k in ("q", "qd", "omega_body", "R_imu")))
    return rows, bot


def run_gate2() -> dict:
    import yq52_pure_np_frontend as fe
    import q1_onboard_policy as op
    from q1_onboard_yq52_bridge import resolve_model

    sys.path.append(str(PICO_BUNDLE / "code"))
    import q1_yq52_policy as refp

    alias, onnx_p, m_entry = resolve_model(None, None)
    if m_entry.get("schema", "").startswith("v52"):
        alias, onnx_p, _ = resolve_model("yq52_s2_ema", None)
    p_ref = refp.Policy(onnx_p, stand_start=False, com_support_guard=False)
    p_fast = op.Policy(onnx_p, stand_start=False, com_support_guard=False, threads=1)
    require(p_fast.vel_ema_alpha == p_fast.target_ema_alpha == 1.0, "Unexpected Policy EMA defaults")
    p_damped = op.Policy(onnx_p, stand_start=False, com_support_guard=False, threads=1,
                         vel_ema_alpha=0.80, target_ema_alpha=0.80)
    packets, states = _recorded_packets()
    pin = fe.PicoInput(pico_neck_hmd="always")

    prev_r = states[0][0].copy()
    prev_f = states[0][0].copy()
    prev_d = states[0][0].copy()
    targets_fast, targets_damped = [], []
    neutral_knee_deg = None
    j = 0
    max_target_diff = 0.0
    max_obs_diff = 0.0
    max_goal_diff = 0.0
    max_fb_diff = 0.0
    tracker_ticks = 0

    for i, (q, qd, om, R) in enumerate(states):
        t = i * 0.020
        while j < len(packets) and packets[j][0] <= t:
            pin.ingest(packets[j][1], packets[j][0])
            j += 1
        pose = pin.sample(t) if pin.calibrated else None
        mode = "pico_tracker" if (i > 0 and pose is not None) else "stand_hold"
        if mode == "pico_tracker":
            tracker_ticks += 1
            if neutral_knee_deg is None:
                neutral_knee_deg = float(np.degrees(abs(pose.q[3] - pose.q[9])))
                require(neutral_knee_deg < 1.0, f"Neutral knee difference {neutral_knee_deg:.3f} deg")
        fb = op.Feedback(R=R, omega=om, q=q, qd=qd, stamp_ns=0, imu_s=0.0, joint_s=0.0)
        prev_r = p_ref.evaluate(fb, prev_r, mode, pose)
        prev_f = p_fast.evaluate(fb, prev_f, mode, pose)
        prev_d = p_damped.evaluate(fb, prev_d, mode, pose)
        require(np.isfinite(prev_d).all(), f"Nonfinite damped target at tick {i}")
        targets_fast.append(prev_f)
        targets_damped.append(prev_d)
        max_target_diff = max(max_target_diff, float(np.max(np.abs(prev_r - prev_f))))
        max_obs_diff = max(max_obs_diff, float(np.max(np.abs(p_ref.inputs["obs_history"] - p_fast._inputs["obs_history"]))))
        max_goal_diff = max(max_goal_diff, float(np.max(np.abs(p_ref.inputs["goal610"] - p_fast._inputs["goal610"]))))
        max_fb_diff = max(max_fb_diff, float(np.max(np.abs(p_ref.inputs["feedback166"] - p_fast._inputs["feedback166"]))))

    require(tracker_ticks > 250, f"Too few tracker ticks {tracker_ticks}")
    rms_fast, rms_damped = (
        float(np.sqrt(np.mean(np.diff(np.asarray(seq, dtype=np.float64), axis=0) ** 2)))
        for seq in (targets_fast, targets_damped)
    )
    require(rms_damped < rms_fast, f"Damped Δtarget RMS {rms_damped} >= {rms_fast}")
    peak = max(max_target_diff, max_obs_diff, max_goal_diff, max_fb_diff)
    require(peak < 1e-5, f"Gate 2 C++ parity exceeded 1e-5: {peak}")
    print(
        f"[Gate 2 PASS] {alias} 400 real ticks ({tracker_ticks} pico_tracker) | "
        f"obs={max_obs_diff:.2e} goal={max_goal_diff:.2e} fb={max_fb_diff:.2e} target={max_target_diff:.2e} | "
        f"Δtarget RMS={rms_fast:.6f}->{rms_damped:.6f} rad | neutral knees Δ={neutral_knee_deg:.3f} deg"
    )
    return {
        "gate2": {
            "model": alias,
            "ticks": len(states),
            "tracker_ticks": tracker_ticks,
            "max_obs_diff": max_obs_diff,
            "max_goal_diff": max_goal_diff,
            "max_fb_diff": max_fb_diff,
            "max_target_diff": max_target_diff,
            "delta_target_rms_rad": rms_fast,
            "damped_delta_target_rms_rad": rms_damped,
            "neutral_knee_diff_deg": neutral_knee_deg,
        }
    }


def run_gate3() -> dict:
    if str(YUANQI_SCRIPTS) not in sys.path:
        sys.path.append(str(YUANQI_SCRIPTS))
    import mujoco
    from yq50_physics import build_hard_floor_mj_model
    from yq52_contract import (
        EFFORT_LIMIT_NM_22, KD_NOMINAL_22, KP_NOMINAL_22,
        NOMINAL_EVAL_DELAY_SUBSTEPS, Q1_DEFAULT_Q_22, SIM_DT, SIM_HZ, SUBSTEPS,
    )
    from yq52_eval import _check_mujoco_warnings, _load_cpu_actuator_params
    import yq52_pure_np_frontend as fe
    import yq52_wire_proto as wp
    from q1_onboard_policy import Feedback
    from q1_onboard_yq52_bridge import Runtime, resolve_model, start_recorder

    class Plant:
        def __init__(self):
            self.model, _, _ = build_hard_floor_mj_model()
            require(self.model.opt.timestep == SIM_DT == 0.002, "Wrong physics timestep")
            self.data = d = mujoco.MjData(self.model)
            d.qpos[:] = np.r_[0.0, 0.0, 0.4205, 1.0, 0.0, 0.0, 0.0, Q1_DEFAULT_Q_22]
            d.qpos[7 + 14] += 0.08
            d.qpos[7 + 18] -= 0.08
            mujoco.mj_forward(self.model, d)
            self.params = _load_cpu_actuator_params()
            self.kp = np.array(KP_NOMINAL_22)
            self.kd = np.array(KD_NOMINAL_22)
            self.eff = np.array(EFFORT_LIMIT_NM_22)
            initial = (d.qpos[7:].copy(), self.kp, self.kd)
            self.delay = deque([initial] * NOMINAL_EVAL_DELAY_SUBSTEPS)
            self.command_count = self.damping_count = self.pd_oob = 0
            self.min_z = self.min_up = 1.0
            self.peak_pd = self.max_gain_step = 0.0
            self.previous_gains = np.r_[self.kp, self.kd]
            self.last_stamp = 0
            self.closing = False

        @property
        def now(self):
            return self.command_count / SIM_HZ

        def feedback(self):
            d = self.data
            R = np.empty(9)
            mujoco.mju_quat2Mat(R, d.qpos[3:7])
            stamp_ns = 1_000_000_000 + self.command_count * 2_000_000
            return Feedback(
                R.reshape(3, 3).astype(np.float32),
                d.qvel[3:6].astype(np.float32),
                d.qpos[7:].astype(np.float32),
                d.qvel[6:].astype(np.float32),
                stamp_ns,
                self.now,
                self.now,
            )

        def publish(self, target, kp, kd, stamp_ns):
            require(stamp_ns > self.last_stamp, "Non-monotonic HAL stamp")
            self.last_stamp = stamp_ns
            target, kp, kd = (np.array(v, dtype=np.float64) for v in (target, kp, kd))
            if self.closing:
                require(np.all(kp == 0) and np.all(kd == 5), "Incorrect damping gains")
                self.damping_count += 1
            else:
                gains = np.r_[kp, kd]
                self.max_gain_step = max(self.max_gain_step, float(np.max(np.abs(gains - self.previous_gains))))
                self.previous_gains = gains
            tau = kp * (target - self.data.qpos[7:]) - kd * self.data.qvel[6:]
            self.peak_pd = max(self.peak_pd, float(np.max(np.abs(tau))))
            self.pd_oob += int(np.count_nonzero(np.abs(tau) > self.eff + 1e-5))
            self.command_count += 1
            self.delay.append((target, kp, kd))
            self.advance(*self.delay.popleft())

        def advance(self, target, kp, kd):
            m, d, p = self.model, self.data, self.params
            mujoco.mj_step1(m, d)
            q, v = d.qpos[7:], d.qvel[6:]
            tau = (
                p["kp"] * (kp / self.kp) * (target - q)
                - p["kd"] * (kd / self.kd) * v
                + p["bias"]
                - p["c_coul"] * np.tanh(v / 0.15)
                - p["b_visc"] * v
            )
            hi = np.clip(p["peak"] - p["slope"] * np.maximum(v - p["knee"], 0.0), 0.0, p["peak"])
            lo = np.clip(-p["peak"] - p["slope"] * np.minimum(v + p["knee"], 0.0), -p["peak"], 0.0)
            d.ctrl[:] = np.clip(np.clip(tau, lo, hi), -p["limit"], p["limit"])
            mujoco.mj_step2(m, d)
            _check_mujoco_warnings(d)
            require(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all(), "Nonfinite MuJoCo state")
            self.min_z = min(self.min_z, float(d.qpos[2]))
            self.min_up = min(self.min_up, float(1.0 - 2.0 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)))
            require(
                self.min_z >= 0.25 and self.min_up >= 0.70,
                f"fell=True at {d.time:.3f}s z_min={self.min_z:.4f} up_min={self.min_up:.4f}",
            )

    reg = json.loads((BUNDLE / "models/registry.json").read_text(encoding="utf-8"))
    packets, _ = _recorded_packets()
    gate3_results = {}

    int8_aliases = [k for k in reg["models"] if k.endswith("_int8")]
    require(len(int8_aliases) >= 4, f"Expected at least 4 INT8 models, got {int8_aliases}")
    for alias in dict.fromkeys([reg["default"], *int8_aliases]):
        resolved_alias, onnx_p, entry = resolve_model(alias, None)
        require(resolved_alias == alias, "Model resolution mismatch")
        plant = Plant()
        pc_input = fe.PicoInput(pico_neck_hmd="always")
        with tempfile.TemporaryDirectory(prefix=f".gate3-{alias}-", dir=ONBOARD) as tmp:
            rec_dir = Path(tmp) / "record"
            recorder = start_recorder(rec_dir, {"gate3": alias})
            runtime = None
            seq = 0
            try:
                runtime = Runtime(onnx=onnx_p, stand_start=True, recorder=recorder, publish=plant.publish, log=lambda *_: None)
                runtime.tick(plant.feedback(), plant.now)
                while runtime.standing_up:
                    require(plant.now < 5.0, f"{alias}: StandStart timeout")
                    runtime.tick(plant.feedback(), plant.now)

                start = plant.command_count
                policy_start = runtime.policy_ticks
                runtime.key("p", plant.now)
                i = 0
                fallback_s = None
                last_tx_elapsed = 0.0
                joints, xy = [], []

                # 12s closed loop: 0..2s stand/calib -> 2..7.5s pico_tracker walk -> 7.5..12s HARD UNPLUG (0 packets)
                unplug_s = 7.5
                for step in range(12 * SIM_HZ):
                    elapsed = step / SIM_HZ
                    if step < int(unplug_s * SIM_HZ):
                        while i < len(packets) and packets[i][0] <= elapsed:
                            arrival, row = packets[i]
                            when = start / SIM_HZ + arrival
                            pc_input.ingest(row, when)
                            i += 1
                        if step % SUBSTEPS == 0:
                            when = start / SIM_HZ + elapsed
                            pose = pc_input.sample(when) if pc_input.calibrated else None
                            seq += 1
                            btn_a = step == 2 * SIM_HZ
                            raw = wp.pack_pose_frame(
                                seq=seq,
                                pc_tx_ns=round(when * 1e9),
                                hw_source_ns=round(when * 1e9),
                                pose=pose,
                                calibrated=pc_input.calibrated,
                                mode_req="pico_tracker" if btn_a else None,
                                buttons_mask=wp.BTN_A if btn_a else 0,
                            )
                            pkt = wp.unpack_pose_frame(raw, make_pose=True)
                            require(pkt is not None, "Wire decode failed")
                            runtime.wire_packet(pkt, when)
                            if pkt["has_pose"] and pkt["calibrated"]:
                                last_tx_elapsed = elapsed

                    runtime.tick(plant.feedback(), plant.now)
                    if step < 2 * SIM_HZ:
                        require(runtime.mode == "stand_hold", f"{alias}: premature leave stand_hold")
                    elif step < int(unplug_s * SIM_HZ):
                        require(runtime.mode == "pico_tracker", f"{alias}: failed to stay in pico_tracker at {elapsed:.2f}s")
                        joints.append(plant.data.qpos[7:].copy())
                        xy.append(plant.data.qpos[:2].copy())
                    else:
                        if fallback_s is None and runtime.mode == "stand_hold":
                            fallback_s = elapsed - last_tx_elapsed
                        if elapsed >= unplug_s + 0.28:
                            require(runtime.mode == "stand_hold", f"{alias}: cable-unplug failover missed!")

                require(fallback_s is not None and fallback_s <= 0.26, f"{alias}: slow failover {fallback_s}")
                require(runtime.policy_ticks - policy_start == 12 * SIM_HZ // SUBSTEPS, f"{alias}: 50Hz rate drift")
                runtime.key("q", plant.now)
                for _ in range(SUBSTEPS):
                    runtime.tick(plant.feedback(), plant.now)
                runtime.key("x", plant.now)
                require(runtime.stop_reason == "confirmed_exit", f"{alias}: confirmed_exit missed")
            finally:
                plant.closing = True
                if runtime is not None:
                    runtime.close()
                else:
                    recorder.close(stop_reason="failed")

            for cmd in plant.delay:
                plant.advance(*cmd)
            summary = json.loads((recorder.directory / "summary.json").read_text())
            require(summary["stop_reason"] == "confirmed_exit", f"{alias}: bad close reason")
            require(sum(summary["dropped"].values()) == 0 and summary["queue_unfinished_tasks"] == 0, f"{alias}: recorder drop")
            require(plant.damping_count == 5, f"{alias}: wrong damping count {plant.damping_count}")
            require(plant.pd_oob == 0, f"{alias}: pd_oob={plant.pd_oob}")
            require(plant.max_gain_step == 0.0, f"{alias}: max_gain_step={plant.max_gain_step}")

            arm_range = float(np.ptp(np.asarray(joints)[:, 14:], axis=0).max())
            excursion = float(np.linalg.norm(np.asarray(xy) - xy[0], axis=1).max())
            require(arm_range > 0.01 and excursion > 0.01, f"{alias}: no tracking motion")
            tilt = float(np.rad2deg(np.arccos(np.clip(plant.min_up, -1.0, 1.0))))
            gate3_results[alias] = {
                "completed": True,
                "fell": False,
                "pd_oob": plant.pd_oob,
                "max_gain_step": plant.max_gain_step,
                "stand_start_s": round(start / SIM_HZ, 3),
                "failover_ms": round(fallback_s * 1000.0, 1),
                "arm_range_rad": round(arm_range, 4),
                "xy_excursion_m": round(excursion, 4),
                "min_z_m": round(plant.min_z, 4),
                "max_tilt_deg": round(tilt, 2),
                "peak_pd_nm": round(plant.peak_pd, 2),
                "damping": plant.damping_count,
                "recorder_dropped": 0,
            }
            print(f"[Gate 3 PASS] {alias:14s}: {gate3_results[alias]}", flush=True)

    return {"gate3": gate3_results}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", default="1,2")
    ap.add_argument("--report", type=Path, default=BUNDLE / "preflight_report.json")
    args = ap.parse_args()
    sel = {int(x.strip()) for x in args.gates.split(",") if x.strip()}
    report = json.loads(args.report.read_text()) if args.report.is_file() else {}
    if 1 in sel:
        report.update(run_gate1())
    if 2 in sel:
        report.update(run_gate2())
    if 3 in sel:
        report.update(run_gate3())
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
