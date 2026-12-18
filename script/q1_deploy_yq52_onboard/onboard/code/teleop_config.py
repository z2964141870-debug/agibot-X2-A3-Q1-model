"""Zero-dependency loader & validator for `onboard/config/teleop_limits.yaml`.

Uses PyYAML (`yaml.safe_load`) when installed and falls back to a strict built-in
2-level indentation parser so `python3 -I` works on both PC and Q1 RK3576 onboard.
Unknown keys, out-of-range values, or mutations to `hardware_p0_readonly` fail fast.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

DEFAULT_LIMITS_YAML = Path(__file__).resolve().parent.parent / "config/teleop_limits.yaml"

DEFAULT_TELEOP_LIMITS: dict[str, dict[str, Any]] = {
    "torso_pelvis_orientation": {
        "upright_pitch_guard": False,
        "fgp_auto_debias": False,
        "fgp_foot_lift_boost": False,
        "spine_pitch_offset_deg": 6.0,
        "torso_pitch_gain": 0.75,
        "torso_pitch_min_deg": -3.5,
        "torso_pitch_max_deg": 22.0,
        "torso_roll_gain": 0.75,
        "torso_roll_max_deg": 12.0,
        "pelvis_pitch_gain": 0.30,
        "pelvis_pitch_bias_deg": 1.2,
        "pelvis_pitch_min_deg": -2.0,
        "pelvis_pitch_max_deg": 8.5,
        "pelvis_roll_gain": 0.30,
        "pelvis_roll_max_deg": 6.0,
    },
    "retargeting_and_ik": {
        "delay_frames": 9,
        "ik_iters": 3,
        "leg_scale_min": 0.38,
        "leg_scale_max": 0.68,
        "stance_half_width_min_m": 0.076,
        "stance_half_width_max_m": 0.130,
        "min_ankle_lateral_sep_m": 0.115,
        "com_x_trim_m": 0.022,
        "min_pelvis_z_m": 0.280,
        "min_knee_bend_rad": 0.050,
        "joint_limit_margin_ratio": 0.025,
        "ankle_waist_margin_ratio": 0.065,
        "ik_step_max_dp_m": 0.080,
        "ik_step_max_drot_rad": 0.250,
        "ik_step_max_dq_rad": 0.350,
        "ik_qd_clip_rad_s": 10.0,
    },
    "pc_pacing_and_calibration": {
        "paced_max_buffer_ticks": 2,
        "paced_max_dq_rad_per_tick": 0.220,
        "paced_coast_decay": 0.35,
        "paced_coast_max_dq_rad": 0.040,
        "stream_fresh_timeout_ms": 220.0,
        "pico_calib_hold_s": 1.20,
        "pico_calib_max_tilt_deg": 30.0,
        "pico_calib_min_pelvis_above_ankle_m": 0.55,
        "pico_calib_max_ankle_z_diff_m": 0.10,
        "fgp_http_timeout_ms": 250.0,
        "fgp_pose_ema_tau_s": 0.075,
        "fgp_joint_ema_tau_s": 0.060,
        "fgp_max_yaw_rate_rad_s": 1.60,
        "fgp_min_ankle_sep_m": 0.26,
        "fgp_max_pelvis_pitch_deg": 12.0,
        "fgp_max_pelvis_roll_deg": 10.0,
        "fgp_vel_deadband_lo_m_s": 0.035,
        "fgp_vel_deadband_hi_m_s": 0.080,
        "fgp_vel_ema_tau_s": 0.100,
        "fgp_vel_max_accel_m_s2": 6.5,
    },
    "onboard_policy_and_safety": {
        "vel_ema_alpha": 0.80,
        "target_ema_alpha": 0.80,
        "max_ramp_steps": 10,
        "cable_unplug_failover_ms": 220.0,
        "v52_emergency_ref_tilt_max_deg": 32.0,
    },
    "hardware_p0_readonly": {
        "action_clip": 4.0,
        "action_scale": 0.50,
        "hal_500hz_max_step_rad_per_2ms": 0.20,
        "imu_joint_watchdog_ms": 80.0,
        "exit_damping_frames": 5,
    },
}


def _strip_comment(line: str) -> str:
    in_s = False
    in_d = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_d:
            in_s = not in_s
        elif ch == '"' and not in_s:
            in_d = not in_d
        elif ch == "#" and not in_s and not in_d:
            return line[:idx]
    return line


def _parse_scalar(val: str) -> Any:
    s = val.strip()
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    try:
        if "." not in s and "e" not in s.lower():
            return int(s)
        return float(s)
    except ValueError:
        return s


def _fallback_yaml_load(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    cur_sec: str | None = None
    for lineno, raw in enumerate(text.splitlines(), 1):
        clean = _strip_comment(raw).rstrip()
        if not clean.strip():
            continue
        indent = len(clean) - len(clean.lstrip(" "))
        if ":" not in clean:
            raise ValueError(f"YAML syntax error at line {lineno}: {raw!r}")
        key, rest = clean.lstrip(" ").split(":", 1)
        key = key.strip()
        rest = rest.strip()
        if indent == 0:
            if rest:
                out[key] = _parse_scalar(rest)
                cur_sec = None
            else:
                out[key] = {}
                cur_sec = key
        else:
            if cur_sec is None or not isinstance(out.get(cur_sec), dict):
                raise ValueError(f"YAML unexpected indentation at line {lineno}: {raw!r}")
            out[cur_sec][key] = _parse_scalar(rest)
    return out


def _raw_load_yaml(text: str) -> dict[str, Any]:
    try:
        import yaml  # type: ignore
        loaded = yaml.safe_load(text)
        return {} if loaded is None else loaded
    except ImportError:
        return _fallback_yaml_load(text)


def validate_teleop_limits(cfg: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    tp = cfg["torso_pelvis_orientation"]
    rk = cfg["retargeting_and_ik"]
    pc = cfg["pc_pacing_and_calibration"]
    ob = cfg["onboard_policy_and_safety"]
    p0 = cfg["hardware_p0_readonly"]

    for sec_name, sec in cfg.items():
        for k, v in sec.items():
            if isinstance(v, float) and not math.isfinite(v):
                raise ValueError(f"Non-finite float at {sec_name}.{k}: {v}")

    for k, expected in DEFAULT_TELEOP_LIMITS["hardware_p0_readonly"].items():
        if p0.get(k) != expected:
            raise ValueError(
                f"SAFETY BLOCK: hardware_p0_readonly.{k} is locked to {expected!r} (got {p0.get(k)!r})"
            )

    if not (-20.0 <= float(tp["torso_pitch_min_deg"]) <= 5.0 < float(tp["torso_pitch_max_deg"]) <= 45.0):
        raise ValueError("torso_pitch_min_deg / torso_pitch_max_deg out of safe range [-20..5, 5..45] deg")
    if not (-15.0 <= float(tp["pelvis_pitch_min_deg"]) <= 5.0 < float(tp["pelvis_pitch_max_deg"]) <= 30.0):
        raise ValueError("pelvis_pitch_min_deg / pelvis_pitch_max_deg out of safe range [-15..5, 5..30] deg")
    if not (0.05 <= float(tp["torso_pitch_gain"]) <= 2.0 and 0.0 <= float(tp["pelvis_pitch_gain"]) <= 1.5):
        raise ValueError("torso_pitch_gain / pelvis_pitch_gain out of safe range")
    if not (0.0 <= float(tp["torso_roll_max_deg"]) <= 30.0 and 0.0 <= float(tp["pelvis_roll_max_deg"]) <= 20.0):
        raise ValueError("torso_roll_max_deg / pelvis_roll_max_deg out of safe range")

    if not (1 <= int(rk["ik_iters"]) <= 12 and 1 <= int(rk["delay_frames"]) <= 20):
        raise ValueError("ik_iters must be 1..12 and delay_frames must be 1..20")
    if not (0.25 <= float(rk["leg_scale_min"]) < float(rk["leg_scale_max"]) <= 0.90):
        raise ValueError("leg_scale_min / leg_scale_max must satisfy 0.25 <= min < max <= 0.90")
    if not (0.05 <= float(rk["stance_half_width_min_m"]) < float(rk["stance_half_width_max_m"]) <= 0.22):
        raise ValueError("stance_half_width_min_m / max_m out of range [0.05, 0.22] m")
    if not (0.0 <= float(rk["min_knee_bend_rad"]) <= 0.35):
        raise ValueError("min_knee_bend_rad must be in [0.0, 0.35] rad")
    if not (0.20 <= float(rk["min_pelvis_z_m"]) <= 0.42):
        raise ValueError("min_pelvis_z_m must be in [0.20, 0.42] m")

    if not (1 <= int(pc["paced_max_buffer_ticks"]) <= 8):
        raise ValueError("paced_max_buffer_ticks must be in 1..8")
    if not (0.02 <= float(pc["paced_max_dq_rad_per_tick"]) <= 0.80):
        raise ValueError("paced_max_dq_rad_per_tick must be in [0.02, 0.80] rad")
    if not (80.0 <= float(pc["stream_fresh_timeout_ms"]) <= 1000.0):
        raise ValueError("stream_fresh_timeout_ms must be in [80, 1000] ms")

    if not (0.0 < float(ob["vel_ema_alpha"]) <= 1.0 and 0.0 < float(ob["target_ema_alpha"]) <= 1.0):
        raise ValueError("vel_ema_alpha and target_ema_alpha must be in (0, 1]")
    if not (1 <= int(ob["max_ramp_steps"]) <= 10):
        raise ValueError("max_ramp_steps must be in 1..10")
    if not (80.0 <= float(ob["cable_unplug_failover_ms"]) <= 1000.0):
        raise ValueError("cable_unplug_failover_ms must be in [80, 1000] ms")
    if not (10.0 <= float(ob["v52_emergency_ref_tilt_max_deg"]) <= 50.0):
        raise ValueError("v52_emergency_ref_tilt_max_deg must be in [10, 50] deg")
    return cfg


def load_teleop_limits(path: Path | str | None = None) -> dict[str, dict[str, Any]]:
    cfg_path = DEFAULT_LIMITS_YAML if path is None else Path(path).expanduser().resolve()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing teleop limits YAML: {cfg_path}")
    loaded = _raw_load_yaml(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Top-level YAML in {cfg_path} must be a mapping")

    merged = copy.deepcopy(DEFAULT_TELEOP_LIMITS)
    for sec_name, sec_val in loaded.items():
        if sec_name not in merged:
            raise KeyError(f"Unknown section {sec_name!r} in {cfg_path} (allowed: {list(merged)})")
        if not isinstance(sec_val, dict):
            raise ValueError(f"Section {sec_name!r} in {cfg_path} must be a mapping")
        for k, v in sec_val.items():
            if k not in merged[sec_name]:
                raise KeyError(
                    f"Unknown parameter '{sec_name}.{k}' in {cfg_path} "
                    f"(allowed in {sec_name}: {list(merged[sec_name])})"
                )
            default_v = merged[sec_name][k]
            if isinstance(default_v, bool):
                if not isinstance(v, bool):
                    raise TypeError(f"Parameter '{sec_name}.{k}' must be boolean true/false, got {v!r}")
                merged[sec_name][k] = v
            elif isinstance(default_v, int):
                if isinstance(v, bool) or not isinstance(v, int):
                    raise TypeError(f"Parameter '{sec_name}.{k}' must be an integer, got {v!r}")
                merged[sec_name][k] = int(v)
            elif isinstance(default_v, float):
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise TypeError(f"Parameter '{sec_name}.{k}' must be a number, got {v!r}")
                merged[sec_name][k] = float(v)
            else:
                merged[sec_name][k] = v
    return validate_teleop_limits(merged)
