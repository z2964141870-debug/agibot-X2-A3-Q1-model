#!/usr/bin/env python3
"""Zero-Dependency Pure-NumPy Runtime for MorphMimic-Q1 (`v4_morphmimic_q1`).

STRICTLY ZERO `torch`, ZERO `mujoco`, ZERO `scipy`, ZERO `mink` dependencies (`python3 -I` safe!).
Single source of truth shared between offline evaluation AND physical Q1 onboard deployment:
  - `build_obs72_np`: exact 72D pure proprioception (`hist=10 -> 720D`, zero reference leakage)
  - `build_motion_goal530_np`: exact `K=10 x 53D = 530D` future-preview motion goal (`f..f+9`)
  - `build_human_goal540_np`: exact `K=10 x 54D = 540D` Uniform-Skeleton future-preview human goal
  - `parse_pico24_frame`, `parse_fgp_frame`, `uniform_q1_fk_14`
  - `MorphMimicTeleopPipelineNP`: duplicate-dropping, standing tilt-debiasing, 50 Hz `Timeline(DELAY=9)`
    (180 ms real future preview) + optional `PureNumpyQ1IK` (`p50=1.18 ms`, `p99=1.50 ms` 1-core!).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

from q1_ik_pure_np import DEFAULT_KIN_JSON, PureNumpyQ1IK, _so3_exp, _so3_log
from teleop_config import load_teleop_limits

NUM_J = 22
OBS72_DIM = 72
HIST_LEN = 10
GOAL_K = 10
MOTION_GOAL_FRAME_DIM = 53
MOTION_GOAL_DIM = GOAL_K * MOTION_GOAL_FRAME_DIM  # 530
HUMAN_GOAL_FRAME_DIM = 54
HUMAN_GOAL_DIM = GOAL_K * HUMAN_GOAL_FRAME_DIM    # 540

Q1_DEFAULT_Q_22 = np.array(
    [
        -0.09, -0.02, -0.02, 0.22, -0.13, 0.0,
        -0.09,  0.02,  0.02, 0.22, -0.13, 0.0,
         0.00,  0.00,
         0.00,  0.18,  0.00, 1.40,
         0.00, -0.18,  0.00, 1.40,
    ],
    dtype=np.float32,
)

Q1_ANKLE_Z_STAND = 0.0419
Q1_LEG_TOTAL = 0.1659 + 0.1910  # 0.3569 m
Q1_L_THIGH = 0.1659
Q1_L_SHIN = 0.1910
Q1_L_UARM = 0.1445
Q1_L_FARM = 0.1270

Q1_OFF_L_HIP = np.array([0.0046, +0.0906, -0.0231], dtype=np.float64)
Q1_OFF_R_HIP = np.array([0.0046, -0.0906, -0.0231], dtype=np.float64)
Q1_OFF_TORSO = np.array([0.0015, 0.0, +0.1305], dtype=np.float64)
Q1_OFF_L_SH = np.array([-0.0100, +0.1225, +0.1775], dtype=np.float64)
Q1_OFF_R_SH = np.array([-0.0100, -0.1225, +0.1775], dtype=np.float64)

UNITY_TO_Q1 = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
FGP_TO_Q1 = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
_RZ_M90 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
SMPL_TRACKED = [0, 1, 4, 7, 2, 5, 8, 9, 16, 18, 20, 17, 19, 21]


def yaw_mat_np(R: np.ndarray) -> np.ndarray:
    r = np.asarray(R, dtype=np.float32)
    fx, fy = r[..., 0, 0], r[..., 1, 0]
    norm = np.sqrt(fx * fx + fy * fy + 1e-9)
    c, s = fx / norm, fy / norm
    z, o = np.zeros_like(c), np.ones_like(c)
    return np.stack((c, -s, z, s, c, z, z, z, o), axis=-1).reshape(r.shape[:-2] + (3, 3)).astype(np.float32)


def mat_to_6d_np(R: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(R[..., :, :2]).reshape(R.shape[:-2] + (6,)).astype(np.float32)


def build_obs72_np(
    q: np.ndarray,
    qd: np.ndarray,
    w_body: np.ndarray,
    R_pelvis: np.ndarray,
    prev_action: np.ndarray,
    default_q: np.ndarray = Q1_DEFAULT_Q_22,
) -> np.ndarray:
    q_rel = np.asarray(q, dtype=np.float32) - np.asarray(default_q, dtype=np.float32)
    gravity = -np.asarray(R_pelvis, dtype=np.float32)[2, :]
    return np.concatenate(
        (
            q_rel,
            np.asarray(qd, dtype=np.float32),
            np.asarray(w_body, dtype=np.float32),
            gravity,
            np.asarray(prev_action, dtype=np.float32),
        ),
        axis=-1,
    ).astype(np.float32)


def clamp_r_ref_live_np(R_win: np.ndarray, max_tilt_rad: float = 0.5585) -> np.ndarray:
    """Emergency-only live tilt guardrail (>32 deg) so tracker dropouts never send inverted poses."""
    R_arr = np.asarray(R_win, dtype=np.float64)
    out = R_arr.copy()
    for k in range(out.shape[0]):
        Rk = out[k]
        Ry = yaw_mat_np(Rk).astype(np.float64)
        R_tilt = Ry.T @ Rk
        w = _so3_log(R_tilt)
        ang = float(np.linalg.norm(w))
        if ang > max_tilt_rad:
            out[k] = Ry @ _so3_exp(w * (max_tilt_rad / max(ang, 1e-9)))
    return out.astype(np.float32)


def _binomial_smooth_seq(arr: np.ndarray) -> np.ndarray:
    """Zero-phase 3-tap [0.25, 0.50, 0.25] smoother along axis 0 (0 ms extra latency inside preview window)."""
    if arr.shape[0] < 3:
        return arr.copy()
    pad = np.concatenate((arr[:1], arr, arr[-1:]), axis=0)
    return (0.25 * pad[:-2] + 0.50 * pad[1:-1] + 0.25 * pad[2:]).astype(arr.dtype)


def build_motion_goal530_np(
    q_win: np.ndarray,
    qd_win: np.ndarray,
    p_win: np.ndarray,
    R_win: np.ndarray,
    R_robot: np.ndarray,
) -> np.ndarray:
    q_w = np.asarray(q_win, dtype=np.float32)
    qd_w = np.asarray(qd_win, dtype=np.float32) * 0.1
    p_w = np.asarray(p_win, dtype=np.float32)
    R_w = np.asarray(R_win, dtype=np.float32)
    R_rob = np.asarray(R_robot, dtype=np.float32)

    h0_t = yaw_mat_np(R_w[0]).T
    dp_h = (p_w - p_w[0:1]) @ h0_t.T
    anchor_xyz = np.concatenate((dp_h[:, :2], p_w[:, 2:3]), axis=-1)
    rel_R = np.einsum("ij,kjl->kil", R_rob.T, R_w)
    rot6d = mat_to_6d_np(rel_R)
    return np.concatenate((q_w, qd_w, anchor_xyz, rot6d), axis=-1).reshape(-1).astype(np.float32)


def build_human_goal540_np(
    body14_win: np.ndarray,
    R_pel_win: np.ndarray,
    R_tor_win: np.ndarray,
    R_robot: np.ndarray,
) -> np.ndarray:
    b = np.asarray(body14_win, dtype=np.float32)
    Rp = np.asarray(R_pel_win, dtype=np.float32)
    Rt = np.asarray(R_tor_win, dtype=np.float32)
    Rr = np.asarray(R_robot, dtype=np.float32)

    p0 = b[0, 0]
    h0_t = yaw_mat_np(Rp[0]).T
    rel13 = np.einsum("ij,knj->kni", h0_t, b[:, 1:, :] - p0[None, None, :]).reshape(GOAL_K, 39)
    dp_h = (b[:, 0, :] - p0[None, :]) @ h0_t.T
    pel_xyz = np.concatenate((dp_h[:, :2], b[:, 0, 2:3]), axis=-1)
    pel_r6 = mat_to_6d_np(np.einsum("ij,kjl->kil", Rr.T, Rp))
    tor_r6 = mat_to_6d_np(np.einsum("ij,kjl->kil", Rr.T, Rt))
    return np.concatenate((rel13, pel_xyz, pel_r6, tor_r6), axis=-1).reshape(-1).astype(np.float32)


def _unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n < 1e-6:
        return fallback.copy()
    return v / n


def _quat_xyzw_to_mat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if not np.isfinite(n) or n < 1e-8:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _slerp_mat(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    a = float(np.clip(alpha, 0.0, 1.0))
    return R0 @ _so3_exp(a * _so3_log(R0.T @ R1))


def _pitch_roll_mat(pitch: float, roll: float) -> np.ndarray:
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    # R_y(pitch) @ R_x(roll): matches standard robotics Z-up (positive pitch = lean forward)
    return np.array(
        [
            [cp, sp * sr, sp * cr],
            [0.0, cr, -sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


# === eng6 Pure-Engineering Teleop Frontend (FGP Auto-Debias + Gentle Lift Boost + Cliff-Free Pitch Guard on v5.2) ===
_ENG6_FGP_LIFT_DEADZONE_M = 0.012
_ENG6_FGP_LIFT_RAMP_SPAN_M = 0.016
_ENG6_FGP_LIFT_TAPER_LO_M = 0.090
_ENG6_FGP_LIFT_TAPER_SPAN_M = 0.070
_ENG6_FGP_LIFT_EXCESS_GAIN = 0.45
_ENG6_FGP_LIFT_MAX_EXTRA_M = 0.020


def _eng6_smoothstep(x: float) -> float:
    u = float(np.clip(x, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def compute_fgp_foot_lift_extra_m(abs_dz_orig: float) -> float:
    """C1-smooth gentle extra swing-foot lift (meters) for FGP walking without perturbing stand/squat."""
    u = float(abs_dz_orig) - _ENG6_FGP_LIFT_DEADZONE_M
    if u <= 0.0:
        return 0.0
    ramp = _eng6_smoothstep(u / _ENG6_FGP_LIFT_RAMP_SPAN_M)
    taper = 1.0 - _eng6_smoothstep((float(abs_dz_orig) - _ENG6_FGP_LIFT_TAPER_LO_M) / _ENG6_FGP_LIFT_TAPER_SPAN_M)
    return float(min(_ENG6_FGP_LIFT_MAX_EXTRA_M, ramp * taper * _ENG6_FGP_LIFT_EXCESS_GAIN * u))


def _upright_pelvis_torso_from_skeleton(
    b_rot: np.ndarray,
    R_pel_al: np.ndarray,
    R_tor_al: np.ndarray,
    leg_scale: float = 0.49,
    *,
    upright_pitch_guard: bool = False,
    spine_pitch_zero: float | None = None,
    spine_roll_zero: float = 0.0,
    tp_cfg: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute drift-free pelvis & torso orientations with optional online FGP standing auto-debias."""
    Ry_pel = yaw_mat_np(R_pel_al).astype(np.float64)
    Ry_tor = yaw_mat_np(R_tor_al).astype(np.float64)
    sc = float(np.clip(leg_scale, 0.35, 0.65))
    pl_h = (Ry_pel.T @ (b_rot[3] - b_rot[0])) * sc
    pr_h = (Ry_pel.T @ (b_rot[6] - b_rot[0])) * sc
    z_low = min(float(pl_h[2]), float(pr_h[2]))
    squat_a = _eng6_smoothstep(max(0.0, z_low - (-0.345)) / 0.085)

    sh_mid = 0.5 * (b_rot[8] + b_rot[11])
    spine = sh_mid - b_rot[0]
    nrm = float(np.linalg.norm(spine))
    if not np.isfinite(nrm) or nrm < 0.10:
        return Ry_pel, Ry_tor
    u = Ry_pel.T @ (spine / nrm)
    uz = max(float(u[2]), 0.25)
    raw_p = math.atan2(float(u[0]), uz)
    raw_r = math.atan2(-float(u[1]), uz)

    if spine_pitch_zero is not None:
        # Heading-invariant FGP online auto-zero: cancels world-tilt forward pitch on 90/180 deg turns!
        sp_pitch = raw_p - float(spine_pitch_zero)
        sp_roll = raw_r - float(spine_roll_zero)
        max_tp_deg = 5.0 + squat_a * (20.0 - 5.0)
        max_pp_deg = 3.0 + squat_a * (9.5 - 3.0)
        tor_pitch = float(np.clip(0.55 * sp_pitch, math.radians(-3.0), math.radians(max_tp_deg)))
        tor_roll = float(np.clip(0.75 * sp_roll, math.radians(-12.0), math.radians(12.0)))
        pel_pitch = float(np.clip(0.32 * tor_pitch + math.radians(0.2), math.radians(-2.0), math.radians(max_pp_deg)))
        pel_roll = float(np.clip(0.30 * tor_roll, math.radians(-6.0), math.radians(6.0)))
    elif upright_pitch_guard:
        sp_pitch = raw_p + math.radians(6.0)
        sp_roll = raw_r
        max_tp_deg = 7.5 + squat_a * (20.0 - 7.5)
        max_pp_deg = 5.0 + squat_a * (9.5 - 5.0)
        tor_pitch = float(np.clip(0.60 * sp_pitch, math.radians(-3.0), math.radians(max_tp_deg)))
        tor_roll = float(np.clip(0.75 * sp_roll, math.radians(-12.0), math.radians(12.0)))
        pel_pitch = float(np.clip(0.32 * tor_pitch + math.radians(1.1), math.radians(-2.0), math.radians(max_pp_deg)))
        pel_roll = float(np.clip(0.30 * tor_roll, math.radians(-6.0), math.radians(6.0)))
    else:
        tc = tp_cfg or {}
        sp_off = float(tc.get("spine_pitch_offset_deg", 6.0))
        tp_gain = float(tc.get("torso_pitch_gain", 0.75))
        tp_min = float(tc.get("torso_pitch_min_deg", -3.5))
        tp_max = float(tc.get("torso_pitch_max_deg", 22.0))
        tr_gain = float(tc.get("torso_roll_gain", 0.75))
        tr_max = float(tc.get("torso_roll_max_deg", 12.0))
        pp_gain = float(tc.get("pelvis_pitch_gain", 0.30))
        pp_bias = float(tc.get("pelvis_pitch_bias_deg", 1.2))
        pp_min = float(tc.get("pelvis_pitch_min_deg", -2.0))
        pp_max = float(tc.get("pelvis_pitch_max_deg", 8.5))
        pr_gain = float(tc.get("pelvis_roll_gain", 0.30))
        pr_max = float(tc.get("pelvis_roll_max_deg", 6.0))

        sp_pitch = raw_p + math.radians(sp_off)
        sp_roll = raw_r
        tor_pitch = float(np.clip(tp_gain * sp_pitch, math.radians(tp_min), math.radians(tp_max)))
        tor_roll = float(np.clip(tr_gain * sp_roll, math.radians(-tr_max), math.radians(tr_max)))
        pel_pitch = float(np.clip(pp_gain * tor_pitch + math.radians(pp_bias), math.radians(pp_min), math.radians(pp_max)))
        pel_roll = float(np.clip(pr_gain * tor_roll, math.radians(-pr_max), math.radians(pr_max)))
    return Ry_pel @ _pitch_roll_mat(pel_pitch, pel_roll), Ry_tor @ _pitch_roll_mat(tor_pitch, tor_roll)


def _extract_pitch_roll_mat(R: np.ndarray) -> np.ndarray:
    Ry = yaw_mat_np(R).astype(np.float64)
    return Ry.T @ R


def parse_pico24_frame(body_24_7: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    bp = np.asarray(body_24_7, dtype=np.float64).reshape(24, 7)
    pts_q1 = bp[:, :3] @ UNITY_TO_Q1.T
    b14 = pts_q1[SMPL_TRACKED].copy()
    R_pel = UNITY_TO_Q1 @ _quat_xyzw_to_mat(bp[0, 3:7]) @ UNITY_TO_Q1.T @ _RZ_M90
    R_tor = UNITY_TO_Q1 @ _quat_xyzw_to_mat(bp[9, 3:7]) @ UNITY_TO_Q1.T @ _RZ_M90
    l_leg = 0.5 * (
        float(np.linalg.norm(b14[2] - b14[1]))
        + float(np.linalg.norm(b14[3] - b14[2]))
        + float(np.linalg.norm(b14[5] - b14[4]))
        + float(np.linalg.norm(b14[6] - b14[5]))
    )
    return b14, R_pel, R_tor, l_leg


def parse_fgp_frame(sample: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    joints = np.asarray(sample["joints_m"], dtype=np.float64)
    pose = np.asarray(sample["pose_mat"], dtype=np.float64)
    b14 = (joints[SMPL_TRACKED] @ FGP_TO_Q1.T).copy()
    R_pel_smpl = pose[0]
    R_tor_smpl = R_pel_smpl @ pose[3] @ pose[6] @ pose[9]
    R_pel = FGP_TO_Q1 @ R_pel_smpl @ FGP_TO_Q1.T
    R_tor = FGP_TO_Q1 @ R_tor_smpl @ FGP_TO_Q1.T
    l_leg = 0.5 * (
        float(np.linalg.norm(b14[2] - b14[1]))
        + float(np.linalg.norm(b14[3] - b14[2]))
        + float(np.linalg.norm(b14[5] - b14[4]))
        + float(np.linalg.norm(b14[6] - b14[5]))
    )
    return b14, R_pel, R_tor, l_leg


def _solve_2link_knee(
    hip: np.ndarray,
    ankle: np.ndarray,
    l1: float,
    l2: float,
    knee_hint: np.ndarray,
    fwd_fallback: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 2-link analytic knee placement along human knee bend plane (clamped safely to reach)."""
    v = ankle - hip
    d = float(np.linalg.norm(v))
    d_max = (l1 + l2) * 0.992
    d_min = abs(l2 - l1) + 0.025
    if not np.isfinite(d) or d < 1e-6:
        v_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        d = d_max
        ankle = hip + v_dir * d
    else:
        v_dir = v / d
        if d > d_max:
            ankle = hip + v_dir * d_max
            d = d_max
        elif d < d_min:
            ankle = hip + v_dir * d_min
            d = d_min
    a = (l1 * l1 - l2 * l2 + d * d) / (2.0 * d)
    h = math.sqrt(max(0.0, l1 * l1 - a * a))
    perp = knee_hint - float(np.dot(knee_hint, v_dir)) * v_dir
    if float(np.dot(perp, fwd_fallback)) < 0.0:
        perp = fwd_fallback - float(np.dot(fwd_fallback, v_dir)) * v_dir
    pn = float(np.linalg.norm(perp))
    if pn < 1e-5:
        perp = fwd_fallback - float(np.dot(fwd_fallback, v_dir)) * v_dir
        pn = max(float(np.linalg.norm(perp)), 1e-6)
    knee = hip + a * v_dir + h * (perp / pn)
    return knee, ankle


def uniform_q1_fk_14(
    raw_b14: np.ndarray,
    R_pel: np.ndarray,
    R_tor: np.ndarray,
    pel_xy_q1: np.ndarray,
    *,
    leg_scale: float | None = None,
    fgp_foot_lift_boost: bool = False,
    foot_x_zero: float = 0.0,
    com_x_trim_m: float = 0.022,
    stance_half_width_min_m: float = 0.076,
    stance_half_width_max_m: float = 0.130,
) -> np.ndarray:
    """Exact v5.2 biomechanical Q1 retargeting + optional FGP Foot-X auto-centering & gentle lift boost."""
    b = np.asarray(raw_b14, dtype=np.float64)
    out = np.zeros((14, 3), dtype=np.float64)
    p0 = np.array([float(pel_xy_q1[0]), float(pel_xy_q1[1]), 0.0], dtype=np.float64)
    out[0] = p0
    out[1] = p0 + R_pel @ Q1_OFF_L_HIP
    out[4] = p0 + R_pel @ Q1_OFF_R_HIP

    if leg_scale is None or not np.isfinite(leg_scale):
        l_hum = 0.5 * (
            float(np.linalg.norm(b[2] - b[1])) + float(np.linalg.norm(b[3] - b[2]))
            + float(np.linalg.norm(b[5] - b[4])) + float(np.linalg.norm(b[6] - b[5]))
        )
        sc = float(np.clip(Q1_LEG_TOTAL / max(l_hum, 0.45), 0.35, 0.65))
    else:
        sc = float(np.clip(leg_scale, 0.35, 0.65))

    H = yaw_mat_np(R_pel).astype(np.float64)
    fwd_w = H[:, 0]
    pl_h = (H.T @ (b[3] - b[0])) * sc
    pr_h = (H.T @ (b[6] - b[0])) * sc

    dz_orig = float(pl_h[2] - pr_h[2])
    z_low = min(float(pl_h[2]), float(pr_h[2]))
    squat_a = _eng6_smoothstep(max(0.0, z_low - (-0.345)) / 0.075)

    # Auto-recenter drifted FGP Foot-X midpoint (fades out smoothly during deep squats!)
    if abs(float(foot_x_zero)) > 1e-6:
        fx_corr = (1.0 - squat_a) * float(foot_x_zero)
        pl_h[0] -= fx_corr
        pr_h[0] -= fx_corr

    # Optional gentle FGP walking swing-foot lift boost (disabled during squats & static stand)
    if fgp_foot_lift_boost:
        extra_lift = (1.0 - squat_a) * compute_fgp_foot_lift_extra_m(abs(dz_orig))
        if extra_lift > 0.0:
            if dz_orig > 0.0:
                pl_h[2] += extra_lift
            else:
                pr_h[2] += extra_lift

    # 1) Natural stance width & anti-collision clamp
    y_mid = 0.5 * (pl_h[1] + pr_h[1])
    y_half = float(np.clip(0.5 * (pl_h[1] - pr_h[1]), float(stance_half_width_min_m), float(stance_half_width_max_m)))
    pl_h[1] = y_mid + y_half
    pr_h[1] = y_mid - y_half

    # 2) Forward COM trim (0.016m when FGP auto-debias is active, 0.022m default)
    cx = float(com_x_trim_m)
    pl_h[0] -= cx
    pr_h[0] -= cx

    # 3) Exact v5.2 COM shift evaluated strictly on UNBOOSTED dz_orig so walk boost adds zero sway!
    a1 = float(np.clip((abs(dz_orig) - 0.035) / 0.055, 0.0, 1.0))
    if a1 > 0.0:
        if dz_orig > 0.0:
            dy_shift = a1 * (0.016 - pr_h[1]) * 0.92
            dx_shift = float(np.clip(a1 * (-cx - pr_h[0]) * 0.45, -0.025, 0.025))
        else:
            dy_shift = a1 * (-0.016 - pl_h[1]) * 0.92
            dx_shift = float(np.clip(a1 * (-cx - pl_h[0]) * 0.45, -0.025, 0.025))
        pl_h[1] += dy_shift
        pr_h[1] += dy_shift
        pl_h[0] += dx_shift
        pr_h[0] += dx_shift

    ank_l_tgt = p0 + H @ pl_h
    ank_r_tgt = p0 + H @ pr_h
    hint_l = b[2] - 0.5 * (b[1] + b[3])
    hint_r = b[5] - 0.5 * (b[4] + b[6])
    out[2], out[3] = _solve_2link_knee(out[1], ank_l_tgt, Q1_L_THIGH, Q1_L_SHIN, hint_l, fwd_w)
    out[5], out[6] = _solve_2link_knee(out[4], ank_r_tgt, Q1_L_THIGH, Q1_L_SHIN, hint_r, fwd_w)

    out[7] = p0 + R_pel @ Q1_OFF_TORSO
    out[8] = out[7] + R_tor @ Q1_OFF_L_SH
    out[9] = out[8] + Q1_L_UARM * _unit(b[9] - b[8], np.array([0.0, 0.0, -1.0]))
    out[10] = out[9] + Q1_L_FARM * _unit(b[10] - b[9], np.array([1.0, 0.0, 0.0]))
    out[11] = out[7] + R_tor @ Q1_OFF_R_SH
    out[12] = out[11] + Q1_L_UARM * _unit(b[12] - b[11], np.array([0.0, 0.0, -1.0]))
    out[13] = out[12] + Q1_L_FARM * _unit(b[13] - b[12], np.array([1.0, 0.0, 0.0]))
    z_shift = Q1_ANKLE_Z_STAND - min(float(out[3, 2]), float(out[6, 2]))
    out[:, 2] += z_shift
    return out


@dataclass
class V4PreviewSnapshot:
    """Immutable 10-frame (180 ms preview) snapshot carried on live/replay ticks for `v4` inference."""

    q_w: np.ndarray | None        # (10, 22) smoothed IK joint positions
    qd_w: np.ndarray | None       # (10, 22) central-diff IK joint velocities
    p_w: np.ndarray | None        # (10, 3) smoothed IK pelvis positions
    R_w: np.ndarray | None        # (10, 3, 3) IK pelvis orientations
    body14_w: np.ndarray          # (10, 14, 3) Uniform-Skeleton Q1 body positions
    Rp_w: np.ndarray              # (10, 3, 3) debiased pelvis orientations
    Rt_w: np.ndarray              # (10, 3, 3) debiased torso orientations


def decay_v4_snapshot_np(
    snap: V4PreviewSnapshot,
    hold_step: int,
    *,
    decay: float = 0.75,
    decay_start_step: int = 3,
) -> V4PreviewSnapshot:
    """Gracefully damp velocities & pull future preview toward static hold during momentary packet jitter."""
    if hold_step < decay_start_step:
        return snap
    eff_step = int(hold_step) - int(decay_start_step) + 1
    scale = float(decay ** max(eff_step, 1))
    q_w = snap.q_w
    qd_w = snap.qd_w
    p_w = snap.p_w
    R_w = snap.R_w
    if q_w is not None and qd_w is not None and p_w is not None and R_w is not None:
        q_hold = np.repeat(q_w[-1:], GOAL_K, axis=0)
        p_hold = np.repeat(p_w[-1:], GOAL_K, axis=0)
        q_w = (scale * q_w + (1.0 - scale) * q_hold).astype(np.float32)
        p_w = (scale * p_w + (1.0 - scale) * p_hold).astype(np.float32)
        qd_w = (qd_w * scale).astype(np.float32)
        R_w = R_w.copy()
    b_hold = np.repeat(snap.body14_w[-1:], GOAL_K, axis=0)
    b_w = (scale * snap.body14_w + (1.0 - scale) * b_hold).astype(np.float32)
    return V4PreviewSnapshot(
        q_w=q_w,
        qd_w=qd_w,
        p_w=p_w,
        R_w=R_w,
        body14_w=b_w,
        Rp_w=snap.Rp_w.copy(),
        Rt_w=snap.Rt_w.copy(),
    )


def build_v4_goal_from_snapshot_np(
    snap: V4PreviewSnapshot,
    R_robot: np.ndarray,
    heading_align: np.ndarray | None = None,
    *,
    mode: str = "ik_motion",
    clamp_tilt_rad: float = 0.5585,
) -> np.ndarray:
    """Build 530D (`ik_motion`) or 540D (`human_enc`) goal rotated seamlessly into robot entry heading."""
    H = np.eye(3, dtype=np.float32) if heading_align is None else np.asarray(heading_align, dtype=np.float32)
    if mode == "ik_motion" and snap.q_w is not None and snap.qd_w is not None and snap.p_w is not None and snap.R_w is not None:
        p_al = (snap.p_w @ H.T).astype(np.float32)
        R_al = np.einsum("ij,kjl->kil", H, snap.R_w).astype(np.float32)
        if clamp_tilt_rad > 0.0:
            R_al = clamp_r_ref_live_np(R_al, max_tilt_rad=clamp_tilt_rad)
        return build_motion_goal530_np(snap.q_w, snap.qd_w, p_al, R_al, R_robot)
    b_al = np.einsum("ij,knj->kni", H, snap.body14_w).astype(np.float32)
    Rp_al = np.einsum("ij,kjl->kil", H, snap.Rp_w).astype(np.float32)
    Rt_al = np.einsum("ij,kjl->kil", H, snap.Rt_w).astype(np.float32)
    if clamp_tilt_rad > 0.0:
        Rp_al = clamp_r_ref_live_np(Rp_al, max_tilt_rad=clamp_tilt_rad)
        Rt_al = clamp_r_ref_live_np(Rt_al, max_tilt_rad=clamp_tilt_rad)
    return build_human_goal540_np(b_al, Rp_al, Rt_al, R_robot)


@dataclass
class TimelineFrameNP:
    t_s: float
    body14: np.ndarray
    R_pel: np.ndarray
    R_tor: np.ndarray
    ik_p: np.ndarray | None = None
    ik_R: np.ndarray | None = None
    ik_q: np.ndarray | None = None
    ik_qd: np.ndarray | None = None


class MorphMimicTeleopPipelineNP:
    """Zero-dependency Pure-NumPy 180 ms Preview Pipeline (`Timeline(DELAY=9, GOAL_K=10)`)."""

    def __init__(
        self,
        *,
        dt: float = 0.02,
        delay_frames: int | None = None,
        use_ik: bool = True,
        ik_iters: int | None = None,
        lazy_ik: bool = False,
        kin_json: Path = DEFAULT_KIN_JSON,
        fgp_foot_lift_boost: bool | None = None,
        upright_pitch_guard: bool | None = None,
        fgp_auto_debias: bool | None = None,
        limits_cfg: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        cfg = load_teleop_limits() if limits_cfg is None else limits_cfg
        self.tp_cfg = dict(cfg["torso_pelvis_orientation"])
        self.rk_cfg = dict(cfg["retargeting_and_ik"])
        self.dt = float(dt)
        self.delay_frames = int(self.rk_cfg["delay_frames"] if delay_frames is None else delay_frames)
        self.use_ik = bool(use_ik)
        self.lazy_ik = bool(lazy_ik)
        self.fgp_foot_lift_boost = bool(
            self.tp_cfg["fgp_foot_lift_boost"] if fgp_foot_lift_boost is None else fgp_foot_lift_boost
        )
        self.upright_pitch_guard = bool(
            self.tp_cfg["upright_pitch_guard"] if upright_pitch_guard is None else upright_pitch_guard
        )
        self.fgp_auto_debias = bool(
            self.tp_cfg["fgp_auto_debias"] if fgp_auto_debias is None else fgp_auto_debias
        )
        self.leg_scale_min = float(self.rk_cfg["leg_scale_min"])
        self.leg_scale_max = float(self.rk_cfg["leg_scale_max"])
        self.stance_half_width_min_m = float(self.rk_cfg["stance_half_width_min_m"])
        self.stance_half_width_max_m = float(self.rk_cfg["stance_half_width_max_m"])
        self.com_x_trim_m = float(self.rk_cfg["com_x_trim_m"])
        self.ik_qd_clip = float(self.rk_cfg["ik_qd_clip_rad_s"])
        self._fgp_spine_pitch_zero: float = math.radians(-4.5)
        self._fgp_spine_roll_zero: float = 0.0
        self._fgp_foot_x_zero: float = 0.0
        self._fgp_debias_init: bool = False
        self._fgp_debias_last_t: float | None = None
        eff_ik_iters = int(self.rk_cfg["ik_iters"] if ik_iters is None else ik_iters)
        ik_cfg_eff = dict(self.rk_cfg, ik_iters=eff_ik_iters)
        self.ik = PureNumpyQ1IK(kin_json=kin_json, n_iters=eff_ik_iters, ik_cfg=ik_cfg_eff) if self.use_ik else None

        self._calibrated = False
        self._scale_xy = 0.525
        self._pel_tilt_bias = np.eye(3, dtype=np.float64)
        self._tor_tilt_bias = np.eye(3, dtype=np.float64)
        self._yaw_align = np.eye(3, dtype=np.float64)
        self._origin_xy_raw = np.zeros(2, dtype=np.float64)
        self._last_raw_sig: np.ndarray | None = None

        self._raw_buf: deque[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=64)
        self._tl_buf: deque[TimelineFrameNP] = deque(maxlen=64)
        self._next_tl_t: float | None = None
        self._prev_ik_q: np.ndarray | None = None

    def reset(self) -> None:
        self._calibrated = False
        self._last_raw_sig = None
        self._raw_buf.clear()
        self._tl_buf.clear()
        self._next_tl_t = None
        self._prev_ik_q = None
        self._fgp_spine_pitch_zero = math.radians(-4.5)
        self._fgp_spine_roll_zero = 0.0
        self._fgp_foot_x_zero = 0.0
        self._fgp_debias_init = False
        self._fgp_debias_last_t = None
        if self.ik is not None:
            self.ik.reset()

    def _calibrate(
        self,
        raw_b14: np.ndarray,
        R_pel_raw: np.ndarray,
        R_tor_raw: np.ndarray,
        l_leg: float,
        robot_yaw_rad: float = 0.0,
    ) -> None:
        self._scale_xy = float(np.clip(Q1_LEG_TOTAL / max(l_leg, 0.40), self.leg_scale_min, self.leg_scale_max))
        self._pel_tilt_bias = _extract_pitch_roll_mat(R_pel_raw)
        self._tor_tilt_bias = _extract_pitch_roll_mat(R_tor_raw)
        yaw_h = math.atan2(float(R_pel_raw[1, 0]), float(R_pel_raw[0, 0]))
        dy = robot_yaw_rad - yaw_h
        c, s = math.cos(dy), math.sin(dy)
        self._yaw_align = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        self._origin_xy_raw = raw_b14[0, :2].copy()
        self._calibrated = True

    def push_raw(
        self,
        t_s: float,
        raw_b14: np.ndarray,
        R_pel_raw: np.ndarray,
        R_tor_raw: np.ndarray,
        l_leg: float,
        *,
        recalibrate: bool = False,
        robot_yaw_rad: float = 0.0,
    ) -> list[TimelineFrameNP]:
        sig = np.concatenate((raw_b14[0], raw_b14[3], raw_b14[6], raw_b14[10]))
        if not recalibrate and self._last_raw_sig is not None:
            if float(np.max(np.abs(sig - self._last_raw_sig))) < 1e-6 and self._raw_buf:
                if t_s - self._raw_buf[-1][0] < 0.08:
                    return []
        self._last_raw_sig = sig.copy()

        if recalibrate or not self._calibrated:
            self._calibrate(raw_b14, R_pel_raw, R_tor_raw, l_leg, robot_yaw_rad=robot_yaw_rad)
            self._raw_buf.clear()
            self._tl_buf.clear()
            self._next_tl_t = t_s
            self._prev_ik_q = None
            if self.ik is not None:
                self.ik.reset()
        elif 0.55 <= l_leg <= 1.15:
            # Gently track true human leg length even if frame-0 was a bent/desk pose
            tgt_sc = float(np.clip(Q1_LEG_TOTAL / l_leg, self.leg_scale_min, self.leg_scale_max))
            self._scale_xy = 0.98 * self._scale_xy + 0.02 * tgt_sc

        b_rot = (raw_b14 - raw_b14[0:1]) @ self._yaw_align.T
        if recalibrate:
            self._fgp_debias_init = False
            self._fgp_debias_last_t = None
        R_pel_al = self._yaw_align @ R_pel_raw
        R_tor_al = self._yaw_align @ R_tor_raw
        if self.fgp_auto_debias:
            Ry_d = yaw_mat_np(R_pel_al).astype(np.float64)
            sc_d = float(np.clip(self._scale_xy, 0.35, 0.65))
            pl_d = (Ry_d.T @ (b_rot[3] - b_rot[0])) * sc_d
            pr_d = (Ry_d.T @ (b_rot[6] - b_rot[0])) * sc_d
            z_low_d = min(float(pl_d[2]), float(pr_d[2]))
            dx_d = abs(float(pl_d[0] - pr_d[0]))
            dz_d = abs(float(pl_d[2] - pr_d[2]))
            fx_mid_d = 0.5 * float(pl_d[0] + pr_d[0])
            sh_d = 0.5 * (b_rot[8] + b_rot[11]) - b_rot[0]
            nrm_d = float(np.linalg.norm(sh_d))
            dt_d = 0.033 if self._fgp_debias_last_t is None else float(np.clip(t_s - self._fgp_debias_last_t, 0.005, 0.10))
            self._fgp_debias_last_t = float(t_s)
            if np.isfinite(nrm_d) and nrm_d >= 0.10:
                u_d = Ry_d.T @ (sh_d / nrm_d)
                uz_d = max(float(u_d[2]), 0.25)
                raw_p_d = math.atan2(float(u_d[0]), uz_d)
                raw_r_d = math.atan2(-float(u_d[1]), uz_d)
                if z_low_d < -0.355 and dx_d < 0.08 and dz_d < 0.025:
                    a_d = 1.0 if not self._fgp_debias_init else (1.0 - math.exp(-dt_d / 0.25))
                    self._fgp_debias_init = True
                elif z_low_d < -0.345 and dz_d < 0.08:
                    a_d = 0.25 if not self._fgp_debias_init else (1.0 - math.exp(-dt_d / 1.0))
                    self._fgp_debias_init = True
                else:
                    a_d = 0.0
                if a_d > 0.0:
                    p_t = float(np.clip(raw_p_d, math.radians(-11.0), math.radians(8.0)))
                    r_t = float(np.clip(raw_r_d, math.radians(-7.0), math.radians(7.0)))
                    fx_t = float(np.clip(fx_mid_d, -0.095, 0.045))
                    self._fgp_spine_pitch_zero += a_d * (p_t - self._fgp_spine_pitch_zero)
                    self._fgp_spine_roll_zero += a_d * (r_t - self._fgp_spine_roll_zero)
                    self._fgp_foot_x_zero += a_d * (fx_t - self._fgp_foot_x_zero)
            R_pel, R_tor = _upright_pelvis_torso_from_skeleton(
                b_rot, R_pel_al, R_tor_al,
                leg_scale=self._scale_xy,
                upright_pitch_guard=self.upright_pitch_guard,
                spine_pitch_zero=self._fgp_spine_pitch_zero,
                spine_roll_zero=self._fgp_spine_roll_zero,
                tp_cfg=self.tp_cfg,
            )
        else:
            R_pel, R_tor = _upright_pelvis_torso_from_skeleton(
                b_rot, R_pel_al, R_tor_al,
                leg_scale=self._scale_xy,
                upright_pitch_guard=self.upright_pitch_guard,
                tp_cfg=self.tp_cfg,
            )
        pel_dxy_raw = raw_b14[0, :2] - self._origin_xy_raw
        pel_xy_q1 = (self._yaw_align[:2, :2] @ pel_dxy_raw) * self._scale_xy
        body14 = uniform_q1_fk_14(
            b_rot, R_pel, R_tor, pel_xy_q1,
            leg_scale=self._scale_xy,
            fgp_foot_lift_boost=self.fgp_foot_lift_boost,
            foot_x_zero=(self._fgp_foot_x_zero if self.fgp_auto_debias else 0.0),
            com_x_trim_m=(0.016 if self.fgp_auto_debias else self.com_x_trim_m),
            stance_half_width_min_m=self.stance_half_width_min_m,
            stance_half_width_max_m=self.stance_half_width_max_m,
        )

        if self._raw_buf and t_s <= self._raw_buf[-1][0]:
            t_s = self._raw_buf[-1][0] + 1e-4
        self._raw_buf.append((float(t_s), body14, R_pel, R_tor))

        emitted: list[TimelineFrameNP] = []
        assert self._next_tl_t is not None
        if t_s - self._next_tl_t > 0.30:
            self._next_tl_t = t_s

        while self._next_tl_t <= t_s + 1e-6:
            tk = self._next_tl_t
            b_k, Rp_k, Rt_k = self._interp_raw(tk)
            ik_p = ik_R = ik_q = ik_qd = None
            if self.ik is not None and not self.lazy_ik:
                ik_p, ik_R, ik_q = self.ik.solve(b_k, Rp_k, Rt_k)
                if self._prev_ik_q is None:
                    ik_qd = np.zeros(NUM_J, dtype=np.float32)
                else:
                    ik_qd = np.clip((ik_q - self._prev_ik_q) / self.dt, -self.ik_qd_clip, self.ik_qd_clip).astype(np.float32)
                self._prev_ik_q = ik_q.copy()

            tf = TimelineFrameNP(
                t_s=tk,
                body14=b_k.astype(np.float32),
                R_pel=Rp_k.astype(np.float32),
                R_tor=Rt_k.astype(np.float32),
                ik_p=ik_p,
                ik_R=ik_R,
                ik_q=ik_q,
                ik_qd=ik_qd,
            )
            self._tl_buf.append(tf)
            emitted.append(tf)
            self._next_tl_t += self.dt
        return emitted

    def _interp_raw(self, t_q: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(self._raw_buf) == 1 or t_q <= self._raw_buf[0][0]:
            _, b, Rp, Rt = self._raw_buf[0]
            return b.copy(), Rp.copy(), Rt.copy()
        if t_q >= self._raw_buf[-1][0]:
            _, b, Rp, Rt = self._raw_buf[-1]
            return b.copy(), Rp.copy(), Rt.copy()
        for i in range(len(self._raw_buf) - 1, 0, -1):
            t0, b0, Rp0, Rt0 = self._raw_buf[i - 1]
            t1, b1, Rp1, Rt1 = self._raw_buf[i]
            if t0 <= t_q <= t1:
                a = (t_q - t0) / max(t1 - t0, 1e-9)
                return (1.0 - a) * b0 + a * b1, _slerp_mat(Rp0, Rp1, a), _slerp_mat(Rt0, Rt1, a)
        _, b, Rp, Rt = self._raw_buf[-1]
        return b.copy(), Rp.copy(), Rt.copy()

    def get_preview_window(self, *, extra_head: int = 0) -> list[TimelineFrameNP] | None:
        if not self._tl_buf:
            return None
        need = GOAL_K + int(extra_head)
        n = len(self._tl_buf)
        if n >= need:
            return [self._tl_buf[n - need + k] for k in range(need)]
        return [self._tl_buf[0]] * (need - n) + list(self._tl_buf)

    def extract_snapshot(
        self,
        *,
        smooth: bool = True,
        solve_ik: bool = True,
    ) -> tuple[V4PreviewSnapshot, TimelineFrameNP] | None:
        """Return immutable 10-frame (180 ms preview) snapshot; lazily solves IK only when needed."""
        win_ext = self.get_preview_window(extra_head=1 if smooth else 0)
        if win_ext is None:
            return None
        if solve_ik and self.ik is not None:
            # If IK was paused (e.g., while in Planner mode), reset warm-start so win_ext[0]
            # snaps directly to the operator's current heading instead of lagging 70-120 deg!
            if win_ext[0].ik_q is None:
                self.ik.reset()
                self._prev_ik_q = None
            # Solve ONLY missing frames inside the preview window (1 new frame/tick during live 50 Hz!)
            seen_ids: set[int] = set()
            for fr in win_ext:
                fid = id(fr)
                if fid in seen_ids or fr.ik_q is not None:
                    continue
                seen_ids.add(fid)
                ik_p, ik_R, ik_q = self.ik.solve(fr.body14, fr.R_pel, fr.R_tor)
                if self._prev_ik_q is None:
                    ik_qd = np.zeros(NUM_J, dtype=np.float32)
                else:
                    ik_qd = np.clip((ik_q - self._prev_ik_q) / self.dt, -self.ik_qd_clip, self.ik_qd_clip).astype(np.float32)
                self._prev_ik_q = ik_q.copy()
                fr.ik_p, fr.ik_R, fr.ik_q, fr.ik_qd = ik_p, ik_R, ik_q, ik_qd
        win = win_ext[1:] if smooth else win_ext
        q_w = qd_w = p_w = R_w = None
        if win[0].ik_q is not None:
            if smooth:
                q_sm = _binomial_smooth_seq(np.stack([w.ik_q for w in win_ext], axis=0))
                p_sm = _binomial_smooth_seq(np.stack([w.ik_p for w in win_ext], axis=0))
                qd_sm = np.clip(np.gradient(q_sm, self.dt, axis=0), -10.0, 10.0).astype(np.float32)
                q_w, p_w, qd_w = q_sm[1:], p_sm[1:], qd_sm[1:]
            else:
                q_w = np.stack([w.ik_q for w in win], axis=0)
                qd_w = np.stack([w.ik_qd for w in win], axis=0)
                p_w = np.stack([w.ik_p for w in win], axis=0)
            R_w = np.stack([w.ik_R for w in win], axis=0)
        b_w = np.stack([w.body14 for w in win], axis=0)
        Rp_w = np.stack([w.R_pel for w in win], axis=0)
        Rt_w = np.stack([w.R_tor for w in win], axis=0)
        return V4PreviewSnapshot(q_w=q_w, qd_w=qd_w, p_w=p_w, R_w=R_w, body14_w=b_w, Rp_w=Rp_w, Rt_w=Rt_w), win[0]

    def get_motion_goal530(
        self,
        R_robot: np.ndarray,
        *,
        smooth: bool = True,
        clamp_tilt_rad: float = 0.5585,
        freeze_hold: bool = False,
    ) -> tuple[np.ndarray, TimelineFrameNP] | None:
        if freeze_hold and self._tl_buf:
            last = self._tl_buf[-1]
            if last.ik_q is None:
                return None
            q_w = np.repeat(last.ik_q[None, :], GOAL_K, axis=0)
            qd_w = np.zeros((GOAL_K, NUM_J), dtype=np.float32)
            p_w = np.repeat(last.ik_p[None, :], GOAL_K, axis=0)
            R_w = np.repeat(last.ik_R[None, :, :], GOAL_K, axis=0)
            if clamp_tilt_rad > 0.0:
                R_w = clamp_r_ref_live_np(R_w, max_tilt_rad=clamp_tilt_rad)
            return build_motion_goal530_np(q_w, qd_w, p_w, R_w, R_robot), last

        win_ext = self.get_preview_window(extra_head=1 if smooth else 0)
        if win_ext is None or win_ext[-GOAL_K].ik_q is None:
            return None
        if smooth:
            q_ext = np.stack([w.ik_q for w in win_ext], axis=0)     # (11, 22)
            p_ext = np.stack([w.ik_p for w in win_ext], axis=0)     # (11, 3)
            q_sm = _binomial_smooth_seq(q_ext)
            p_sm = _binomial_smooth_seq(p_ext)
            qd_sm = np.clip(np.gradient(q_sm, self.dt, axis=0), -10.0, 10.0).astype(np.float32)
            q_w = q_sm[1:]
            p_w = p_sm[1:]
            qd_w = qd_sm[1:]
            win = win_ext[1:]
        else:
            win = win_ext
            q_w = np.stack([w.ik_q for w in win], axis=0)
            qd_w = np.stack([w.ik_qd for w in win], axis=0)
            p_w = np.stack([w.ik_p for w in win], axis=0)
        R_w = np.stack([w.ik_R for w in win], axis=0)
        if clamp_tilt_rad > 0.0:
            R_w = clamp_r_ref_live_np(R_w, max_tilt_rad=clamp_tilt_rad)
        return build_motion_goal530_np(q_w, qd_w, p_w, R_w, R_robot), win[0]

    def get_human_goal540(
        self,
        R_robot: np.ndarray,
        *,
        smooth: bool = False,
        clamp_tilt_rad: float = 0.5585,
        freeze_hold: bool = False,
    ) -> tuple[np.ndarray, TimelineFrameNP] | None:
        if freeze_hold and self._tl_buf:
            last = self._tl_buf[-1]
            b_w = np.repeat(last.body14[None, :, :], GOAL_K, axis=0)
            Rp_w = np.repeat(last.R_pel[None, :, :], GOAL_K, axis=0)
            Rt_w = np.repeat(last.R_tor[None, :, :], GOAL_K, axis=0)
            if clamp_tilt_rad > 0.0:
                Rp_w = clamp_r_ref_live_np(Rp_w, max_tilt_rad=clamp_tilt_rad)
                Rt_w = clamp_r_ref_live_np(Rt_w, max_tilt_rad=clamp_tilt_rad)
            return build_human_goal540_np(b_w, Rp_w, Rt_w, R_robot), last

        win_ext = self.get_preview_window(extra_head=1 if smooth else 0)
        if win_ext is None:
            return None
        if smooth:
            b_w = _binomial_smooth_seq(np.stack([w.body14 for w in win_ext], axis=0))[1:]
            win = win_ext[1:]
        else:
            win = win_ext
            b_w = np.stack([w.body14 for w in win], axis=0)
        Rp_w = np.stack([w.R_pel for w in win], axis=0)
        Rt_w = np.stack([w.R_tor for w in win], axis=0)
        if clamp_tilt_rad > 0.0:
            Rp_w = clamp_r_ref_live_np(Rp_w, max_tilt_rad=clamp_tilt_rad)
            Rt_w = clamp_r_ref_live_np(Rt_w, max_tilt_rad=clamp_tilt_rad)
        return build_human_goal540_np(b_w, Rp_w, Rt_w, R_robot), win[0]
