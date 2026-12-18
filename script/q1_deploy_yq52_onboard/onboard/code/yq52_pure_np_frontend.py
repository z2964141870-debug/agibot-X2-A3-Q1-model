"""Portable Q1 reference path. Angles are radians, positions metres, times seconds.

Implements the PICO-only branch of the YQ-47/49/50 causal mapper, constrained
22-joint projector, YQ-51/52 observation codec and target bridge. Projection
runs in float64. Each emitted pose and all actor inputs use the training
float32 layout. All assets, including the collision hulls, are local.
"""
from __future__ import annotations

from collections import Counter, deque
import copy
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter_ns

import numpy as np


_CONFIG = Path(__file__).resolve().parent.parent / "config"
KIN_JSON = _CONFIG / "q1_kin_params.json"
_REST = _CONFIG / "smpl_neutral_rest24.npz"
_REST_B64_JSON = _CONFIG / "smpl_neutral_rest24.b64.json"
if not _REST.is_file() and _REST_B64_JSON.is_file():
    import base64 as _b64
    import os as _os
    _meta = json.loads(_REST_B64_JSON.read_text(encoding="utf-8"))
    _raw_npz = _b64.b64decode(_meta["base64"])
    if hashlib.sha256(_raw_npz).hexdigest() != "7b66e2e853420a185340b049b92ca4fecb4fd9c77ea0a87507c0e4f3e7a1a163":
        raise ValueError("Corrupted smpl_neutral_rest24.b64.json")
    _tmp = _REST.with_suffix(f".tmp.{_os.getpid()}")
    _tmp.write_bytes(_raw_npz)
    _tmp.replace(_REST)
if hashlib.sha256(KIN_JSON.read_bytes()).hexdigest() != "44585eb66aa5f6d96f44a5121d79393325a40a5bac61775ad712a3337b68ad79":
    raise ValueError("Q1 kinematic asset hash mismatch")
if hashlib.sha256(_REST.read_bytes()).hexdigest() != "7b66e2e853420a185340b049b92ca4fecb4fd9c77ea0a87507c0e4f3e7a1a163":
    raise ValueError("SMPL rest pose or Q1 geometry asset hash mismatch")

# The archive contains pelvis-centred SMPL_NEUTRAL in robot axes and the
# inertials, active contact primitives and convex hulls of Q1 v3. These were
# exported once from the pinned XML (SHA-256 837de014fa01baaa70e6b59a0e3826ebcc349bd02369eded3b2dd99d5c3e2df4).
with np.load(_REST, allow_pickle=False) as _assets:
    _REST_J = _assets["J"]
    _BODY_MASS_W = _assets["q1_mw"]
    _BODY_IPOS = _assets["q1_ipos"]
    _G_BODY = _assets["q1_body"]
    _G_TYPE = _assets["q1_types"]
    _G_POS = _assets["q1_pos"]
    _G_QUAT = _assets["q1_quat"]
    _G_SIZE = _assets["q1_sz"]
    _MESH = {b: _assets[f"q1_mesh_{b}"] for b in (6, 12, 25)}


def smpl_rest_robot():
    return _REST_J.copy()


# YQ-52 physical and observation contract


CTRL_HZ = 50
CTRL_DT = 0.02
SIM_HZ = 500
SIM_DT = 0.002
SUBSTEPS = 10
NOMINAL_EVAL_DELAY_SUBSTEPS = 4  # 8 ms nominal actuator delay matching historical v5.2/YQ49 benchmark

PREVIEW_DELAY_TICKS = 9       # 180 ms nominal causal delay: command frame t = n - 9
REF_WINDOW_FRAMES = 11        # [t-1, t, t+1, ..., t+9]
GOAL_FRAMES = 10              # [t, t+1, ..., t+9]
FEEDBACK_FRAMES = 4           # [t, t+1, t+2, t+3]

NUM_JOINTS = 22
OBS_DIM = 72
HIST_LEN = 10
OBS_FLAT_DIM = OBS_DIM * HIST_LEN  # 720
GOAL_FRAME_DIM = 61
GOAL_DIM = GOAL_FRAMES * GOAL_FRAME_DIM  # 610
FEEDBACK_DIM = 166
Q1_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_roll_joint", "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
)

Q1_DEFAULT_Q_22 = (
    -0.09, -0.02, -0.02, 0.22, -0.13, 0.0,
    -0.09,  0.02,  0.02, 0.22, -0.13, 0.0,
     0.00,  0.00,
     0.00,  0.18,  0.00, 1.40,
     0.00, -0.18,  0.00, 1.40,
)

ACTION_CLIP = 4.0
ACTION_SCALE = 0.5
BRIDGE_SLEW_RAD = 0.20
BRIDGE_BOX_RAD = 2.0
BRIDGE_ENGAGE_STEPS = 5
BRIDGE_DQ_TAU_SCALE = 0.5

KP_NOMINAL_22 = (
    40.0, 40.0, 40.0, 40.0, 20.0, 10.0,
    40.0, 40.0, 40.0, 40.0, 20.0, 10.0,
    80.0, 80.0,
    80.0, 80.0, 80.0, 80.0,
    80.0, 80.0, 80.0, 80.0,
)
KD_NOMINAL_22 = (
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    2.0, 2.0,
    2.0, 2.0, 2.0, 2.0,
    2.0, 2.0, 2.0, 2.0,
)
EFFORT_LIMIT_NM_22 = (
    34.0, 34.0, 34.0, 34.0, 21.0, 21.0,
    34.0, 34.0, 34.0, 34.0, 21.0, 21.0,
    34.0, 34.0,
    21.0, 21.0, 21.0, 21.0,
    21.0, 21.0, 21.0, 21.0,
)
TRACKED_14 = (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 19, 21, 23, 24)
SMPL_14 = (0, 1, 4, 7, 2, 5, 8, 9, 16, 18, 20, 17, 19, 21)
PARENT_14 = (-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 7, 11, 12)
SWAP_14 = (0, 4, 5, 6, 1, 2, 3, 7, 11, 12, 13, 8, 9, 10)

ENDPOINTS_4 = (3, 6, 10, 13)  # left_ankle, right_ankle, left_wrist, right_wrist
ANKLES_2 = (3, 6)
WRISTS_2 = (10, 13)

Q1_FOOT_SPHERE_RADIUS_M = 0.002
Q1_FOOT_SPHERES_5 = (
    (-0.050,  0.023, -0.0391),
    (-0.050, -0.023, -0.0391),
    ( 0.095,  0.023, -0.0391),
    ( 0.095, -0.023, -0.0391),
    ( 0.120,  0.000, -0.0350),  # 5th toe sphere sits +4.1 mm above flat corner bottoms
)
Q1_FLAT_ANKLE_Z_M = 0.0391 + Q1_FOOT_SPHERE_RADIUS_M  # 0.0411 m
Q1_FIFTH_SPHERE_FLAT_OFFSET_M = 0.0391 - 0.0350       # +0.0041 m

Q1_ELBOW_MIN_REACH_M = 0.11263
Q1_ARM_SAFE_MIN_REACH_M = 0.1140
Q1_ARM_SAFE_MAX_REACH_M = 0.2650

CGFA_GAMMA_LOCO = 0.96
CGFA_BOUND_M = 0.25


def _load_joint_limits_np() -> tuple[np.ndarray, np.ndarray]:
    cfg = json.loads(KIN_JSON.read_text())
    q_lo = np.asarray(cfg["q_lo"], dtype=np.float32)
    q_hi = np.asarray(cfg["q_hi"], dtype=np.float32)
    if q_lo.shape != (NUM_JOINTS,) or q_hi.shape != (NUM_JOINTS,):
        raise ValueError("Invalid joint limit shape in q1_kin_params.json")
    return q_lo, q_hi


Q_LO_NP, Q_HI_NP = _load_joint_limits_np()
DEFAULT_Q_NP = np.asarray(Q1_DEFAULT_Q_22, dtype=np.float32)
KP_NP = np.asarray(KP_NOMINAL_22, dtype=np.float32)
KD_NP = np.asarray(KD_NOMINAL_22, dtype=np.float32)
EFF_NP = np.asarray(EFFORT_LIMIT_NM_22, dtype=np.float32)
DQ_TAU_NP = (BRIDGE_DQ_TAU_SCALE * EFF_NP / KP_NP).astype(np.float32)
ENV_LO_NP = (Q_LO_NP - DQ_TAU_NP).astype(np.float32)
ENV_HI_NP = (Q_HI_NP + DQ_TAU_NP).astype(np.float32)
BOX_LO_NP = (DEFAULT_Q_NP - BRIDGE_BOX_RAD).astype(np.float32)
BOX_HI_NP = (DEFAULT_Q_NP + BRIDGE_BOX_RAD).astype(np.float32)
STATIC_LO_NP = np.maximum(ENV_LO_NP, BOX_LO_NP).astype(np.float32)
STATIC_HI_NP = np.minimum(ENV_HI_NP, BOX_HI_NP).astype(np.float32)
RAMP_ALPHA_NP = (np.arange(1, SUBSTEPS + 1, dtype=np.float32) / float(SUBSTEPS))


def apply_bridge_np(
    a_raw: np.ndarray,
    q_meas: np.ndarray,
    qd_meas: np.ndarray,
    u_prev: np.ndarray,
    q_init: np.ndarray | None = None,
    age_step: int | np.ndarray = 5,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Pure-NumPy FP32 interval-intersection bridge returning `(u_sent, a_sent, telemetry)`."""
    a_r = np.asarray(a_raw, dtype=np.float32)
    q_m = np.asarray(q_meas, dtype=np.float32)
    qd_m = np.asarray(qd_meas, dtype=np.float32)
    u_p = np.asarray(u_prev, dtype=np.float32)
    if a_r.ndim not in (1, 2) or a_r.shape[-1] != NUM_JOINTS:
        raise ValueError(f"apply_bridge_np requires a_raw shape (22,) or (B, 22), got {a_r.shape}")
    if q_m.shape != a_r.shape or qd_m.shape != a_r.shape or u_p.shape != a_r.shape:
        raise ValueError(
            f"apply_bridge_np state shape mismatch vs a_raw {a_r.shape}: q={q_m.shape}, qd={qd_m.shape}, u_prev={u_p.shape}"
        )
    if not (np.all(np.isfinite(a_r)) and np.all(np.isfinite(q_m)) and np.all(np.isfinite(qd_m)) and np.all(np.isfinite(u_p))):
        raise ValueError("apply_bridge_np received non-finite input tensor")

    a_clip = np.clip(a_r, -ACTION_CLIP, ACTION_CLIP).astype(np.float32)
    q_req = (DEFAULT_Q_NP + np.float32(ACTION_SCALE) * a_clip).astype(np.float32)

    if q_init is not None and BRIDGE_ENGAGE_STEPS > 0:
        q_i = np.asarray(q_init, dtype=np.float32)
        age = np.asarray(age_step, dtype=np.int64)
        active = age < BRIDGE_ENGAGE_STEPS
        frac = np.clip((age.astype(np.float32) + 1.0) / float(BRIDGE_ENGAGE_STEPS), 0.0, 1.0)
        blend = (0.5 * (1.0 - np.cos(np.float32(math.pi) * frac))).astype(np.float32)
        if blend.ndim < q_req.ndim:
            blend = np.expand_dims(blend, axis=-1)
            active = np.expand_dims(active, axis=-1)
        q_eng = np.where(active, q_i + blend * (q_req - q_i), q_req).astype(np.float32)
    else:
        q_eng = q_req

    # Kinematic feasible interval: static (envelope ∩ box) intersected with slew around u_prev
    u_p_safe = np.clip(u_p, STATIC_LO_NP, STATIC_HI_NP).astype(np.float32)
    slew_lo = (u_p_safe - np.float32(BRIDGE_SLEW_RAD)).astype(np.float32)
    slew_hi = (u_p_safe + np.float32(BRIDGE_SLEW_RAD)).astype(np.float32)
    kin_lo = np.maximum(STATIC_LO_NP, slew_lo).astype(np.float32)
    kin_hi = np.minimum(STATIC_HI_NP, slew_hi).astype(np.float32)

    # Nominal PD torque-safe interval at current measured (q_m, qd_m)
    q_zero_tau = (q_m + (KD_NP * qd_m) / KP_NP).astype(np.float32)
    dq_pd = (EFF_NP / KP_NP).astype(np.float32)
    pd_lo = (q_zero_tau - dq_pd).astype(np.float32)
    pd_hi = (q_zero_tau + dq_pd).astype(np.float32)

    all_lo = np.maximum(kin_lo, pd_lo).astype(np.float32)
    all_hi = np.minimum(kin_hi, pd_hi).astype(np.float32)
    infeasible = all_lo > all_hi

    u_feas = np.minimum(np.maximum(q_eng, all_lo), all_hi).astype(np.float32)
    u_fallback = np.minimum(np.maximum(q_zero_tau, kin_lo), kin_hi).astype(np.float32)
    u_sent = np.where(infeasible, u_fallback, u_feas).astype(np.float32)
    a_sent = np.clip((u_sent - DEFAULT_Q_NP) / np.float32(ACTION_SCALE), -ACTION_CLIP, ACTION_CLIP).astype(np.float32)

    tau_final = np.abs(KP_NP * (u_sent - q_m) - KD_NP * qd_m).astype(np.float32)
    pd_excess_nm = np.maximum(np.float32(0.0), tau_final - EFF_NP).astype(np.float32)
    u_kin_only = np.minimum(np.maximum(q_eng, STATIC_LO_NP), STATIC_HI_NP).astype(np.float32)
    u_pd_only = np.minimum(np.maximum(u_kin_only, pd_lo), pd_hi).astype(np.float32)

    telemetry = {
        "req_clipped": (np.abs(a_r) > ACTION_CLIP).astype(np.float32),
        "pd_projected": ((np.abs(u_pd_only - u_kin_only) > 1e-6) | infeasible).astype(np.float32),
        "slew_limited": (np.abs(u_sent - u_pd_only) > 1e-6).astype(np.float32),
        "infeasible_interval": infeasible.astype(np.float32),
        "final_pd_excess_nm": pd_excess_nm,
        "bridge_delta": np.abs(a_sent - a_clip).astype(np.float32),
    }
    return u_sent, a_sent, telemetry

def delayed_substep_targets_meas_np(
    u_prev2: np.ndarray,
    u_prev: np.ndarray,
    u_sent: np.ndarray,
    delay_steps: int | np.ndarray,
) -> np.ndarray:
    """NumPy mirror of `delayed_substep_targets_meas` for parity verification & CPU replay."""
    u_p2 = np.asarray(u_prev2, dtype=np.float32)
    u_p1 = np.asarray(u_prev, dtype=np.float32)
    u_s = np.asarray(u_sent, dtype=np.float32)
    batched = u_s.ndim == 2
    if not batched:
        u_p2, u_p1, u_s = u_p2[None], u_p1[None], u_s[None]
    B = u_s.shape[0]
    a = RAMP_ALPHA_NP[None, :, None]
    prev_ramp = (1.0 - a) * u_p2[:, None, :] + a * u_p1[:, None, :]
    curr_ramp = (1.0 - a) * u_p1[:, None, :] + a * u_s[:, None, :]
    ring20 = np.concatenate((prev_ramp, curr_ramp), axis=1)

    d_flat = np.asarray(delay_steps, dtype=np.int64).reshape(-1)
    if d_flat.size == 1:
        d_vec = np.broadcast_to(d_flat.reshape(1, 1), (B, 1))
    elif d_flat.size == B:
        d_vec = d_flat.reshape(B, 1)
    else:
        raise ValueError(f"delay_steps length {d_flat.size} must be 1 or batch size {B}")
    d_clamped = np.clip(d_vec, 0, SUBSTEPS)
    idx = np.arange(SUBSTEPS, 2 * SUBSTEPS, dtype=np.int64)[None, :] - d_clamped
    rows = np.arange(B)[:, None]
    out = ring20[rows, idx]
    return out if batched else out[0]


# Measured FK, stance odometry and actor features. Preserve the training
# operation order and explicit casts, especially across NumPy versions.


EFFORT_NP = np.asarray(EFFORT_LIMIT_NM_22, dtype=np.float32)
FOOT_SPHERES_NP = np.asarray(Q1_FOOT_SPHERES_5, dtype=np.float32)  # (5, 3)


def _mm3_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (
        a[..., 0:1] * b[..., 0:1, :]
        + a[..., 1:2] * b[..., 1:2, :]
        + a[..., 2:3] * b[..., 2:3, :]
    ).astype(np.float32)


def _mv3_np(m: np.ndarray, v: np.ndarray) -> np.ndarray:
    return (
        m[..., :, 0] * v[..., 0:1]
        + m[..., :, 1] * v[..., 1:2]
        + m[..., :, 2] * v[..., 2:3]
    ).astype(np.float32)


def _shepperd_unit_quat_np(R: np.ndarray) -> np.ndarray:
    m = np.asarray(R, dtype=np.float32)
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]

    qw = np.float32(0.5) * np.sqrt(np.maximum(np.float32(1.0) + m00 + m11 + m22, np.float32(0.0)) + np.float32(1e-12))
    qx = np.float32(0.5) * np.sqrt(np.maximum(np.float32(1.0) + m00 - m11 - m22, np.float32(0.0)) + np.float32(1e-12))
    qy = np.float32(0.5) * np.sqrt(np.maximum(np.float32(1.0) - m00 + m11 - m22, np.float32(0.0)) + np.float32(1e-12))
    qz = np.float32(0.5) * np.sqrt(np.maximum(np.float32(1.0) - m00 - m11 + m22, np.float32(0.0)) + np.float32(1e-12))

    c0 = np.stack((qw, (m21 - m12) / (4.0 * qw), (m02 - m20) / (4.0 * qw), (m10 - m01) / (4.0 * qw)), axis=-1)
    c1 = np.stack(((m21 - m12) / (4.0 * qx), qx, (m01 + m10) / (4.0 * qx), (m02 + m20) / (4.0 * qx)), axis=-1)
    c2 = np.stack(((m02 - m20) / (4.0 * qy), (m01 + m10) / (4.0 * qy), qy, (m12 + m21) / (4.0 * qy)), axis=-1)
    c3 = np.stack(((m10 - m01) / (4.0 * qz), (m02 + m20) / (4.0 * qz), (m12 + m21) / (4.0 * qz), qz), axis=-1)
    cands = np.stack((c0, c1, c2, c3), axis=-2).astype(np.float32)
    idx = np.argmax(np.stack((qw, qx, qy, qz), axis=-1), axis=-1)
    q = np.take_along_axis(cands, idx[..., None, None], axis=-2).squeeze(-2)
    qn = np.maximum(np.sqrt(np.sum(q * q, axis=-1, keepdims=True)), np.float32(1e-8))
    return (q / qn).astype(np.float32)


def yaw_mat_np(R: np.ndarray) -> np.ndarray:
    Rf = np.asarray(R, dtype=np.float32)
    q = _shepperd_unit_quat_np(Rf)
    qw, qz = q[..., 0], q[..., 3]
    den_pol = qw * qw + qz * qz
    r_xy_sq = Rf[..., 2, 0] * Rf[..., 2, 0] + Rf[..., 2, 1] * Rf[..., 2, 1]
    is_exact_inv = (Rf[..., 2, 2] < np.float32(0.0)) & ((r_xy_sq < np.float32(1e-12)) | (den_pol < np.float32(1e-12)))

    safe_pol = np.where(is_exact_inv, np.float32(1.0), np.maximum(den_pol, np.float32(1e-20))).astype(np.float32)
    c_pol = ((qw * qw - qz * qz) / safe_pol).astype(np.float32)
    s_pol = ((np.float32(2.0) * qw * qz) / safe_pol).astype(np.float32)

    fx, fy = Rf[..., 0, 0], Rf[..., 1, 0]
    n_fb = np.sqrt(fx * fx + fy * fy + np.float32(1e-16))
    c_fb = np.where(n_fb >= np.float32(1e-5), fx / n_fb, np.float32(1.0)).astype(np.float32)
    s_fb = np.where(n_fb >= np.float32(1e-5), fy / n_fb, np.float32(0.0)).astype(np.float32)

    c = np.where(is_exact_inv, c_fb, c_pol).astype(np.float32)
    s = np.where(is_exact_inv, s_fb, s_pol).astype(np.float32)
    z = np.zeros_like(c, dtype=np.float32)
    o = np.ones_like(c, dtype=np.float32)
    return np.stack((c, -s, z, s, c, z, z, z, o), axis=-1).reshape(Rf.shape[:-2] + (3, 3))


def so3_log_np(R: np.ndarray) -> np.ndarray:
    m = np.asarray(R, dtype=np.float32)
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]

    qw = np.float32(0.5) * np.sqrt(np.maximum(np.float32(1.0) + m00 + m11 + m22, np.float32(1e-12)))
    qx = np.float32(0.5) * np.sqrt(np.maximum(np.float32(1.0) + m00 - m11 - m22, np.float32(1e-12)))
    qy = np.float32(0.5) * np.sqrt(np.maximum(np.float32(1.0) - m00 + m11 - m22, np.float32(1e-12)))
    qz = np.float32(0.5) * np.sqrt(np.maximum(np.float32(1.0) - m00 - m11 + m22, np.float32(1e-12)))

    c0 = np.stack((qw, (m21 - m12) / (4.0 * qw), (m02 - m20) / (4.0 * qw), (m10 - m01) / (4.0 * qw)), axis=-1)
    c1 = np.stack(((m21 - m12) / (4.0 * qx), qx, (m01 + m10) / (4.0 * qx), (m02 + m20) / (4.0 * qx)), axis=-1)
    c2 = np.stack(((m02 - m20) / (4.0 * qy), (m01 + m10) / (4.0 * qy), qy, (m12 + m21) / (4.0 * qy)), axis=-1)
    c3 = np.stack(((m10 - m01) / (4.0 * qz), (m02 + m20) / (4.0 * qz), (m12 + m21) / (4.0 * qz), qz), axis=-1)
    cands = np.stack((c0, c1, c2, c3), axis=-2).astype(np.float32)
    idx = np.argmax(np.stack((qw, qx, qy, qz), axis=-1), axis=-1)
    q = np.take_along_axis(cands, idx[..., None, None], axis=-2).squeeze(-2)
    qn = np.maximum(np.sqrt(np.sum(q * q, axis=-1, keepdims=True)), np.float32(1e-8))
    q = (q / qn).astype(np.float32)

    w_comp = q[..., 0:1]
    vx, vy, vz = q[..., 1:2], q[..., 2:3], q[..., 3:4]
    axis_pos = np.where(
        np.abs(vz) > np.float32(1e-5),
        vz >= 0.0,
        np.where(np.abs(vy) > np.float32(1e-5), vy >= 0.0, vx >= 0.0),
    )
    pos_hemi = np.where(np.abs(w_comp) > np.float32(1e-5), w_comp >= 0.0, axis_pos)
    q = np.where(pos_hemi, q, -q).astype(np.float32)

    vec = q[..., 1:]
    w_pos = np.maximum(q[..., 0:1], np.float32(0.0))
    sin_half = np.sqrt(np.sum(vec * vec, axis=-1, keepdims=True) + np.float32(1e-16))
    half_ang = np.arctan2(sin_half, w_pos).astype(np.float32)
    safe_sin = np.where(sin_half < np.float32(1e-4), np.float32(1.0), sin_half)
    scale = np.where(
        sin_half < np.float32(1e-4),
        np.float32(2.0) / np.maximum(w_pos, np.float32(0.5)),
        np.float32(2.0) * half_ang / safe_sin,
    ).astype(np.float32)
    return (vec * scale).astype(np.float32)


def rows6_np(R: np.ndarray) -> np.ndarray:
    return np.asarray(R, dtype=np.float32)[..., :2, :].reshape(R.shape[:-2] + (6,))


def tilt_from_gravity_np(gravity_body: np.ndarray) -> np.ndarray:
    g = np.asarray(gravity_body, dtype=np.float32)
    g_norm_sq = np.sum(g * g, axis=-1, keepdims=True)
    ez = np.zeros_like(g, dtype=np.float32)
    ez[..., 2] = np.float32(1.0)
    u = np.where(
        g_norm_sq > np.float32(1e-10),
        -g / np.sqrt(g_norm_sq + np.float32(1e-12)),
        ez,
    ).astype(np.float32)

    ux, uy, uz = u[..., 0], u[..., 1], u[..., 2]
    r_xy_sq = ux * ux + uy * uy
    inv = (uz < np.float32(0.0)) & (r_xy_sq < np.float32(1e-12))
    safe_r_xy_sq = np.where(r_xy_sq >= np.float32(1e-12), r_xy_sq, np.float32(1.0)).astype(np.float32)
    k_pos = (np.float32(1.0) / (np.float32(1.0) + np.maximum(uz, np.float32(0.0)))).astype(np.float32)
    k_neg = ((np.float32(1.0) - uz) / safe_r_xy_sq).astype(np.float32)
    k = np.where(uz >= np.float32(0.0), k_pos, k_neg).astype(np.float32)

    m00 = np.where(inv, np.float32(1.0), np.float32(1.0) - ux * ux * k).astype(np.float32)
    m01 = np.where(inv, np.float32(0.0), -ux * uy * k).astype(np.float32)
    m02 = (-ux).astype(np.float32)
    m10 = m01
    m11 = np.where(inv, np.float32(-1.0), np.float32(1.0) - uy * uy * k).astype(np.float32)
    m12 = (-uy).astype(np.float32)
    return np.stack((m00, m01, m02, m10, m11, m12, ux, uy, uz), axis=-1).reshape(g.shape[:-1] + (3, 3))


def _load_kin_arrays():
    cfg = json.loads(KIN_JSON.read_text())
    off_p = np.asarray(cfg["off_p"], dtype=np.float32)
    off_q = np.asarray(cfg["off_q_wxyz"], dtype=np.float32)
    axes = np.asarray(cfg["axes"], dtype=np.float32)
    parent = [int(x) for x in cfg["parent"]]
    joint_idx = [int(x) for x in cfg["joint_idx"]]

    def q2m(q):
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        s = 2.0 / np.sum(q * q, axis=-1)
        return np.stack(
            (
                1.0 - s * (y * y + z * z), s * (x * y - w * z), s * (x * z + w * y),
                s * (x * y + w * z), 1.0 - s * (x * x + z * z), s * (y * z - w * x),
                s * (x * z - w * y), s * (y * z + w * x), 1.0 - s * (x * x + y * y),
            ),
            axis=-1,
        ).reshape(-1, 3, 3).astype(np.float32)

    off_R = q2m(off_q)
    q_tp = np.zeros(NUM_JOINTS, dtype=np.float32)
    q_tp[[15, 17, 19, 21]] = np.array([1.0, 1.0, -1.0, 1.0], dtype=np.float32) * (np.pi / 2.0)
    rot_tp = np.tile(np.eye(3, dtype=np.float32), (len(parent), 1, 1))
    for i in range(1, len(parent)):
        pi = parent[i]
        rb = _mm3_np(rot_tp[pi], off_R[i])
        j = joint_idx[i]
        if j >= 0:
            ax = axes[i]
            ang = float(q_tp[j])
            c, s = np.float32(np.cos(ang)), np.float32(np.sin(ang))
            K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]], dtype=np.float32)
            rj = np.eye(3, dtype=np.float32) + K * s + _mm3_np(K, K) * (np.float32(1.0) - c)
            rot_tp[i] = _mm3_np(rb, rj)
        else:
            rot_tp[i] = rb
    tpose_inv14 = rot_tp[list(TRACKED_14)].swapaxes(-1, -2).copy()
    return cfg, off_p, off_R, axes, parent, joint_idx, tpose_inv14


_KIN_CFG, _OFF_P, _OFF_R, _AXES, _FK_PARENT, _JOINT_IDX, _TPOSE_INV14 = _load_kin_arrays()


def fk14_with_vel_np(
    q: np.ndarray,
    qd: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q_f = np.asarray(q, dtype=np.float32)
    batched = q_f.ndim == 2
    if not batched:
        q_f = q_f[None]
    qd_f = np.zeros_like(q_f) if qd is None else np.asarray(qd, dtype=np.float32).reshape(q_f.shape)
    B = q_f.shape[0]
    n_b = len(_FK_PARENT)
    pos = np.zeros((B, n_b, 3), dtype=np.float32)
    rot = np.broadcast_to(np.eye(3, dtype=np.float32), (B, n_b, 3, 3)).copy()
    vel = np.zeros((B, n_b, 3), dtype=np.float32)
    omg = np.zeros((B, n_b, 3), dtype=np.float32)
    eye3 = np.eye(3, dtype=np.float32)
    for i in range(1, 25):
        pi = _FK_PARENT[i]
        dp = _mv3_np(rot[:, pi], _OFF_P[i][None])
        pos[:, i] = pos[:, pi] + dp
        vel[:, i] = vel[:, pi] + np.cross(omg[:, pi], dp, axis=-1).astype(np.float32)
        r_base = _mm3_np(rot[:, pi], _OFF_R[i][None])
        j = _JOINT_IDX[i]
        if j >= 0:
            ax = _AXES[i]
            a = q_f[:, j]
            s = np.sin(a).astype(np.float32)[:, None, None]
            c = np.cos(a).astype(np.float32)[:, None, None]
            K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]], dtype=np.float32)
            K2 = _mm3_np(K, K)
            rj = eye3[None] + K[None] * s + K2[None] * (np.float32(1.0) - c)
            rot[:, i] = _mm3_np(r_base, rj)
            ax_w = _mv3_np(r_base, ax[None])
            omg[:, i] = omg[:, pi] + ax_w * qd_f[:, j : j + 1]
        else:
            rot[:, i] = r_base
            omg[:, i] = omg[:, pi]
    idx14 = list(TRACKED_14)
    p14 = pos[:, idx14]
    rb14 = _mm3_np(rot[:, idx14], _TPOSE_INV14[None])
    v14 = vel[:, idx14]
    w14 = omg[:, idx14]
    if not batched:
        return p14[0], rb14[0], v14[0], w14[0]
    return p14, rb14, v14, w14


def estimate_foot_vel_np(
    q_meas: np.ndarray,
    qd_meas: np.ndarray,
    omega_body: np.ndarray,
    gravity_body: np.ndarray,
    ref_contact: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q_m = np.asarray(q_meas, dtype=np.float32)
    batched = q_m.ndim == 2
    if not batched:
        q_m = q_m[None]
        qd_m = np.asarray(qd_meas, dtype=np.float32)[None]
        om = np.asarray(omega_body, dtype=np.float32)[None]
        gb = np.asarray(gravity_body, dtype=np.float32)[None]
        rc = np.asarray(ref_contact, dtype=np.float32)[None]
    else:
        qd_m = np.asarray(qd_meas, dtype=np.float32)
        om = np.asarray(omega_body, dtype=np.float32)
        gb = np.asarray(gravity_body, dtype=np.float32)
        rc = np.asarray(ref_contact, dtype=np.float32)

    p14, rb14, v14, w14 = fk14_with_vel_np(q_m, qd_m)
    M_tilt = tilt_from_gravity_np(gb)
    p_ank = p14[:, list(ANKLES_2)]
    r_ank = rb14[:, list(ANKLES_2)]
    v_ank = v14[:, list(ANKLES_2)]
    w_ank = w14[:, list(ANKLES_2)]

    rel_s = (
        r_ank[:, :, None, :, 0] * FOOT_SPHERES_NP[None, None, :, 0:1]
        + r_ank[:, :, None, :, 1] * FOOT_SPHERES_NP[None, None, :, 1:2]
        + r_ank[:, :, None, :, 2] * FOOT_SPHERES_NP[None, None, :, 2:3]
    ).astype(np.float32)
    p_s = p_ank[:, :, None, :] + rel_s
    w_tot = om[:, None, None, :] + w_ank[:, :, None, :]
    v_s = (
        v_ank[:, :, None, :]
        + np.cross(om[:, None, None, :], p_ank[:, :, None, :], axis=-1).astype(np.float32)
        + np.cross(w_tot, rel_s, axis=-1).astype(np.float32)
    )
    z_s = np.sum(M_tilt[:, None, None, 2, :] * p_s, axis=-1).astype(np.float32)
    logits = -z_s / np.float32(0.008)
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    exp_l = np.exp(logits).astype(np.float32)
    w_s = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
    v_foot_body = np.sum(w_s[..., None] * v_s, axis=2).astype(np.float32)
    v_pel_h_per_foot = -(
        M_tilt[:, None, :2, 0] * v_foot_body[:, :, 0:1]
        + M_tilt[:, None, :2, 1] * v_foot_body[:, :, 1:2]
        + M_tilt[:, None, :2, 2] * v_foot_body[:, :, 2:3]
    ).astype(np.float32)

    z_foot = np.sum(w_s * z_s, axis=-1).astype(np.float32)
    z_min = np.min(z_foot, axis=-1, keepdims=True)
    w_h = np.exp(-(z_foot - z_min) / np.float32(0.015)).astype(np.float32)
    rc_c = np.clip(rc, 0.0, 1.0).astype(np.float32)
    rc_cred = np.clip((rc_c - np.float32(0.15)) / np.float32(0.85), 0.0, 1.0).astype(np.float32)
    has_support = (np.max(rc_c, axis=-1) >= np.float32(0.15)).astype(np.float32)
    w_f = w_h * rc_cred
    w_sum = np.sum(w_f, axis=-1, keepdims=True)
    safe_den = np.where(w_sum > np.float32(1e-6), w_sum, np.float32(1.0)).astype(np.float32)
    v_raw_h = np.where(
        w_sum > np.float32(1e-6),
        np.sum(w_f[..., None] * v_pel_h_per_foot, axis=1) / safe_den,
        np.float32(0.0),
    )
    v_raw_h = np.clip(v_raw_h, -4.0, 4.0).astype(np.float32)

    uz_z = M_tilt[:, 2, 2]
    uz_x = M_tilt[:, 2, 0]
    c_tilt = np.clip((uz_z - np.float32(0.55)) / np.float32(0.25), 0.0, 1.0)
    c_fwd_rank = np.clip((np.float32(1.0) - uz_x * uz_x) / np.float32(0.04), 0.0, 1.0)
    c_stance = np.max(rc_cred, axis=-1) * has_support
    om_norm = np.sqrt(np.sum(om * om, axis=-1))
    c_omega = np.clip(np.float32(1.0) - np.maximum(om_norm - np.float32(3.5), 0.0) / np.float32(4.0), 0.20, 1.0)
    vel_conf = np.clip(c_tilt * c_fwd_rank * c_stance * c_omega, 0.0, 1.0).astype(np.float32)
    v_est_h = (v_raw_h * has_support[:, None]).astype(np.float32)
    if not batched:
        return p14[0], rb14[0], v_est_h[0], vel_conf[0]
    return p14, rb14, v_est_h, vel_conf


def update_cgfa_xy_np(
    e_prev_sess: np.ndarray,
    p_ref_prev: np.ndarray,
    p_ref_curr: np.ndarray,
    robot_R: np.ndarray,
    v_est_h: np.ndarray,
    vel_conf: float | np.ndarray,
    trust_curr: float | np.ndarray,
    align_R: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    e_prev = np.asarray(e_prev_sess, dtype=np.float32)
    batched = e_prev.ndim == 2
    if not batched:
        e_prev = e_prev[None]
        p0 = np.asarray(p_ref_prev, dtype=np.float32)[None]
        p1 = np.asarray(p_ref_curr, dtype=np.float32)[None]
        rR = np.asarray(robot_R, dtype=np.float32)[None]
        vh = np.asarray(v_est_h, dtype=np.float32)[None]
        vc = np.asarray(vel_conf, dtype=np.float32).reshape(1)
        tr = np.asarray(trust_curr, dtype=np.float32).reshape(1)
        aR = None if align_R is None else np.asarray(align_R, dtype=np.float32)[None]
    else:
        p0 = np.asarray(p_ref_prev, dtype=np.float32)
        p1 = np.asarray(p_ref_curr, dtype=np.float32)
        rR = np.asarray(robot_R, dtype=np.float32)
        vh = np.asarray(v_est_h, dtype=np.float32)
        vc = np.asarray(vel_conf, dtype=np.float32)
        tr = np.asarray(trust_curr, dtype=np.float32)
        aR = None if align_R is None else np.asarray(align_R, dtype=np.float32)

    dp_ref = p1 - p0
    if aR is not None:
        dp_ref = _mv3_np(aR, dp_ref)
    dp_ref_xy = dp_ref[:, :2]

    H_rob = yaw_mat_np(rR)
    H2 = H_rob[:, :2, :2]
    dp_rob_xy = (H2[:, :, 0] * vh[:, 0:1] + H2[:, :, 1] * vh[:, 1:2]) * np.float32(CTRL_DT)
    loc_conf = np.clip(vc * np.clip(tr, 0.0, 1.0), 0.0, 1.0).astype(np.float32)
    raw = np.float32(CGFA_GAMMA_LOCO) * e_prev + loc_conf[:, None] * (dp_ref_xy - dp_rob_xy)
    norm = np.sqrt(np.sum(raw * raw, axis=-1, keepdims=True) + np.float32(1e-12))
    scale = np.minimum(np.float32(1.0), np.float32(CGFA_BOUND_M) / norm).astype(np.float32)
    e_sess = (raw * scale).astype(np.float32)
    H2_T = H2.swapaxes(-1, -2)
    e_xy_h = (H2_T[:, :, 0] * e_sess[:, 0:1] + H2_T[:, :, 1] * e_sess[:, 1:2]).astype(np.float32)
    if not batched:
        return e_sess[0], e_xy_h[0], loc_conf[0]
    return e_sess, e_xy_h, loc_conf


def build_obs72_np(
    q_meas: np.ndarray,
    qd_meas: np.ndarray,
    w_body: np.ndarray,
    R_sensed: np.ndarray,
    prev_sent_action: np.ndarray,
    default_q: np.ndarray = DEFAULT_Q_NP,
) -> np.ndarray:
    q_rel = np.asarray(q_meas, dtype=np.float32) - np.asarray(default_q, dtype=np.float32)
    return np.concatenate(
        (
            q_rel,
            np.asarray(qd_meas, dtype=np.float32),
            np.asarray(w_body, dtype=np.float32),
            -np.asarray(R_sensed, dtype=np.float32)[..., 2, :],
            np.asarray(prev_sent_action, dtype=np.float32),
        ),
        axis=-1,
    ).astype(np.float32)


def build_goal610_np(
    q11: np.ndarray,
    p11: np.ndarray,
    R11: np.ndarray,
    contact11: np.ndarray,
    robot_R: np.ndarray,
    align_R: np.ndarray | None = None,
) -> np.ndarray:
    q11 = np.asarray(q11, dtype=np.float32)
    p11 = np.asarray(p11, dtype=np.float32)
    R11 = np.asarray(R11, dtype=np.float32)
    c11 = np.asarray(contact11, dtype=np.float32)
    rR = np.asarray(robot_R, dtype=np.float32)
    batched = q11.ndim == 3
    if not batched:
        q11, p11, R11, c11, rR = q11[None], p11[None], R11[None], c11[None], rR[None]
        aR = None if align_R is None else np.asarray(align_R, dtype=np.float32)[None]
    else:
        aR = None if align_R is None else np.asarray(align_R, dtype=np.float32)

    q_k = q11[:, 1:]
    qd_scaled = (q11[:, 1:] - q11[:, :-1]) * np.float32(0.1 * CTRL_HZ)

    H_prev = yaw_mat_np(R11[:, 0])
    H_prev_T = H_prev.swapaxes(-1, -2)
    dp_all = p11[:, 1:] - p11[:, :1]
    d_hdg = _mv3_np(H_prev_T[:, None], dp_all)

    R_k = R11[:, 1:]
    R_sess = R_k if aR is None else _mm3_np(aR[:, None], R_k)
    rel_R6 = rows6_np(_mm3_np(rR.swapaxes(-1, -2)[:, None], R_sess))

    v_world = (p11[:, 1:] - p11[:, :-1]) * np.float32(CTRL_HZ)
    v_hdg = _mv3_np(H_prev_T[:, None], v_world)

    dR_step = _mm3_np(R11[:, :-1].swapaxes(-1, -2), R11[:, 1:])
    w_local = so3_log_np(dR_step) * np.float32(CTRL_HZ)
    w_world = _mv3_np(R11[:, :-1], w_local)
    w_hdg = _mv3_np(H_prev_T[:, None], w_world)

    frames = np.concatenate(
        (
            q_k,
            qd_scaled,
            d_hdg[..., :2],
            p11[:, 1:, 2:3],
            rel_R6,
            v_hdg,
            w_hdg,
            c11[:, 1:],
        ),
        axis=-1,
    ).astype(np.float32)
    out = frames.reshape(-1, GOAL_DIM)
    return out if batched else out[0]


def build_feedback166_np(
    body_p11: np.ndarray,
    body_R11: np.ndarray,
    contact11: np.ndarray,
    age11: np.ndarray,
    trust11: np.ndarray,
    robot_R: np.ndarray,
    robot_p14_local: np.ndarray,
    robot_rb14_local: np.ndarray,
    v_est_h: np.ndarray,
    e_xy_h: np.ndarray,
    vel_conf: float | np.ndarray,
    loc_conf: float | np.ndarray,
    align_R: np.ndarray | None = None,
) -> np.ndarray:
    bp11 = np.asarray(body_p11, dtype=np.float32)
    bR11 = np.asarray(body_R11, dtype=np.float32)
    c11 = np.asarray(contact11, dtype=np.float32)
    ag11 = np.asarray(age11, dtype=np.float32)
    tr11 = np.asarray(trust11, dtype=np.float32)
    rR = np.asarray(robot_R, dtype=np.float32)
    rp14 = np.asarray(robot_p14_local, dtype=np.float32)
    rrb14 = np.asarray(robot_rb14_local, dtype=np.float32)
    vh = np.asarray(v_est_h, dtype=np.float32)
    exy = np.asarray(e_xy_h, dtype=np.float32)
    batched = bp11.ndim == 4
    if not batched:
        bp11, bR11, c11, ag11, tr11 = bp11[None], bR11[None], c11[None], ag11[None], tr11[None]
        rR, rp14, rrb14, vh, exy = rR[None], rp14[None], rrb14[None], vh[None], exy[None]
        vc = np.asarray(vel_conf, dtype=np.float32).reshape(1)
        lc = np.asarray(loc_conf, dtype=np.float32).reshape(1)
        aR = None if align_R is None else np.asarray(align_R, dtype=np.float32)[None]
    else:
        vc = np.asarray(vel_conf, dtype=np.float32).reshape(-1)
        lc = np.asarray(loc_conf, dtype=np.float32).reshape(-1)
        aR = None if align_R is None else np.asarray(align_R, dtype=np.float32)

    R_T = rR.swapaxes(-1, -2)
    M_wb = R_T if aR is None else _mm3_np(R_T, aR)

    ep_idx = list(ENDPOINTS_4)
    ank_idx = list(ANKLES_2)
    dp_ep = bp11[:, 1 : 1 + FEEDBACK_FRAMES, ep_idx, :] - bp11[:, 0:1, 0:1, :]
    tgt_ep_b = _mv3_np(M_wb[:, None, None], dp_ep)
    err_ep = (tgt_ep_b - rp14[:, None, ep_idx, :]).reshape(-1, 48)

    R_ank_ref = bR11[:, 1 : 1 + FEEDBACK_FRAMES, ank_idx, :, :]
    R_ank_tgt_b = _mm3_np(M_wb[:, None, None], R_ank_ref)
    R_ank_rob_T = rrb14[:, None, ank_idx, :, :].swapaxes(-1, -2)
    err_ank_R6 = rows6_np(_mm3_np(R_ank_rob_T, R_ank_tgt_b)).reshape(-1, 48)

    dp_pel = bp11[:, 1 : 1 + FEEDBACK_FRAMES, 0, :] - bp11[:, 0:1, 0, :]
    dp_pel_b = _mv3_np(M_wb[:, None], dp_pel)
    R_pel_ref = bR11[:, 1 : 1 + FEEDBACK_FRAMES, 0, :, :]
    rot_pel_b6 = rows6_np(_mm3_np(M_wb[:, None], R_pel_ref))
    v_pel_ref = (bp11[:, 1 : 1 + FEEDBACK_FRAMES, 0, :] - bp11[:, :FEEDBACK_FRAMES, 0, :]) * np.float32(CTRL_HZ)
    v_pel_b = _mv3_np(M_wb[:, None], v_pel_ref)
    c_near = c11[:, 1 : 1 + FEEDBACK_FRAMES, :]
    pel_fb56 = np.concatenate((dp_pel_b, rot_pel_b6, v_pel_b, c_near), axis=-1).reshape(-1, 56)

    conf2 = np.stack((vc, lc), axis=-1)
    age4 = ag11[:, 1 : 1 + FEEDBACK_FRAMES]
    trust4 = tr11[:, 1 : 1 + FEEDBACK_FRAMES]
    out = np.concatenate((err_ep, err_ank_R6, pel_fb56, vh, exy, conf2, age4, trust4), axis=-1).astype(np.float32)
    return out if batched else out[0]


# Analytical rotations and projection kinematics


SPHERES_5_NP = np.asarray(Q1_FOOT_SPHERES_5, dtype=np.float64)
_UP = np.array([0.0, 0.0, 1.0], dtype=np.float64)
_TILT_SOFT_START_RAD = math.radians(51.0)
_TILT_SOFT_BAND_RAD = math.radians(3.0)


def orthonormalize_so3_64(R: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix onto exact `SO(3)` (`R^T R == I`, `det R == +1`)."""
    u, _, vt = np.linalg.svd(np.asarray(R, dtype=np.float64))
    out = u @ vt
    if float(np.linalg.det(out)) < 0.0:
        u[:, -1] *= -1.0
        out = u @ vt
    return out


def yaw_mat64(R: np.ndarray) -> np.ndarray:
    """Continuous polar `SO(2)` yaw matrix `H in SO(3)` matching `yaw_mat_np` (`A5`, `R4 #6`)."""
    Rf = np.asarray(R, dtype=np.float64)
    px = Rf[..., 0, 0] + Rf[..., 1, 1]
    py = Rf[..., 1, 0] - Rf[..., 0, 1]
    n_pol = np.sqrt(px * px + py * py + 1e-18)
    fx, fy = Rf[..., 0, 0], Rf[..., 1, 0]
    n_fwd = np.sqrt(fx * fx + fy * fy + 1e-18)

    use_pol = n_pol >= 1e-5
    use_fwd = (~use_pol) & (n_fwd >= 1e-5)
    c = np.where(use_pol, px / n_pol, np.where(use_fwd, fx / n_fwd, 1.0))
    s = np.where(use_pol, py / n_pol, np.where(use_fwd, fy / n_fwd, 0.0))
    z, o = np.zeros_like(c), np.ones_like(c)
    return np.stack((c, -s, z, s, c, z, z, z, o), axis=-1).reshape(Rf.shape[:-2] + (3, 3))


def so3_exp64(w: np.ndarray) -> np.ndarray:
    ang = float(np.linalg.norm(w))
    if ang < 1e-8:
        wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
        return orthonormalize_so3_64(np.array([[1.0, -wz, wy], [wz, 1.0, -wx], [-wy, wx, 1.0]], dtype=np.float64))
    x, y, z = float(w[0]) / ang, float(w[1]) / ang, float(w[2]) / ang
    c, s = math.cos(ang), math.sin(ang)
    t = 1.0 - c
    return np.array(
        [
            [c + x * x * t, x * y * t - z * s, x * z * t + y * s],
            [y * x * t + z * s, c + y * y * t, y * z * t - x * s],
            [z * x * t - y * s, z * y * t + x * s, c + z * z * t],
        ],
        dtype=np.float64,
    )


def so3_log64(R: np.ndarray) -> np.ndarray:
    """Shepperd largest-component quaternion SO(3) log map, exact at 0 and ±pi (`A5`)."""
    m = orthonormalize_so3_64(R)
    m00, m01, m02 = float(m[0, 0]), float(m[0, 1]), float(m[0, 2])
    m10, m11, m12 = float(m[1, 0]), float(m[1, 1]), float(m[1, 2])
    m20, m21, m22 = float(m[2, 0]), float(m[2, 1]), float(m[2, 2])

    qw = 0.5 * math.sqrt(max(1.0 + m00 + m11 + m22, 1e-16))
    qx = 0.5 * math.sqrt(max(1.0 + m00 - m11 - m22, 1e-16))
    qy = 0.5 * math.sqrt(max(1.0 - m00 + m11 - m22, 1e-16))
    qz = 0.5 * math.sqrt(max(1.0 - m00 - m11 + m22, 1e-16))

    best = max((qw, 0), (qx, 1), (qy, 2), (qz, 3))[1]
    if best == 0:
        q = np.array([qw, (m21 - m12) / (4.0 * qw), (m02 - m20) / (4.0 * qw), (m10 - m01) / (4.0 * qw)])
    elif best == 1:
        q = np.array([(m21 - m12) / (4.0 * qx), qx, (m01 + m10) / (4.0 * qx), (m02 + m20) / (4.0 * qx)])
    elif best == 2:
        q = np.array([(m02 - m20) / (4.0 * qy), (m01 + m10) / (4.0 * qy), qy, (m12 + m21) / (4.0 * qy)])
    else:
        q = np.array([(m10 - m01) / (4.0 * qz), (m02 + m20) / (4.0 * qz), (m12 + m21) / (4.0 * qz), qz])
    q = q / max(float(np.linalg.norm(q)), 1e-12)

    if abs(q[0]) > 1e-5:
        pos = q[0] >= 0.0
    elif abs(q[3]) > 1e-5:
        pos = q[3] >= 0.0
    elif abs(q[2]) > 1e-5:
        pos = q[2] >= 0.0
    else:
        pos = q[1] >= 0.0
    if not pos:
        q = -q

    vec = q[1:]
    w_pos = max(float(q[0]), 0.0)
    sin_h = float(np.linalg.norm(vec))
    if sin_h < 1e-7:
        return (2.0 / max(w_pos, 0.5)) * vec
    half_ang = math.atan2(sin_h, w_pos)
    return (2.0 * half_ang / sin_h) * vec


def axis_angle_mat64(axis: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    return np.array(
        [
            [c + x * x * t, x * y * t - z * s, x * z * t + y * s],
            [y * x * t + z * s, c + y * y * t, y * z * t - x * s],
            [z * x * t - y * s, z * y * t + x * s, c + z * z * t],
        ],
        dtype=np.float64,
    )


def quat_wxyz_to_mat64(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def limit_vec_norm(v: np.ndarray, max_norm: float) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= max_norm or n < 1e-12:
        return v
    return v * (max_norm / n)


def soft_tilt_clamp(R: np.ndarray) -> np.ndarray:
    """Smoothly saturate inclination below ~54 deg while preserving exact `SO(3)` rank."""
    R_orth = orthonormalize_so3_64(R)
    rzz = float(np.clip(R_orth[2, 2], -1.0, 1.0))
    if rzz >= math.cos(_TILT_SOFT_START_RAD):
        return R_orth
    axis = np.cross(_UP, R_orth[:, 2])
    sine = float(np.linalg.norm(axis))
    axis = R_orth[:, 1] if sine < 1e-8 else (axis / sine)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    excess = math.atan2(sine, rzz) - _TILT_SOFT_START_RAD
    delta = _TILT_SOFT_BAND_RAD * math.tanh(excess / _TILT_SOFT_BAND_RAD) - excess
    return orthonormalize_so3_64(so3_exp64(delta * axis) @ R_orth)


def _smoothstep(x: float) -> float:
    t = min(max(x, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def smooth_arm_reach(length: float) -> float:
    band = 0.006
    lo = Q1_ARM_SAFE_MIN_REACH_M + band
    hi = Q1_ARM_SAFE_MAX_REACH_M - band
    mid = float(np.clip(length, lo, hi))
    return mid + band * math.tanh((length - mid) / band)


def _load_reference_kinematics():
    cfg = json.loads(KIN_JSON.read_text())
    n_bodies = len(cfg["bodies"])
    off_p = np.asarray(cfg["off_p"], dtype=np.float64)
    off_R = np.stack([quat_wxyz_to_mat64(np.asarray(q)) for q in cfg["off_q_wxyz"]], axis=0)
    axes = np.asarray(cfg["axes"], dtype=np.float64)
    parent = [int(x) for x in cfg["parent"]]
    joint_idx = [int(x) for x in cfg["joint_idx"]]

    q_pair = np.zeros((2, NUM_JOINTS), dtype=np.float64)
    q_pair[0, [15, 17, 19, 21]] = np.array([1.0, 1.0, -1.0, 1.0]) * (math.pi / 2.0)
    q_pair[1] = np.asarray(cfg["default_q"], dtype=np.float64)

    pos = np.zeros((2, n_bodies, 3), dtype=np.float64)
    pos[:, 0, 2] = [0.4185, 0.4205]
    rot = np.tile(np.eye(3, dtype=np.float64), (2, n_bodies, 1, 1))
    for i in range(1, n_bodies):
        p_i = parent[i]
        for s in range(2):
            pos[s, i] = pos[s, p_i] + rot[s, p_i] @ off_p[i]
            r_base = rot[s, p_i] @ off_R[i]
            j = joint_idx[i]
            rot[s, i] = r_base @ axis_angle_mat64(axes[i], float(q_pair[s, j])) if j >= 0 else r_base

    tracked = list(TRACKED_14)
    tpose_p14 = pos[0, tracked]
    r_tpose14 = rot[0, tracked]
    stand_p14 = pos[1, tracked]
    stand_rb14 = rot[1, tracked] @ r_tpose14.transpose(0, 2, 1)

    return cfg, tpose_p14, r_tpose14, stand_p14, stand_rb14, _BODY_MASS_W, _BODY_IPOS


(
    _KIN_CFG,
    TPOSE_P14,
    R_TPOSE14,
    STAND_P14_RAW,
    STAND_RB14,
    _BODY_MASS_W,
    _BODY_IPOS,
) = _load_reference_kinematics()
R_TPOSE14_INV = R_TPOSE14.transpose(0, 2, 1).copy()
_PARENT14_CLAMP = [0, *PARENT_14[1:]]
SEG_TPOSE_14 = TPOSE_P14 - TPOSE_P14[_PARENT14_CLAMP]
Q1_SEG_LEN_14 = np.linalg.norm(SEG_TPOSE_14, axis=1)


def five_sphere_heights(p14: np.ndarray, rb14: np.ndarray) -> np.ndarray:
    p_ank = np.asarray(p14, dtype=np.float64)[..., list(ANKLES_2), :]
    rb_ank = np.asarray(rb14, dtype=np.float64)[..., list(ANKLES_2), :, :]
    r_link = rb_ank @ R_TPOSE14[list(ANKLES_2)]
    dz = np.einsum("...fj,sj->...fs", r_link[..., 2, :], SPHERES_5_NP)
    return p_ank[..., 2:3] + dz - Q1_FOOT_SPHERE_RADIUS_M


def five_sphere_min_gaps(p14: np.ndarray, rb14: np.ndarray) -> np.ndarray:
    return five_sphere_heights(p14, rb14).min(axis=-1)


_RETRACT_JOINT_WEIGHTS = np.array(
    [0.05, 0.35, 0.25, 0.05, 0.02, 0.02] * 2 + [0.15, 0.15] + [1.00] * 8,
    dtype=np.float64,
)


def quat_xyzw_to_mat64(q):
    """OpenXR [x, y, z, w] -> orientation matrix, including a leading batch."""
    q = np.asarray(q, np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm < 1e-15):
        raise ValueError("Invalid quaternion")
    x, y, z, w = np.moveaxis(q / norm, -1, 0)
    xx, yy, zz, ww = x*x, y*y, z*z, w*w
    return np.stack((
        xx-yy-zz+ww, 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), yy-xx-zz+ww, 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), zz-xx-yy+ww,
    ), axis=-1).reshape(q.shape[:-1] + (3, 3))


def mat_to_quat_xyzw64(R):
    """Shepperd extraction. Normalize the largest-component row, including at pi."""
    R = np.asarray(R, np.float64)
    a, b, c = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    xy, yz, zx = (R[..., i, j] + R[..., j, i] for i, j in ((0, 1), (1, 2), (2, 0)))
    xw, yw, zw = (R[..., i, j] - R[..., j, i] for i, j in ((2, 1), (0, 2), (1, 0)))
    Q = np.stack((
        1+a-b-c, xy, zx, xw,
        xy, 1+b-c-a, yz, yw,
        zx, yz, 1+c-a-b, zw,
        xw, yw, zw, 1+a+b+c,
    ), axis=-1).reshape(-1, 4, 4)
    q = Q[np.arange(len(Q)), np.argmax(Q.diagonal(axis1=1, axis2=2), axis=1)]
    return (q / np.linalg.norm(q, axis=1, keepdims=True)).reshape(R.shape[:-2] + (4,))


def _mat64_to_quat_wxyz(R):
    return np.roll(mat_to_quat_xyzw64(R), 1, axis=-1)


def rotmat_np(v):
    """Batched SO(3) exponential using half angles and the limit at zero."""
    v = np.asarray(v, np.float64)
    h = np.linalg.norm(v, axis=-1, keepdims=True) * 0.5
    scale = 0.5 * np.sinc(h / np.pi)
    return quat_xyzw_to_mat64(np.concatenate((v * scale, np.cos(h)), axis=-1))


def rotvec_np(R):
    """Principal SO(3) logarithm for interpolation on the shortest arc."""
    q = mat_to_quat_xyzw64(R)
    q = np.where(q[..., 3:] < 0, -q, q)
    sin_h = np.linalg.norm(q[..., :3], axis=-1, keepdims=True)
    h = np.arctan2(sin_h, q[..., 3:])
    return q[..., :3] * (2 / np.sinc(h / np.pi))


def slerp_np(Ra, Rb, alpha):
    """Geodesic interpolation of two orientation matrices or batches."""
    a, b = np.asarray(Ra, np.float64), np.asarray(Rb, np.float64)
    return a @ rotmat_np(np.asarray(alpha)[..., None] * rotvec_np(a.swapaxes(-1, -2) @ b))


# Active shapes of the pinned Q1 v3 in body-local coordinates, with
# nonarticulated wrist and head bodies welded for parent-pair rejection.
_SPHERE, _CYLINDER, _BOX, _HULL = 2, 5, 6, 7
_G_ROT = np.stack([quat_wxyz_to_mat64(q) for q in _G_QUAT])
_G_RAD = np.linalg.norm(_G_SIZE, axis=1)
_G_CYL = _G_TYPE == _CYLINDER
_G_BOX = _G_TYPE == _BOX
_G_HULL = {i: _MESH[_G_BODY[i]] for i in np.flatnonzero(_G_TYPE == _HULL)}


def _body_pairs():
    parent = np.asarray(_KIN_CFG["parent"])
    weld = np.arange(len(parent))
    for i in range(1, len(parent)):
        if _KIN_CFG["joint_idx"][i] < 0:
            weld[i] = weld[parent[i]]
    a, b = np.triu_indices(len(_G_BODY), k=1)
    wa, wb = weld[_G_BODY[a]], weld[_G_BODY[b]]
    keep = (wa != wb) & (weld[parent[wb]] != wa)
    return a[keep], b[keep]


_G_A, _G_B = _body_pairs()
_G_DIST2 = (_G_RAD[_G_A] + _G_RAD[_G_B])**2


def _cross(a, b):
    return np.array([a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]])


def _support(i, n, centers, frames, pos, rot):
    """Point of maximal projection on a unit vector n."""
    if i in _G_HULL:
        v = _G_HULL[i]
        b = _G_BODY[i]
        return pos[b] + rot[b] @ v[np.argmax(v @ (rot[b].T @ n))]
    c, r, s = centers[i], frames[i], _G_SIZE[i]
    if _G_CYL[i]:
        x,y,z = n @ r
        a = 0.0 if math.hypot(x, y) < 1e-12 else s[0] / math.hypot(x, y)
        return c + r @ np.array((a*x, a*y, s[1] if z >= 0 else -s[1]))
    if _G_BOX[i]:
        # Resolve ties on a coplanar support face consistently across BLAS builds.
        return c + r @ np.where(n @ r > -1e-12, s, -s)
    return c + s[0] * n


def _contacts(pos, rot):
    """Signed penetration, body pair, midpoint and outward normal for each pair."""
    centers = pos[_G_BODY] + (rot[_G_BODY] @ _G_POS[..., None])[..., 0]
    frames = rot[_G_BODY] @ _G_ROT
    deepest = {}
    # Ignore only the ten intentional foot-sphere floor contacts. The full
    # foot mesh is active even while all five stance witnesses are clear.
    for i in np.flatnonzero((centers[:, 2] < _G_RAD) & (_G_TYPE != _SPHERE)):
        v = _support(i, -_UP, centers, frames, pos, rot)
        if v[2] < 0.0:
            b = _G_BODY[i]
            key = (-1, b)
            if key not in deepest or deepest[key][0] > v[2]:
                deepest[key] = (v[2], -1, b, v - 0.5*v[2]*_UP, _UP)
    for i, j in _possible_pairs(centers, frames):
        result = _contact(i, j, centers, frames, pos, rot)
        if result is not None:
            gap, point, n = result
            key = (_G_BODY[i], _G_BODY[j])
            if key not in deepest or gap < deepest[key][0]:
                deepest[key] = (gap, *key, point, n)
    return list(deepest.values())


def _possible_pairs(centers, frames):
    diff = centers[_G_A] - centers[_G_B]
    keep = np.einsum("ij,ij->i", diff, diff) < _G_DIST2
    a, b, d = _G_A[keep], _G_B[keep], diff[keep]
    # Test the six local box axes plus the centre line. For a cylinder
    # the support on n is |n.z| h + sqrt(1 - (n.z)^2) r.
    axes = np.concatenate((frames[a], frames[b], (d / np.maximum(
        np.linalg.norm(d, axis=1, keepdims=True), 1e-15))[..., None]), axis=-1)
    sep = np.abs(np.einsum('ni,nij->nj', d, axes))
    for side in (a,b):
        coords = np.abs(frames[side].transpose(0,2,1) @ axes)
        half = _G_SIZE[side]
        extent = np.einsum('ni,nij->nj', half, coords)
        cyl = _G_CYL[side]
        extent[cyl] = half[cyl, 0:1]*np.sqrt(np.sum(coords[cyl, :2]**2, axis=1)) + half[cyl, 1:2]*coords[cyl, 2]
        extent[_G_TYPE[side] == _SPHERE] = _G_RAD[side[_G_TYPE[side] == _SPHERE], None]
        sep -= extent
    keep = np.max(sep, axis=1) < 1e-11
    return zip(a[keep], b[keep])


def _cylinder_box_edge(i, j, witnesses, centers, frames, n):
    """Clip a nearly parallel cylinder generator against a finite box face.

    Q1's hip cylinders and wrist boxes can share two simultaneous contacts.
    Resolve with the deepest clipped endpoint, as in the offline projector.
    """
    axis = frames[i, :, 2]
    H = frames[j]
    s = _G_SIZE[j]
    # Use the most recently added vertex of the converged EPA triangle.
    v = max(witnesses, key=lambda x: x[0])[1]
    line_start = v[1] + v[0]*0.5
    axis_local = axis @ H
    box_coords = np.array([(w[1] - w[0]*0.5 - centers[j]) @ H for _, w in witnesses])
    for k in range(3):
        if abs(axis_local[k]) >= 0.0888 or np.ptp(box_coords[:,k]) > 1e-9:
            continue
        sign = math.copysign(1., box_coords[0,k])
        if sign * (n @ H[:, k]) >= 0:
            continue
        line = line_start - axis*((line_start - centers[i]) @ axis)
        local = (line - centers[j]) @ H
        lo, hi = -_G_SIZE[i, 1], _G_SIZE[i, 1]
        for dim in range(3):
            if k == dim:
                continue
            d = axis_local[dim]
            if abs(d) < 1e-12:
                if abs(local[dim]) > s[dim]:
                    return None
                continue
            x, y = (-s[dim] - local[dim])/d, (s[dim] - local[dim])/d
            lo, hi = max(lo, min(x, y)), min(hi, max(x, y))
        if hi < lo:
            return None
        t = lo if sign * axis_local[k] >= 0 else hi
        dist = sign * (local[k] + axis_local[k]*t) - s[k]
        if dist < 0:
            normal = -sign * H[:, k]
            return dist, line + t*axis + 0.5*dist*normal, normal
        return None
    return None


def _nearest_simplex(vertices):
    """Closest point of a simplex to the origin and its active vertices."""
    x = [v[0] for v in vertices]
    a = x[-1]
    n = len(x)
    if n == 4:
        T = np.array([x[0] - a, x[1] - a, x[2] - a]).T
        try:
            w = np.linalg.solve(T, -a)
            if np.min(w) >= 0 and np.sum(w) <= 1:
                return np.zeros(3), vertices
        except np.linalg.LinAlgError:
            pass
    best = (a @ a, a, [vertices[-1]])
    for i in range(n - 1):
        b = x[i] - a
        bb = b @ b
        t = min(1., max(0., -(a @ b) / max(1e-30, bb)))
        p = a + t*b
        pp = p @ p
        if pp < best[0]:
            best = (pp, p, [vertices[i], vertices[-1]])
        for j in range(i):
            c = x[j] - a
            cc, bc = c @ c, b @ c
            det = bb*cc - bc*bc
            if det < 1e-26:
                continue
            u = ((c @ a)*bc - (b @ a)*cc) / det
            v = ((b @ a)*bc - (c @ a)*bb) / det
            if min(u, v) >= 0 and u + v <= 1:
                p = a + u*b + v*c
                pp = p @ p
                if pp < best[0]:
                    best = (pp, p, [vertices[j], vertices[i], vertices[-1]])
    return best[1:]


def _contact(i, j, centers, frames, pos, rot):
    """Convex penetration via GJK with expanding polytope witnesses.

    Each support point retains the midpoint of the two original witnesses
    so the contact Jacobian acts at the same world-space point on both links.
    """
    def point(n):
        a = _support(i, n, centers, frames, pos, rot)
        b = _support(j, -n, centers, frames, pos, rot)
        return a - b, 0.5*(a + b)

    vertices = []
    direction = centers[j] - centers[i]
    for _ in range(35):
        length = math.sqrt(direction @ direction)
        if length < 1e-14:
            if len(vertices) < 2:
                direction = _UP
            elif len(vertices) == 2:
                axis = vertices[0][0] - vertices[1][0]
                direction = _cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
            else:
                direction = _cross(vertices[0][0]-vertices[1][0], vertices[0][0]-vertices[2][0])
            length = max(math.sqrt(direction @ direction), 1e-30)
        n = direction / length
        v = point(n)
        if v[0] @ n <= 0:
            return None
        vertices.append(v)
        if len(vertices) == 4:
            # Four-point intersection test. A failed match of tetrahedron
            # orientation is corrected by replacing the most negative face.
            tetra = vertices.copy()
            for _attempt in range(35):
                normals = []
                distances = []
                for i0, i1, i2 in ((2,1,3),(0,2,3),(1,0,3),(0,1,2)):
                    base = vertices[i0][0]
                    norm = _cross(vertices[i2][0] - base, vertices[i1][0] - base)
                    norm /= max(1e-30, math.sqrt(norm @ norm))
                    normals.append(norm)
                    distances.append(norm @ base)
                worst = int(np.argmin(distances))
                if min(distances) > 0:
                    break
                n = normals[worst]
                vertices[worst] = point(n)
                if vertices[worst][0] @ n < 0:
                    return None
                i1, i2 = (worst+1)%4, (worst+2)%4
                vertices[i1], vertices[i2] = vertices[i2], vertices[i1]
            else:
                vertices = tetra
                nearest, vertices = _nearest_simplex(vertices)
                if len(vertices) < 4:
                    direction = -nearest
                    continue
            break
        nearest, vertices = _nearest_simplex(vertices)
        if len(vertices) == 4:
            break
        direction = -nearest
    else:
        return None

    lower, upper = 0., math.inf
    faces = []

    def add_face(a, b, c):
        base = vertices[a][0]
        n = _cross(vertices[b][0] - base, vertices[c][0] - base)
        length = math.sqrt(n @ n)
        if length < 1e-20:
            return
        n /= length
        d = n @ base
        faces.append((d, n, a, b, c) if d >= 0 else (-d, -n, a, c, b))

    add_face(0,1,2)
    add_face(0,2,3)
    add_face(0,3,1)
    add_face(1,3,2)
    for _ in range(35):
        if not faces:
            return None
        current = min((f for f in faces if f[0] >= lower), default=None, key=lambda f: f[0])
        if current is None or current[0] > upper:
            break
        gap, n, a, b, c = current
        lower = gap
        v = point(n)
        upper = min(upper, v[0] @ n)
        if upper - gap < 1e-6:
            break
        horizon = {}
        kept = []
        for face in faces:
            if (face[1] @ v[0] - face[0]) * face[0] <= 1e-15:
                kept.append(face)
                continue
            x, y, z = face[2:]
            for e, f in ((x,y), (y,z), (z,x)):
                if (f,e) in horizon:
                    del horizon[f,e]
                else:
                    horizon[e,f] = True
        faces = kept
        if not horizon:
            break
        vertices.append(v)
        for x, y in horizon:
            add_face(x, y, len(vertices)-1)
    if _G_CYL[i] and _G_BOX[j] and abs(n @ frames[i, :, 2]) < 0.996:
        edge = _cylinder_box_edge(i, j, [(k,vertices[k]) for k in (a,b,c)], centers, frames, n)
        if edge is not None:
            return edge
    p, q, r = vertices[a], vertices[b], vertices[c]
    u, v = q[0] - p[0], r[0] - p[0]
    area = _cross(u, v) @ n
    if abs(area) < 1e-20:
        return None
    d = gap*n - p[0]
    w1 = (_cross(d,v) @ n) / area
    w2 = (_cross(u,d) @ n) / area
    return -gap, (1-w1-w2)*p[1] + w1*q[1] + w2*r[1], n


@dataclass
class HumanIntentDiagnostics:
    """Complete stage-by-stage human intent vs projected Q1 feasibility telemetry (`B2`)."""

    sample_id: int
    packet_stamp_s: float
    prefade_wrist_rel_pelvis: np.ndarray        # (2, 3) calibrated pre-fade human wrist - pelvis in H^T
    raw_wrist_rel_pelvis: np.ndarray            # (2, 3) filtered/attenuated wrist - pelvis in H^T
    proj_wrist_rel_pelvis: np.ndarray           # (2, 3) projected Q1 FK wrist - pelvis in H^T
    prefade_wrist_residual_m: np.ndarray        # (2,) Euclidean residual vs pre-fade human wrist (m)
    wrist_residual_m: np.ndarray                # (2,) Euclidean residual vs filtered wrist (m)
    unclamped_arm_vector_residual_m: np.ndarray # (2,) residual vs unclipped shoulder-to-wrist vector (m)
    arm_vector_residual_m: np.ndarray           # (2,) residual vs reach-clamped target arm vector (m)
    raw_ankle_world: np.ndarray                 # (2, 3) unprojected ankle trajectory (m)
    proj_sole_min_gap_m: np.ndarray             # (2,) post-grounding 5-sphere sole clearance (m)
    prefade_pelvis_tilt_deg: float
    raw_pelvis_tilt_deg: float
    raw_chest_tilt_deg: float
    proj_pelvis_tilt_deg: float
    com_backward_shift_m: float
    post_fk_foot_lat_sep_m: float
    post_fk_com_over_support_m: float
    commanded_lift_m: float
    trust: float
    support_weight: float
    arm_branch_switched: bool
    geometry_valid: bool
    ik_solve_ms: float
    fallback_used: bool = False


@dataclass
class ProjectedPoseQ1:
    """Single 50 Hz feasible Q1 reference frame guaranteed on the 22-DoF Q1 submanifold."""

    p: np.ndarray
    R: np.ndarray
    q: np.ndarray
    body_p14: np.ndarray
    body_R14: np.ndarray
    contact: np.ndarray
    age_s: float
    trust: float
    diag: HumanIntentDiagnostics


class Q1FeasibleProjector:
    """Warm-started 22-DoF active-set Q1 feasibility projector with 4-DoF arm branch escape."""

    def __init__(self, *, n_iters: int = 3) -> None:
        cfg = _KIN_CFG
        self.bodies: list[str] = list(cfg["bodies"])
        self.parent: list[int] = [int(x) for x in cfg["parent"]]
        self.joint_idx: list[int] = [int(x) for x in cfg["joint_idx"]]
        self.axes = np.asarray(cfg["axes"], dtype=np.float64)
        self.off_p = np.asarray(cfg["off_p"], dtype=np.float64)
        self.off_R = np.stack([quat_wxyz_to_mat64(np.asarray(q)) for q in cfg["off_q_wxyz"]], axis=0)
        self.num_bodies = len(self.bodies)

        self.anc_chain: list[list[tuple[int, int]]] = []
        for b in range(self.num_bodies):
            chain = []
            cur = b
            while cur > 0:
                j = self.joint_idx[cur]
                if j >= 0:
                    chain.append((cur, j))
                cur = self.parent[cur]
            self.anc_chain.append(chain)

        q_lo_raw = np.asarray(cfg["q_lo"], dtype=np.float64)
        q_hi_raw = np.asarray(cfg["q_hi"], dtype=np.float64)
        span = q_hi_raw - q_lo_raw
        margins = 0.025 * span
        for j in (5, 11, 12):
            margins[j] = 0.065 * span[j]
        self.q_lo_hard = q_lo_raw
        self.q_hi_hard = q_hi_raw
        self.q_lo = q_lo_raw + margins
        self.q_hi = q_hi_raw - margins
        self.q_lo[3] = max(self.q_lo[3], 0.08)
        self.q_lo[9] = max(self.q_lo[9], 0.08)
        self.q_default = np.asarray(cfg["default_q"], dtype=np.float64)
        self.n_iters = int(n_iters)

        self._pos_buf = np.empty((self.num_bodies, 3), dtype=np.float64)
        self._rot_buf = np.empty((self.num_bodies, 3, 3), dtype=np.float64)
        self._ax_buf = np.zeros((self.num_bodies, 3), dtype=np.float64)
        self._Jp22 = np.zeros((3, NUM_JOINTS), dtype=np.float64)
        self._Jr22 = np.zeros((3, NUM_JOINTS), dtype=np.float64)

        self.reset()

    def reset(self) -> None:
        self.q_cur = self.q_default.copy()
        self.p_cur = np.array([0.0, 0.0, 0.4205], dtype=np.float64)
        self.R_cur = np.eye(3, dtype=np.float64)
        self.prev_emit: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.balance_shift = 0.0
        self.lift_state = 0.0
        self.prev_foot_z: np.ndarray | None = None
        self.prev_feet_hdg: np.ndarray | None = None
        self.prev_rel_foot_vxy: float = 0.0
        self.prev_feet_stamp_s: float = -1.0
        self.arm_branch_goal: list[np.ndarray | None] = [None, None]
        self.arm_escape_plan: list[list[np.ndarray] | None] = [None, None]
        self.arm_trapped_ticks: list[int] = [0, 0]
        self.consecutive_fallbacks: int = 0
        self.total_fallbacks: int = 0
        self.sample_counter = 0
        self.same_target_ticks: int = 0
        self._held_feas_opt_q: np.ndarray | None = None
        self._last_cmd_sig: tuple[np.ndarray, np.ndarray, np.ndarray, float, float] | None = None
        self.last_emitted_arm_res: np.ndarray | None = None
        self.last_emitted_wri_res: np.ndarray | None = None
        self._prev2_emit_q: np.ndarray | None = None
        self._held_escape_steps_used: list[int] = [0, 0]
        self._held_plan_restarts: list[int] = [0, 0]
        self._held_locked: bool = False
        self._held_recent_q: deque[np.ndarray] = deque(maxlen=16)
        self._held_best_pose: tuple[float, float, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._held_no_improve_ticks: int = 0

    def reset_for_session_switch(self) -> None:
        """Reset branch/lift/balance accumulators while preserving `prev_emit` joint continuity (`R4 #7b`)."""
        self.balance_shift = 0.0
        self.lift_state = 0.0
        self.prev_feet_hdg = None
        self.prev_rel_foot_vxy = 0.0
        self.prev_feet_stamp_s = -1.0
        self.arm_branch_goal = [None, None]
        self.arm_escape_plan = [None, None]
        self.arm_trapped_ticks = [0, 0]
        self.consecutive_fallbacks = 0
        self.same_target_ticks = 0
        self._held_feas_opt_q = None
        self._last_cmd_sig = None
        self.last_emitted_arm_res = None
        self.last_emitted_wri_res = None
        self._prev2_emit_q = None
        self._held_escape_steps_used = [0, 0]
        self._held_plan_restarts = [0, 0]
        self._held_locked = False
        self._held_recent_q = deque(maxlen=16)
        self._held_best_pose = None
        self._held_no_improve_ticks = 0

    def fk(self, p0: np.ndarray, R0: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos = self._pos_buf
        rot = self._rot_buf
        ax_w = self._ax_buf
        pos[0] = p0
        rot[0] = R0
        for i in range(1, self.num_bodies):
            pi = self.parent[i]
            Rp = rot[pi]
            pos[i] = pos[pi] + Rp @ self.off_p[i]
            R_off = Rp @ self.off_R[i]
            j = self.joint_idx[i]
            if j >= 0:
                ax = self.axes[i]
                ax_w[i] = R_off @ ax
                rot[i] = R_off @ axis_angle_mat64(ax, float(q[j]))
            else:
                rot[i] = R_off
        return pos, rot, ax_w

    def fk14_canonical(self, p0: np.ndarray, R0: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos, rot, _ = self.fk(p0, R0, q)
        p14 = pos[list(TRACKED_14)].copy()
        rb14 = rot[list(TRACKED_14)] @ R_TPOSE14_INV
        return p14, rb14

    def _joint_jacobian22(self, bid: int, pos: np.ndarray, ax_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Jp = self._Jp22
        Jr = self._Jr22
        Jp.fill(0.0)
        Jr.fill(0.0)
        pb = pos[bid]
        for ab, j in self.anc_chain[bid]:
            w = ax_w[ab]
            r = pb - pos[ab]
            Jp[0, j] = w[1] * r[2] - w[2] * r[1]
            Jp[1, j] = w[2] * r[0] - w[0] * r[2]
            Jp[2, j] = w[0] * r[1] - w[1] * r[0]
            Jr[0, j] = w[0]
            Jr[1, j] = w[1]
            Jr[2, j] = w[2]
        return Jp, Jr

    def _solve_arm4_candidate(
        self,
        p0: np.ndarray,
        Rp: np.ndarray,
        q_base: np.ndarray,
        sl: slice,
        q4_seed: np.ndarray,
        elb_bid: int,
        wri_bid: int,
        tgt_elb: np.ndarray,
        tgt_wri: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """6-iter unconstrained-box 4x4 arm IK solve ranked on actual final FK (`B1`)."""
        q_work = q_base.copy()
        lo4 = self.q_lo[sl]
        hi4 = self.q_hi[sl]
        q4 = np.clip(q4_seed, lo4, hi4)
        eye4 = np.eye(4, dtype=np.float64)
        d4 = self.q_default[sl]
        for _ in range(6):
            q_work[sl] = q4
            pos, _, ax_w = self.fk(p0, Rp, q_work)
            Jp_w, _ = self._joint_jacobian22(wri_bid, pos, ax_w)
            Jw = Jp_w[:, sl].copy()
            ew = pos[wri_bid] - tgt_wri
            Jp_e, _ = self._joint_jacobian22(elb_bid, pos, ax_w)
            Je = Jp_e[:, sl].copy()
            ee = pos[elb_bid] - tgt_elb

            H4 = 0.25 * eye4 + 225.0 * (Jw.T @ Jw) + 16.0 * (Je.T @ Je)
            g4 = 0.04 * (q4 - d4) + 225.0 * (Jw.T @ ew) + 16.0 * (Je.T @ ee)
            dq4 = np.linalg.solve(H4, -g4)
            blk = ((dq4 > 0.0) & (q4 >= hi4 - 1e-7)) | ((dq4 < 0.0) & (q4 <= lo4 + 1e-7))
            if blk.any():
                H4[:, blk] = 0.0
                H4[blk, :] = 0.0
                H4[blk, blk] = 1.0
                g4[blk] = 0.0
                dq4 = np.linalg.solve(H4, -g4)
            q4 = np.clip(q4 + np.clip(dq4, -0.45, 0.45), lo4, hi4)

        q_work[sl] = q4
        pos, _, _ = self.fk(p0, Rp, q_work)
        wri_err = float(np.linalg.norm(pos[wri_bid] - tgt_wri))
        elb_err = float(np.linalg.norm(pos[elb_bid] - tgt_elb))
        span4 = np.maximum(hi4 - lo4, 1e-3)
        margin_pen = float(np.mean(((q4 - 0.5 * (lo4 + hi4)) / (0.5 * span4)) ** 4))
        cont_pen = float(np.linalg.norm(q4 - q_base[sl]))
        cost = wri_err + 0.12 * elb_err + 0.004 * margin_pen + 0.004 * cont_pen
        return q4, cost


    def _min_nonfoot_clearance_fast(self, p0: np.ndarray, Rp: np.ndarray, q: np.ndarray) -> float:
        pos, rot, _ = self.fk(p0, Rp, q)
        return min((c[0] for c in _contacts(pos, rot)), default=0.0)

    def _normal_jacobian(self, body, point, normal):
        """n dot J(point) for the revolute ancestors of this body."""
        result = np.zeros(NUM_JOINTS)
        if body >= 0:
            for parent, joint in self.anc_chain[body]:
                result[joint] = _cross(self._ax_buf[parent], point - self._pos_buf[parent]) @ normal
        return result


    def _maybe_escape_arm_branches(
        self,
        p0: np.ndarray,
        Rp: np.ndarray,
        q: np.ndarray,
        init_q: np.ndarray,
        b_targets: np.ndarray,
        target_arm_hdg_2x3: np.ndarray | None = None,
        held_ticks: int = 0,
        prev_emitted_arm_res: np.ndarray | None = None,
        prev_emitted_wri_res: np.ndarray | None = None,
        lo_step: np.ndarray | None = None,
        hi_step: np.ndarray | None = None,
    ) -> tuple[np.ndarray, bool, bool]:
        """Escape persistent trapped arm minima via single-step or bounded <=24-step barrier crossing (`B1`, `R4 #7a`, `R5 C`, `R6 C`, `R7 C`)."""
        q_out = q.copy()
        switched = False
        multi_step_active = False
        is_held_cmd = int(held_ticks) >= 4
        step_lim = 0.20 if self.prev_emit is not None else 2.50
        if not hasattr(self, "arm_escape_plan"):
            self.arm_escape_plan = [None, None]
        if not hasattr(self, "_held_escape_steps_used"):
            self._held_escape_steps_used = [0, 0]
        if not hasattr(self, "_held_plan_restarts"):
            self._held_plan_restarts = [0, 0]
        if not hasattr(self, "_held_recent_q"):
            self._held_recent_q = deque(maxlen=16)
        held_locked = bool(getattr(self, "_held_locked", False))
        H_p = yaw_mat64(Rp)

        def _arm_vec_err(q_vec: np.ndarray, side_i: int, wri_pos: np.ndarray) -> float:
            if target_arm_hdg_2x3 is None:
                return float(np.linalg.norm(wri_pos - b_targets[10 if side_i == 0 else 13]))
            p14_c, _ = self.fk14_canonical(p0, Rp, q_vec)
            sh_i, wr_i = (8, 10) if side_i == 0 else (11, 13)
            v_hdg = (p14_c[wr_i] - p14_c[sh_i]) @ H_p
            return float(np.linalg.norm(v_hdg - target_arm_hdg_2x3[side_i]))

        arm_specs = (
            (0, slice(14, 18), 18, 19, 9, 10, +1.0),
            (1, slice(18, 22), 23, 24, 12, 13, -1.0),
        )
        for side, sl, elb_bid, wri_bid, idx_e, idx_w, sgn in arm_specs:
            pos, _, _ = self.fk(p0, Rp, q_out)
            base_clear = self._min_nonfoot_clearance_fast(p0, Rp, q_out)
            clear_floor = min(-0.0018, base_clear - 0.0005)
            cur_wri_err = float(np.linalg.norm(pos[wri_bid] - b_targets[idx_w]))
            cur_arm_err = _arm_vec_err(q_out, side, pos[wri_bid])
            emit_arm_err = (
                float(prev_emitted_arm_res[side])
                if (is_held_cmd and prev_emitted_arm_res is not None)
                else cur_arm_err
            )
            emit_wri_err = (
                float(prev_emitted_wri_res[side])
                if (is_held_cmd and prev_emitted_wri_res is not None)
                else cur_wri_err
            )
            eff_arm_cur = max(cur_arm_err, emit_arm_err) if is_held_cmd else cur_arm_err
            eff_wri_cur = max(cur_wri_err, emit_wri_err) if is_held_cmd else cur_wri_err
            eff_err = max(eff_wri_cur, eff_arm_cur) if is_held_cmd else cur_wri_err
            lo4, hi4 = self.q_lo[sl], self.q_hi[sl]

            if eff_err <= 0.035:
                self.arm_trapped_ticks[side] = 0
                self.arm_branch_goal[side] = None
                self.arm_escape_plan[side] = None
                continue
            if is_held_cmd and (held_locked or self._held_escape_steps_used[side] >= 40):
                self.arm_branch_goal[side] = None
                self.arm_escape_plan[side] = None
                continue
            self.arm_trapped_ticks[side] += 1

            # 1. Execute committed bounded multi-step escape plan while endpoint remains superior & path stays clear!
            active_plan = self.arm_escape_plan[side]
            if active_plan:
                end_seed = active_plan[-1]
                refined_end, _ = self._solve_arm4_candidate(
                    p0, Rp, q_out, sl, end_seed, elb_bid, wri_bid, b_targets[idx_e], b_targets[idx_w]
                )
                q_ref_end = q_out.copy()
                q_ref_end[sl] = refined_end
                pos_ref_end, _, _ = self.fk(p0, Rp, q_ref_end)
                ref_end_err = float(np.linalg.norm(pos_ref_end[wri_bid] - b_targets[idx_w]))
                ref_end_arm_err = _arm_vec_err(q_ref_end, side, pos_ref_end[wri_bid])
                end_still_good = (ref_end_err <= min(0.090, eff_wri_cur - 0.015)) or (
                    is_held_cmd and ref_end_arm_err <= eff_arm_cur - 0.018
                )
                if end_still_good:
                    wp_next = np.clip(active_plan[0], init_q[sl] - step_lim, init_q[sl] + step_lim)
                    wp_next = np.clip(wp_next, lo4, hi4)
                    q_wp = q_out.copy()
                    q_wp[sl] = wp_next
                    if self._min_nonfoot_clearance_fast(p0, Rp, q_wp) >= clear_floor:
                        active_plan.pop(0)
                        if is_held_cmd:
                            self._held_escape_steps_used[side] += 1
                        if not active_plan and float(np.max(np.abs(wp_next - refined_end))) > 0.020:
                            n_rem = int(math.ceil(float(np.max(np.abs(refined_end - wp_next))) / 0.198))
                            max_rem = 24 if is_held_cmd else 14
                            can_ext = (not is_held_cmd) or (
                                self._held_plan_restarts[side] < 4
                                and self._held_escape_steps_used[side] + n_rem <= 40
                            )
                            if can_ext and 1 <= n_rem <= max_rem:
                                rem_pts = np.linspace(wp_next, refined_end, n_rem + 1)[1:]
                                self.arm_escape_plan[side] = [pt.copy() for pt in rem_pts]
                                if is_held_cmd:
                                    self._held_plan_restarts[side] += 1
                            else:
                                self.arm_escape_plan[side] = None
                        elif not active_plan:
                            self.arm_escape_plan[side] = None
                        q_out[sl] = wp_next
                        self.arm_branch_goal[side] = refined_end
                        switched = True
                        multi_step_active = True
                        continue
                self.arm_escape_plan[side] = None

            if self.arm_branch_goal[side] is None and (self.arm_trapped_ticks[side] < 3 or eff_err <= 0.048):
                continue

            seeds = [
                self.q_default[sl],
                np.array([-0.75, 0.45 * sgn, 0.0, 0.90], dtype=np.float64),
                np.array([0.35, 0.85 * sgn, 0.45 * sgn, 0.45], dtype=np.float64),
                np.array([-1.35, 0.95 * sgn, -0.45 * sgn, 0.55], dtype=np.float64),
            ]
            if self.arm_branch_goal[side] is not None:
                seeds.insert(0, self.arm_branch_goal[side])

            best_target_q4: np.ndarray | None = None
            best_stepped_q4: np.ndarray | None = None
            best_score = cur_wri_err + 0.12 * float(np.linalg.norm(pos[elb_bid] - b_targets[idx_e]))
            max_allowed_step_err = max(cur_wri_err + 0.008, 0.85 * cur_wri_err)
            solved_endpoints: list[tuple[np.ndarray, float, float]] = []

            for seed in seeds:
                cand_q4, cand_cost = self._solve_arm4_candidate(
                    p0, Rp, q_out, sl, seed, elb_bid, wri_bid, b_targets[idx_e], b_targets[idx_w]
                )
                q_end = q_out.copy()
                q_end[sl] = cand_q4
                pos_end, _, _ = self.fk(p0, Rp, q_end)
                cand_wri_err = float(np.linalg.norm(pos_end[wri_bid] - b_targets[idx_w]))
                cand_arm_err = _arm_vec_err(q_end, side, pos_end[wri_bid])
                if cand_wri_err >= eff_wri_cur - 0.015 and (not is_held_cmd or cand_arm_err >= eff_arm_cur - 0.015):
                    continue
                solved_endpoints.append((cand_q4, cand_wri_err, cand_arm_err))

                if cand_wri_err >= cur_wri_err - 0.015:
                    continue
                stepped_q4 = np.clip(cand_q4, init_q[sl] - step_lim, init_q[sl] + step_lim)
                stepped_q4 = np.clip(stepped_q4, lo4, hi4)
                q_step = q_out.copy()
                q_step[sl] = stepped_q4
                pos_step, _, _ = self.fk(p0, Rp, q_step)
                step_wri_err = float(np.linalg.norm(pos_step[wri_bid] - b_targets[idx_w]))
                if step_wri_err > max_allowed_step_err:
                    continue
                if is_held_cmd:
                    if self._min_nonfoot_clearance_fast(p0, Rp, q_step) < clear_floor:
                        continue
                    prev2_q = getattr(self, "_prev2_emit_q", None)
                    if (
                        held_ticks >= 6
                        and prev2_q is not None
                        and float(np.max(np.abs(stepped_q4 - prev2_q[sl]))) <= 0.025
                        and float(np.max(np.abs(stepped_q4 - init_q[sl]))) > 0.005
                    ):
                        continue
                    if (
                        held_ticks >= 28
                        and float(np.max(np.abs(stepped_q4 - init_q[sl]))) > 0.005
                        and any(float(np.max(np.abs(stepped_q4 - qh[sl]))) <= 0.025 for qh in self._held_recent_q)
                    ):
                        continue

                path_score = 0.65 * cand_cost + 0.35 * step_wri_err
                if path_score < best_score - 0.005:
                    best_score = path_score
                    best_target_q4 = cand_q4
                    best_stepped_q4 = stepped_q4

            if best_target_q4 is not None and best_stepped_q4 is not None:
                q_out[sl] = best_stepped_q4
                switched = True
                if is_held_cmd:
                    self._held_escape_steps_used[side] += 1
                if float(np.max(np.abs(best_stepped_q4 - best_target_q4))) < 0.020:
                    self.arm_branch_goal[side] = None
                else:
                    self.arm_branch_goal[side] = best_target_q4
                continue

            # 3. Sustained high-residual multi-step bounded barrier crossing (`R5 C` moving + `R6/R7/R8 C` held)!
            self.arm_branch_goal[side] = None
            if is_held_cmd and self._held_plan_restarts[side] >= 4:
                continue
            consec_fb = getattr(self, "consecutive_fallbacks", 0)
            err_gate = 0.088 if is_held_cmd else 0.105
            tick_gate_ok = (self.arm_trapped_ticks[side] >= 8) or (is_held_cmd and (held_ticks >= 4 or consec_fb >= 2))
            if self.prev_emit is not None and tick_gate_ok and eff_err > err_gate and solved_endpoints:
                if is_held_cmd:
                    solved_endpoints.sort(key=lambda item: 0.5 * item[1] + 0.5 * item[2])
                else:
                    solved_endpoints.sort(key=lambda item: item[1])
                cand_q4, cand_wri_err, cand_arm_err = solved_endpoints[0]
                if is_held_cmd:
                    q_end_full = np.r_[q_out[: sl.start], cand_q4, q_out[sl.stop :]]
                    if self._min_nonfoot_clearance_fast(p0, Rp, q_end_full) < clear_floor:
                        _, q_end_res, _, _ = self._resolve_model_clearance(
                            p0.copy(), Rp, q_end_full, self.q_lo, self.q_hi, self.lift_state
                        )
                        cand_q4 = q_end_res[sl].copy()
                        pos_res, _, _ = self.fk(p0, Rp, q_end_res)
                        cand_wri_err = float(np.linalg.norm(pos_res[wri_bid] - b_targets[idx_w]))
                        cand_arm_err = _arm_vec_err(q_end_res, side, pos_res[wri_bid])
                endpoint_superior = (cand_wri_err <= min(0.085, 0.50 * eff_wri_cur)) or (
                    is_held_cmd and cand_arm_err <= eff_arm_cur - 0.018 and cand_wri_err <= eff_wri_cur - 0.005
                )
                if endpoint_superior and self._min_nonfoot_clearance_fast(
                    p0, Rp, np.r_[q_out[: sl.start], cand_q4, q_out[sl.stop :]]
                ) >= clear_floor:
                    q0_4 = init_q[sl].copy()

                    def _seg(a4: np.ndarray, b4: np.ndarray) -> np.ndarray:
                        n_s = max(1, int(math.ceil(float(np.max(np.abs(b4 - a4))) / 0.198)))
                        return np.clip(np.linspace(a4, b4, n_s + 1), lo4, hi4)

                    q1_out_a = sgn * max(sgn * 0.5 * (q0_4[1] + cand_q4[1]), 0.55)
                    q1_out_b = sgn * max(sgn * 0.5 * (q0_4[1] + cand_q4[1]), 0.90)
                    mid_a = np.clip(
                        np.array([0.5 * (q0_4[0] + cand_q4[0]), q1_out_a, 0.5 * (q0_4[2] + cand_q4[2]), 0.55]),
                        lo4,
                        hi4,
                    )
                    mid_b = np.clip(
                        np.array([0.5 * (q0_4[0] + cand_q4[0]), q1_out_b, 0.0, 0.95]),
                        lo4,
                        hi4,
                    )
                    mid_c = np.clip(
                        np.array([0.5 * (q0_4[0] + cand_q4[0]), q1_out_a, -0.45 * sgn, -0.25]),
                        lo4,
                        hi4,
                    )
                    cand_routes = [
                        _seg(q0_4, cand_q4),
                        np.vstack((_seg(q0_4, mid_a), _seg(mid_a, cand_q4)[1:])),
                        np.vstack((_seg(q0_4, mid_b), _seg(mid_b, cand_q4)[1:])),
                        np.vstack((_seg(q0_4, mid_c), _seg(mid_c, cand_q4)[1:])),
                    ]
                    stay_metric = (0.5 * eff_wri_cur + 0.5 * eff_arm_cur) if is_held_cmd else cur_wri_err
                    best_route: np.ndarray | None = None
                    best_rel_ratio = 0.94 if is_held_cmd else 0.88
                    max_k_steps = 24 if is_held_cmd else 18
                    peak_cap = max(eff_err + 0.25, 0.46)
                    for route in cand_routes:
                        k_steps = len(route) - 1
                        if k_steps < 1 or k_steps > max_k_steps:
                            continue
                        if is_held_cmd and (self._held_escape_steps_used[side] + k_steps > 40):
                            continue
                        if float(np.max(np.abs(np.diff(route, axis=0)))) > 0.20001:
                            continue
                        errs_r = []
                        clear_ok = True
                        q_probe = q_out.copy()
                        for r_step in route[1:]:
                            q_probe[sl] = r_step
                            pos_r, _, _ = self.fk(p0, Rp, q_probe)
                            e_w = float(np.linalg.norm(pos_r[wri_bid] - b_targets[idx_w]))
                            if is_held_cmd:
                                e_a = _arm_vec_err(q_probe, side, pos_r[wri_bid])
                                if max(e_w, e_a) > peak_cap:
                                    clear_ok = False
                                    break
                                e_step = 0.5 * e_w + 0.5 * e_a
                            else:
                                if e_w > peak_cap:
                                    clear_ok = False
                                    break
                                e_step = e_w
                            if self._min_nonfoot_clearance_fast(p0, Rp, q_probe) < clear_floor:
                                clear_ok = False
                                break
                            errs_r.append(e_step)
                        if not clear_ok:
                            continue
                        h_eval = (
                            min(50, max(25, k_steps + 20, 25 + 2 * held_ticks + 4 * consec_fb))
                            if is_held_cmd
                            else 25
                        )
                        cum_h = float(sum(errs_r) + max(0, h_eval - k_steps) * errs_r[-1])
                        rel_ratio = cum_h / max(1e-6, float(h_eval) * stay_metric)
                        if rel_ratio < best_rel_ratio:
                            best_rel_ratio = rel_ratio
                            best_route = route
                    if best_route is not None:
                        q_out[sl] = best_route[1].copy()
                        self.arm_escape_plan[side] = [pt.copy() for pt in best_route[2:]] if len(best_route) > 2 else None
                        self.arm_branch_goal[side] = cand_q4.copy()
                        if is_held_cmd:
                            self._held_plan_restarts[side] += 1
                            self._held_escape_steps_used[side] += 1
                        switched = True
                        multi_step_active = True
        return q_out, switched, multi_step_active


    def _resolve_model_clearance(self, p0, Rp, q, lo, hi, lift):
        """Re-ground and retract the deepest contact of each body pair."""
        p_work = p0.copy()
        q_work = q.copy()
        for iteration in range(13):
            p14, rb14 = self.fk14_canonical(p_work, Rp, q_work)
            dz = lift - float(five_sphere_min_gaps(p14, rb14).min())
            p_work[2] += dz
            self._pos_buf[:, 2] += dz
            contacts = _contacts(self._pos_buf, self._rot_buf)
            if not contacts:
                return p_work, q_work, 0.0, 0.0
            if iteration == 12:
                break

            dq_acc = np.zeros(NUM_JOINTS)
            for dist, a, b, point, n in contacts:
                grad = self._normal_jacobian(b, point, n) - self._normal_jacobian(a, point, n)
                weighted = grad * _RETRACT_JOINT_WEIGHTS
                dq_acc += ((0.0008 - dist) / (grad @ weighted + 1e-4)) * weighted
            q_next = np.clip(q_work + np.clip(dq_acc, -0.16, 0.16), lo, hi)
            if np.max(np.abs(q_next - q_work)) < 1e-5:
                for _, a, b, _, _ in contacts:
                    if 15 <= a <= 19 or 15 <= b <= 19:
                        q_next[15] = min(hi[15], q_work[15] + 0.08)
                    if 20 <= a <= 24 or 20 <= b <= 24:
                        q_next[19] = max(lo[19], q_work[19] - 0.08)
                q_next = np.clip(q_next, lo, hi)
                if np.max(np.abs(q_next - q_work)) < 1e-6:
                    break
            q_work = q_next

        # A remaining floor penetration is removable by translation alone.
        self_gap = min((c[0] for c in contacts if c[1] >= 0), default=0.0)
        floor_gap = min((c[0] for c in contacts if c[1] < 0), default=0.0)
        if floor_gap < -1e-4:
            p_work[2] += 1e-4 - floor_gap
            floor_gap = 0.0
        return p_work, q_work, self_gap, floor_gap


    def project_hold(
        self,
        hold_xy: np.ndarray,
        *,
        sample_id: int | None = None,
        packet_stamp_s: float = -1.0,
        age_s: float = 1.0,
        support_weight: float = 1.0,
    ) -> ProjectedPoseQ1:
        """Bounded <=0.20 rad/tick transition into/during stationary stand hold (`R4 #7b`)."""
        t0_ns = perf_counter_ns()
        self.sample_counter += 1
        sid = self.sample_counter if sample_id is None else int(sample_id)
        self.arm_branch_goal = [None, None]
        self.arm_escape_plan = [None, None]
        self.arm_trapped_ticks = [0, 0]
        self.same_target_ticks = 0
        self._held_feas_opt_q = None
        self._last_cmd_sig = None
        self.balance_shift += float(np.clip(-self.balance_shift, -0.009, 0.009))
        self.lift_state += float(np.clip(-self.lift_state, -0.03, 0.03))
        lift = self.lift_state

        xy = np.asarray(hold_xy, dtype=np.float64)
        if self.prev_emit is None:
            p0 = np.array([xy[0], xy[1], 0.4205], dtype=np.float64)
            Rp = np.eye(3, dtype=np.float64)
            q = self.q_default.copy()
            lo, hi = self.q_lo.copy(), self.q_hi.copy()
        else:
            prev_p, prev_R, prev_q = self.prev_emit
            p0 = np.array([prev_p[0], prev_p[1], 0.4205], dtype=np.float64)
            p0[:2] = prev_p[:2] + limit_vec_norm(xy - prev_p[:2], 0.045)
            target_R = yaw_mat64(prev_R)
            d_rot = so3_log64(prev_R.T @ target_R)
            Rp = orthonormalize_so3_64(prev_R @ so3_exp64(limit_vec_norm(d_rot, 0.18)))
            lo = np.maximum(self.q_lo_hard, prev_q - 0.20)
            hi = np.minimum(self.q_hi_hard, prev_q + 0.20)
            q = np.clip(self.q_default, lo, hi)

        p0, q, min_self, min_nff = self._resolve_model_clearance(p0, Rp, q, lo, hi, lift)
        H = yaw_mat64(Rp)
        p14, rb14 = self.fk14_canonical(p0, Rp, q)
        foot_gaps = five_sphere_min_gaps(p14, rb14)
        self.prev_foot_z = p14[list(ANKLES_2), 2].copy()
        self.prev_feet_hdg = None  # No incoming foot target during stand hold.

        fk_post, rt_post, _ = self.fk(p0, Rp, q)
        com_post = _BODY_MASS_W @ (fk_post + (rt_post @ _BODY_IPOS[:, :, None])[:, :, 0])
        sup_center = 0.5 * (p14[3] + p14[6])
        com_over_sup = float((com_post - sup_center) @ H[:, 0])
        post_foot_sep = float((p14[3] - p14[6]) @ H[:, 1])
        geom_valid = bool(
            np.isfinite(p0).all()
            and np.isfinite(Rp).all()
            and np.isfinite(q).all()
            and min_self >= -0.002
            and min_nff >= -0.002
        )

        self.q_cur = q.copy()
        self.p_cur = p0.copy()
        self.R_cur = Rp.copy()
        self.prev_emit = (p0.copy(), Rp.copy(), q.copy())

        proj_wrist_rel = ((p14[list(WRISTS_2)] - p14[0:1]) @ H).astype(np.float32)
        z2 = np.zeros(2, dtype=np.float32)
        proj_tilt_deg = float(np.degrees(np.arccos(np.clip(Rp[2, 2], -1.0, 1.0))))
        ik_ms = (perf_counter_ns() - t0_ns) * 1e-6
        diag = HumanIntentDiagnostics(
            sample_id=sid,
            packet_stamp_s=float(packet_stamp_s),
            prefade_wrist_rel_pelvis=proj_wrist_rel,
            raw_wrist_rel_pelvis=proj_wrist_rel,
            proj_wrist_rel_pelvis=proj_wrist_rel,
            prefade_wrist_residual_m=z2,
            wrist_residual_m=z2,
            unclamped_arm_vector_residual_m=z2,
            arm_vector_residual_m=z2,
            raw_ankle_world=p14[list(ANKLES_2)].astype(np.float32),
            proj_sole_min_gap_m=foot_gaps.astype(np.float32),
            prefade_pelvis_tilt_deg=proj_tilt_deg,
            raw_pelvis_tilt_deg=proj_tilt_deg,
            raw_chest_tilt_deg=proj_tilt_deg,
            proj_pelvis_tilt_deg=proj_tilt_deg,
            com_backward_shift_m=float(self.balance_shift),
            post_fk_foot_lat_sep_m=post_foot_sep,
            post_fk_com_over_support_m=com_over_sup,
            commanded_lift_m=float(lift),
            trust=0.0,
            support_weight=float(support_weight),
            arm_branch_switched=False,
            geometry_valid=geom_valid,
            ik_solve_ms=float(ik_ms),
        )
        return ProjectedPoseQ1(
            p=p0.astype(np.float32),
            R=Rp.astype(np.float32),
            q=q.astype(np.float32),
            body_p14=p14.astype(np.float32),
            body_R14=rb14.astype(np.float32),
            contact=np.ones(2, dtype=np.float32),
            age_s=float(np.clip(age_s, 0.0, 1.0)),
            trust=0.0,
            diag=diag,
        )

    def project(
        self,
        body14_cmd: np.ndarray,
        rb14_cmd: np.ndarray,
        *,
        prefade_cmd14: tuple[np.ndarray, np.ndarray] | None = None,
        arm_cmd14: tuple[np.ndarray, np.ndarray] | None = None,
        sample_id: int | None = None,
        packet_stamp_s: float = -1.0,
        age_s: float = 0.0,
        trust: float = 1.0,
        support_weight: float = 1.0,
        flat_foot_mode: bool = False,
    ) -> ProjectedPoseQ1:
        """Project a 14-link human target onto the exact feasible 22-DoF Q1 submanifold."""
        t0_ns = perf_counter_ns()
        self.sample_counter += 1
        sid = self.sample_counter if sample_id is None else int(sample_id)

        b = np.asarray(body14_cmd, dtype=np.float64).copy()
        R = np.stack([orthonormalize_so3_64(Rm) for Rm in np.asarray(rb14_cmd, dtype=np.float64)], axis=0)
        b_in_sig = b.copy()
        R_in_sig = R.copy()
        prev_sig_entry = getattr(self, "_last_cmd_sig", None)
        if (
            prev_sig_entry is not None
            and float(np.max(np.abs(b_in_sig - prev_sig_entry[0]))) <= 1e-5
            and float(np.max(np.abs(R_in_sig - prev_sig_entry[1]))) <= 1e-5
            and abs(float(trust) - prev_sig_entry[3]) <= 1e-4
            and abs(float(support_weight) - prev_sig_entry[4]) <= 1e-4
        ):
            self.same_target_ticks = getattr(self, "same_target_ticks", 0) + 1
        else:
            self.same_target_ticks = 0
            self._held_feas_opt_q = None
            self._prev2_emit_q = None
            self._held_escape_steps_used = [0, 0]
            self._held_plan_restarts = [0, 0]
            self._held_locked = False
            self._held_recent_q = deque(maxlen=16)
            self._held_best_pose = None
            self._held_no_improve_ticks = 0

        H_raw = yaw_mat64(R[0])
        raw_wrist_rel = ((b[list(WRISTS_2)] - b[0:1]) @ H_raw).copy()
        raw_ankle_world = b[list(ANKLES_2)].copy()
        raw_tilt_deg = float(np.degrees(np.arccos(np.clip(R[0, 2, 2], -1.0, 1.0))))
        raw_chest_tilt_deg = float(np.degrees(np.arccos(np.clip(R[7, 2, 2], -1.0, 1.0))))

        if prefade_cmd14 is not None:
            pf_b = np.asarray(prefade_cmd14[0], dtype=np.float64)
            pf_R0 = orthonormalize_so3_64(np.asarray(prefade_cmd14[1][0], dtype=np.float64))
            H_pf = yaw_mat64(pf_R0)
            prefade_wrist_rel = ((pf_b[list(WRISTS_2)] - pf_b[0:1]) @ H_pf).copy()
            prefade_tilt_deg = float(np.degrees(np.arccos(np.clip(pf_R0[2, 2], -1.0, 1.0))))
        else:
            pf_b = b
            H_pf = H_raw
            prefade_wrist_rel = raw_wrist_rel.copy()
            prefade_tilt_deg = raw_tilt_deg

        if arm_cmd14 is not None:
            arm_src_b = np.asarray(arm_cmd14[0], dtype=np.float64)
            arm_src_H = yaw_mat64(orthonormalize_so3_64(np.asarray(arm_cmd14[1][0], dtype=np.float64)))
        elif prefade_cmd14 is not None and trust >= 0.50:
            arm_src_b = pf_b
            arm_src_H = H_pf
        else:
            arm_src_b = b
            arm_src_H = H_raw

        arm_hdg_l_elb = arm_src_H.T @ (arm_src_b[9] - arm_src_b[8])
        arm_hdg_l_wri = arm_src_H.T @ (arm_src_b[10] - arm_src_b[8])
        arm_hdg_r_elb = arm_src_H.T @ (arm_src_b[12] - arm_src_b[11])
        arm_hdg_r_wri = arm_src_H.T @ (arm_src_b[13] - arm_src_b[11])

        gaps_raw = five_sphere_min_gaps(b, R)
        lift = max(0.0, float(gaps_raw.min()))

        Rp = R[0].copy()
        Rt = R[7].copy()
        H = yaw_mat64(Rp)

        # 1. Pitchless-waist Q1 spine-lean fusion + rank-safe soft tilt guardrail
        pa = math.asin(float(np.clip(-Rp[2, 0], -1.0, 1.0)))
        pt = math.asin(float(np.clip(-Rt[2, 0], -1.0, 1.0)))
        pb = float(np.clip(pa + 0.25 * (pt - pa), -0.62, math.radians(54.0)))
        Rp = orthonormalize_so3_64(H @ so3_exp64(np.array([0.0, pb - pa, 0.0])) @ H.T @ Rp)
        Rp = soft_tilt_clamp(Rp)
        H = yaw_mat64(Rp)

        # 2. Project torso onto Q1's exact 2-axis roll-yaw waist: R_pel^T R_tor = Rx(roll) Rz(yaw)
        dr = so3_log64(Rp.T @ Rt)
        w_roll = float(np.clip(dr[0], -0.24, 0.24))
        w_yaw = float(np.clip(dr[2], -0.85, 0.85))
        Rt = orthonormalize_so3_64(
            Rp @ axis_angle_mat64(np.array([1.0, 0.0, 0.0]), w_roll) @ axis_angle_mat64(_UP, w_yaw)
        )

        # 3. Whole-body CoM support-polygon backward counterbalance on supported forward bows
        w_bow = float(np.clip((pb - 0.34) / 0.43, 0.0, 1.0)) * float(
            np.clip((0.11 - abs(b[3, 2] - b[6, 2])) / 0.07, 0.0, 1.0)
        )
        if w_bow > 0.0:
            fk0, rt0, _ = self.fk(b[0], Rp, self.q_cur)
            com = _BODY_MASS_W @ (fk0 + (rt0 @ _BODY_IPOS[:, :, None])[:, :, 0])
            x_over = float((com - 0.5 * (b[3] + b[6])) @ H[:, 0])
            delta_shift = float(np.clip((x_over - 0.030) / 0.75, 0.0, 0.105)) * w_bow
        else:
            delta_shift = 0.0
        self.balance_shift += float(np.clip(delta_shift - self.balance_shift, -0.009, 0.009))
        b[[0, 1, 4, 7]] -= self.balance_shift * H[:, 0]

        if pb > 0.63 and float(np.max(np.abs(R[list(ANKLES_2), 2, 0]))) < 0.25:
            lift = 0.0
        self.lift_state += float(np.clip(lift - self.lift_state, -0.03, 0.03))
        lift = self.lift_state

        # 4. Bounded pelvis height & rate limit (Shepperd so3_log64 handles 180 deg steps cleanly!)
        p0 = b[0].copy()
        p0[2] = float(np.clip(p0[2] - lift, 0.260, 0.421)) + lift
        if self.prev_emit is not None:
            prev_p, prev_R, _ = self.prev_emit
            p0[:2] = prev_p[:2] + limit_vec_norm(p0[:2] - prev_p[:2], 0.045)
            d_rot = so3_log64(prev_R.T @ Rp)
            Rp = orthonormalize_so3_64(prev_R @ so3_exp64(limit_vec_norm(d_rot, 0.18)))
            H = yaw_mat64(Rp)
            Rt = orthonormalize_so3_64(
                Rp @ axis_angle_mat64(np.array([1.0, 0.0, 0.0]), w_roll) @ axis_angle_mat64(_UP, w_yaw)
            )

        # 5. Re-anchor elbow & wrist targets onto Q1's exact feasible shoulders
        p_tor_feas = p0 + Rp @ SEG_TPOSE_14[7]
        p_lsh_feas = p_tor_feas + Rt @ SEG_TPOSE_14[8]
        p_rsh_feas = p_tor_feas + Rt @ SEG_TPOSE_14[11]
        for sh_p, hdg_e, hdg_w, idx_e, idx_w in (
            (p_lsh_feas, arm_hdg_l_elb, arm_hdg_l_wri, 9, 10),
            (p_rsh_feas, arm_hdg_r_elb, arm_hdg_r_wri, 12, 13),
        ):
            dw = H @ hdg_w
            de = H @ hdg_e
            nw = float(np.linalg.norm(dw))
            u_w = (dw / nw) if nw > 1e-8 else (-Rt[:, 2])
            b[idx_w] = sh_p + smooth_arm_reach(nw) * u_w
            ne = float(np.linalg.norm(de))
            b[idx_e] = sh_p + (Q1_SEG_LEN_14[idx_e] * (de / ne) if ne > 1e-8 else (Rt @ SEG_TPOSE_14[idx_e]))

        # 6. Foot lateral anti-collision & 5-sphere clearance targets
        feet = b[list(ANKLES_2)].copy()
        lat = H[:, 1]
        sep = float((feet[0] - feet[1]) @ lat)
        if sep < 0.120:
            push = 0.5 * (0.120 - sep)
            feet[0] += push * lat
            feet[1] -= push * lat
        clearance = np.maximum(0.0, gaps_raw - float(gaps_raw.min()))
        # Distinguish settled double support from feet passing at the same X.
        feet_hdg = (feet - p0) @ H
        foot_dx = abs(float(feet_hdg[0, 0] - feet_hdg[1, 0]))
        rel_foot_vxy = 0.0
        if self.prev_emit is not None and self.prev_feet_hdg is not None:
            if self.same_target_ticks > 0:
                # Hold relative foot speed smoothly across 45Hz-vs-50Hz single-tick beat duplicates;
                # decay smoothly if genuinely stationary across multiple held ticks.
                rel_foot_vxy = float(self.prev_rel_foot_vxy * (0.85 ** min(self.same_target_ticks, 12)))
            else:
                rel_xy = feet_hdg[0, :2] - feet_hdg[1, :2]
                prev_rel_xy = self.prev_feet_hdg[0, :2] - self.prev_feet_hdg[1, :2]
                dt_f = (
                    float(packet_stamp_s - self.prev_feet_stamp_s)
                    if (packet_stamp_s > 0.0 and self.prev_feet_stamp_s > 0.0 and 0.008 <= (packet_stamp_s - self.prev_feet_stamp_s) <= 0.10)
                    else 0.020
                )
                raw_v = float(np.linalg.norm(rel_xy - prev_rel_xy) / dt_f)
                rel_foot_vxy = 0.65 * raw_v + 0.35 * self.prev_rel_foot_vxy
                self.prev_rel_foot_vxy = rel_foot_vxy
                if packet_stamp_s > 0.0:
                    self.prev_feet_stamp_s = float(packet_stamp_s)
        v_gate = float(np.clip(1.0 - rel_foot_vxy / 0.12, 0.0, 1.0))
        ds_gate = float(np.clip(1.0 - float(clearance.max()) / 0.025, 0.0, 1.0)
                        * np.clip(1.0 - foot_dx / 0.060, 0.0, 1.0) * v_gate)
        if ds_gate > 0.0:
            clearance *= 1.0 - 0.70 * ds_gate

        # Only boost the higher sole during grounded, upright walking.
        if lift == 0.0 and rel_foot_vxy > 0.12:
            swing_v_gate = _smoothstep((rel_foot_vxy - 0.12) / 0.18)
            upright_gate = _smoothstep((float(p0[2] - Q1_FLAT_ANKLE_Z_M) - 0.27) / 0.06)
            sw_idx = int(np.argmax(clearance))
            c_hi = float(clearance[sw_idx])
            u = c_hi - 0.006
            if u > 0.0:
                ramp = _smoothstep(u / 0.016)
                taper = 1.0 - _smoothstep((c_hi - 0.075) / 0.055)
                extra_lift = min(0.015, 0.45 * u * ramp * taper) * swing_v_gate * upright_gate
                clearance[sw_idx] += extra_lift
        feet[:, 2] = Q1_FLAT_ANKLE_Z_M + clearance + lift

        swing_frac = np.clip(clearance / 0.075, 0.0, 1.0)
        local_ank = np.einsum("ij,fjk->fik", H.T, R[list(ANKLES_2)])
        foot_yaw = np.clip(np.arctan2(local_ank[:, 1, 0], local_ank[:, 0, 0]), -0.55, 0.55)
        yaw_gain = 0.0 if flat_foot_mode else (0.55 * float(support_weight))
        rot_feet = np.stack(
            [H @ axis_angle_mat64(_UP, float(foot_yaw[f] * yaw_gain)) for f in range(2)],
            axis=0,
        )
        if not flat_foot_mode:
            swing_pitch = np.clip(np.arcsin(np.clip(-local_ank[:, 2, 0], -1.0, 1.0)), -0.20, 0.20) * swing_frac
            for f in range(2):
                rot_feet[f] = rot_feet[f] @ axis_angle_mat64(np.array([0.0, 1.0, 0.0]), float(swing_pitch[f]))

        # 7. Knee-flexion branch prior + 3-iteration active-set 22-DoF DLS solve
        dist_leg = np.linalg.norm((feet - p0) @ H, axis=1)
        flex = np.clip(0.18 + 2.0 * np.arccos(np.clip((dist_leg - 0.048) / 0.335, 0.52, 1.0)), 0.24, 2.20)
        pitch_pel = math.asin(float(np.clip(-Rp[2, 0], -1.0, 1.0)))
        theta_hip = -pitch_pel - np.arctan2((feet - p0) @ H[:, 0], np.maximum(0.15, p0[2] - feet[:, 2])) - 0.5 * flex

        init_q = self.q_cur.copy()
        prior_q = self.q_default.copy()
        prior_q[[3, 9]] = flex
        prior_q[[0, 6]] = theta_hip
        prior_q[[4, 10]] = np.clip(-pitch_pel - theta_hip - flex, -0.65, 0.32)
        prior_q[12] = w_roll
        prior_q[13] = w_yaw

        reg = np.array([0.42, 0.20, 0.20, 0.65, 0.20, 0.20] * 2 + [0.15, 0.15] + [0.040] * 8, dtype=np.float64)
        q = init_q.copy()
        if self.prev_emit is not None:
            lo = np.maximum(self.q_lo, init_q - 0.20)
            hi = np.minimum(self.q_hi, init_q + 0.20)
        else:
            lo = self.q_lo.copy()
            hi = self.q_hi.copy()
        lo[[3, 9]] = np.maximum(lo[[3, 9]], 0.14)

        A_base = np.diag(reg + 0.40)
        # Constant Hessian of 0.5 * w_sym * (left_knee - right_knee)^2.
        w_sym = 0.30 * ds_gate
        if w_sym > 0.0:
            A_base[3, 3] += w_sym
            A_base[9, 9] += w_sym
            A_base[3, 9] -= w_sym
            A_base[9, 3] -= w_sym
        tasks = (
            (6, feet[0], 26.0, rot_feet[0], 5.2 - 2.8 * float(swing_frac[0])),
            (12, feet[1], 26.0, rot_feet[1], 5.2 - 2.8 * float(swing_frac[1])),
            (4, b[2], 2.0, None, 0.0),
            (10, b[5], 2.0, None, 0.0),
            (14, None, 0.0, Rt, 6.0),
            (18, b[9], 4.5, None, 0.0),
            (19, b[10], 15.0, None, 0.0),
            (23, b[12], 4.5, None, 0.0),
            (24, b[13], 15.0, None, 0.0),
        )
        target_arm_hdg = []
        for hdg_w in (arm_hdg_l_wri, arm_hdg_r_wri):
            nw = float(np.linalg.norm(hdg_w))
            target_arm_hdg.append((smooth_arm_reach(nw) / nw) * hdg_w if nw > 1e-8 else np.array([0.0, 0.0, -0.25]))
        target_arm_hdg_2x3 = np.stack(target_arm_hdg, axis=0)

        def _dls_refine(q_start: np.ndarray, n_steps: int) -> np.ndarray:
            q_loc = q_start.copy()
            for _ in range(n_steps):
                pos_l, rot_l, ax_w_l = self.fk(p0, Rp, q_loc)
                H_mat = A_base.copy()
                g_vec = reg * (q_loc - prior_q) + 0.20 * (q_loc - init_q)
                if w_sym > 0.0:
                    g_sym = w_sym * (q_loc[3] - q_loc[9])
                    g_vec[3] += g_sym
                    g_vec[9] -= g_sym
                for bid, tgt_p, wp, tgt_R, wr in tasks:
                    Jp, Jr = self._joint_jacobian22(bid, pos_l, ax_w_l)
                    if tgt_p is not None and wp > 0.0:
                        w2 = wp * wp
                        H_mat += w2 * (Jp.T @ Jp)
                        g_vec += w2 * (Jp.T @ (pos_l[bid] - tgt_p))
                    if tgt_R is not None and wr > 0.0:
                        w2 = wr * wr
                        H_mat += w2 * (Jr.T @ Jr)
                        g_vec -= w2 * (Jr.T @ (rot_l[bid] @ so3_log64(rot_l[bid].T @ tgt_R)))
                dq = np.linalg.solve(H_mat, -g_vec)
                blocked = ((dq > 0.0) & (q_loc >= hi - 1e-7)) | ((dq < 0.0) & (q_loc <= lo + 1e-7))
                if blocked.any():
                    H_mat[:, blocked] = 0.0
                    H_mat[blocked, :] = 0.0
                    H_mat[blocked, blocked] = 1.0
                    g_vec[blocked] = 0.0
                    dq = np.linalg.solve(H_mat, -g_vec)
                q_loc = np.clip(q_loc + np.clip(dq, -0.28, 0.28), lo, hi)
            return q_loc

        n_it = 6 if self.prev_emit is None else self.n_iters
        q = _dls_refine(q, n_it)

        # 7b. Multi-seed 4-DoF arm branch escape (`B1`, `R6/R7 C`: eliminates trapped PICO/FGP minima!)
        q, branch_switched, multi_step_active = self._maybe_escape_arm_branches(
            p0,
            Rp,
            q,
            init_q,
            b,
            target_arm_hdg_2x3=target_arm_hdg_2x3,
            held_ticks=self.same_target_ticks,
            prev_emitted_arm_res=(self.last_emitted_arm_res if self.same_target_ticks >= 5 else None),
            prev_emitted_wri_res=(self.last_emitted_wri_res if self.same_target_ticks >= 5 else None),
            lo_step=lo,
            hi_step=hi,
        )

        # 8. Exact Q1 FK + nonadjacent self-collision/floor clearance + post-grounding verification (`B2`, `R4 #7c`)
        p0, q, min_self, min_nff = self._resolve_model_clearance(p0, Rp, q, lo, hi, lift)
        p14, rb14 = self.fk14_canonical(p0, Rp, q)
        foot_gaps = five_sphere_min_gaps(p14, rb14)

        def _compute_post_support(p0_v: np.ndarray, Rp_v: np.ndarray, q_v: np.ndarray, p14_v: np.ndarray, fg_v: np.ndarray):
            H_v = yaw_mat64(Rp_v)
            if self.prev_foot_z is None:
                fvz = np.zeros(2, dtype=np.float64)
            else:
                fvz = np.abs(p14_v[list(ANKLES_2), 2] - self.prev_foot_z) * 50.0
            c_h = np.clip(1.0 - fg_v / 0.025, 0.0, 1.0)
            c_s = np.clip(1.0 - fvz / 0.35, 0.25, 1.0)
            cont = (c_h * c_s * float(np.clip(trust, 0.25, 1.0))).astype(np.float32)
            fk_p, rt_p, _ = self.fk(p0_v, Rp_v, q_v)
            com_p = _BODY_MASS_W @ (fk_p + (rt_p @ _BODY_IPOS[:, :, None])[:, :, 0])
            cw = np.maximum(cont.astype(np.float64), 0.10)
            sup_c = (cw[0] * p14_v[3] + cw[1] * p14_v[6]) / (cw[0] + cw[1])
            return H_v, cont, float((com_p - sup_c) @ H_v[:, 0]), float((p14_v[3] - p14_v[6]) @ H_v[:, 1])

        def _arm_vec_res_from_p14(Rp_v: np.ndarray, p14_v: np.ndarray) -> np.ndarray:
            H_v = yaw_mat64(Rp_v)
            proj_hdg = (p14_v[[10, 13]] - p14_v[[8, 11]]) @ H_v
            return np.linalg.norm(proj_hdg - target_arm_hdg_2x3, axis=-1)

        H, contact, com_over_sup, post_foot_sep = _compute_post_support(p0, Rp, q, p14, foot_gaps)

        def _check_geom_valid(p0_v: np.ndarray, Rp_v: np.ndarray, q_v: np.ndarray, ms_v: float, mnf_v: float) -> bool:
            return bool(
                np.isfinite(p0_v).all()
                and np.isfinite(Rp_v).all()
                and np.isfinite(q_v).all()
                and abs(float(np.linalg.det(Rp_v)) - 1.0) < 1e-4
                and np.max(np.abs(Rp_v.T @ Rp_v - np.eye(3))) < 1e-4
                and (0.18 <= float(p0_v[2]) - lift <= 0.52)
                and float(Rp_v[2, 2]) >= 0.45
                and ms_v >= -0.002
                and mnf_v >= -0.002
            )

        geom_valid = _check_geom_valid(p0, Rp, q, min_self, min_nff)
        fallback_used = False
        if not geom_valid:
            fallback_used = True
            self.consecutive_fallbacks = getattr(self, "consecutive_fallbacks", 0) + 1
            self.total_fallbacks = getattr(self, "total_fallbacks", 0) + 1
            if self.prev_emit is not None:
                prev_p_fb, prev_R_fb, prev_q_fb = (x.copy() for x in self.prev_emit)
                lo_fb = np.maximum(self.q_lo_hard, init_q - 0.20)
                hi_fb = np.minimum(self.q_hi_hard, init_q + 0.20)
                use_held_fb = (getattr(self, "same_target_ticks", 0) >= 4) or (self.consecutive_fallbacks >= 8)
                q_cold_escape = prior_q.copy()
                if use_held_fb:
                    for sl_c, elb_c, wri_c, ie_c, iw_c, sgn_c in (
                        (slice(14, 18), 18, 19, 9, 10, +1.0),
                        (slice(18, 22), 23, 24, 12, 13, -1.0),
                    ):
                        seeds_c = (
                            self.q_default[sl_c],
                            np.array([-0.75, 0.45 * sgn_c, 0.0, 0.90], dtype=np.float64),
                            np.array([0.35, 0.85 * sgn_c, 0.45 * sgn_c, 0.45], dtype=np.float64),
                            np.array([-1.35, 0.95 * sgn_c, -0.45 * sgn_c, 0.55], dtype=np.float64),
                        )
                        best_c4 = self.q_default[sl_c]
                        best_c_cost = float("inf")
                        for sd_c in seeds_c:
                            c4_v, c_cost_v = self._solve_arm4_candidate(
                                p0, Rp, q_cold_escape, sl_c, sd_c, elb_c, wri_c, b[ie_c], b[iw_c]
                            )
                            if c_cost_v < best_c_cost:
                                best_c_cost = c_cost_v
                                best_c4 = c4_v
                        q_cold_escape[sl_c] = best_c4
                else:
                    q_l_c, _ = self._solve_arm4_candidate(
                        p0, Rp, q_cold_escape, slice(14, 18), self.q_default[14:18], 18, 19, b[9], b[10]
                    )
                    q_r_c, _ = self._solve_arm4_candidate(
                        p0, Rp, q_cold_escape, slice(18, 22), self.q_default[18:22], 23, 24, b[12], b[13]
                    )
                    q_cold_escape[14:18] = q_l_c
                    q_cold_escape[18:22] = q_r_c

                q_def_out = prior_q.copy()
                q_def_out[14:22] = self.q_default[14:22]
                q_def_out[15] = min(self.q_hi[15], q_def_out[15] + 0.25)
                q_def_out[19] = max(self.q_lo[19], q_def_out[19] - 0.25)

                candidates_fb = [
                    np.clip(0.50 * prev_q_fb + 0.50 * q, lo_fb, hi_fb),
                    np.clip(prev_q_fb + np.clip(q_cold_escape - prev_q_fb, -0.18, 0.18), lo_fb, hi_fb),
                    np.clip(prev_q_fb + np.clip(q_def_out - prev_q_fb, -0.18, 0.18), lo_fb, hi_fb),
                    np.clip(prev_q_fb, lo_fb, hi_fb),
                ]
                if use_held_fb:
                    q_flare = np.clip(prev_q_fb + np.clip(q_cold_escape - prev_q_fb, -0.18, 0.18), lo_fb, hi_fb)
                    q_flare[15] = min(hi_fb[15], max(q_flare[15], prev_q_fb[15] + 0.14))
                    q_flare[19] = max(lo_fb[19], min(q_flare[19], prev_q_fb[19] - 0.14))
                    candidates_fb.insert(1, q_flare)

                stay_idx_fb = len(candidates_fb) - 1
                best_fb: tuple[float, np.ndarray, np.ndarray, np.ndarray, float, float] | None = None
                for idx_fb, q_try in enumerate(candidates_fb):
                    p_try = p0.copy() if idx_fb < stay_idx_fb else prev_p_fb.copy()
                    R_try = Rp.copy() if idx_fb < stay_idx_fb else prev_R_fb.copy()
                    p_try, q_try, ms_try, mnf_try = self._resolve_model_clearance(p_try, R_try, q_try, lo_fb, hi_fb, lift)
                    if _check_geom_valid(p_try, R_try, q_try, ms_try, mnf_try):
                        fk_fb, _, _ = self.fk(p_try, R_try, q_try)
                        wri_fb = float(np.linalg.norm(fk_fb[19] - b[10]) + np.linalg.norm(fk_fb[24] - b[13]))
                        if use_held_fb:
                            p14_fb, _ = self.fk14_canonical(p_try, R_try, q_try)
                            arm_fb = _arm_vec_res_from_p14(R_try, p14_fb)
                            stag_pen = 0.008 * min(self.consecutive_fallbacks, 5) if idx_fb == stay_idx_fb else 0.0
                            fb_err = float(np.sum(arm_fb)) + 0.35 * wri_fb + stag_pen
                        else:
                            fb_err = wri_fb
                        if best_fb is None or fb_err < best_fb[0]:
                            best_fb = (fb_err, p_try, R_try, q_try, ms_try, mnf_try)
                if best_fb is not None:
                    _, p0, Rp, q, min_self, min_nff = best_fb
                    geom_valid = True
                else:
                    p0, Rp, q = prev_p_fb, prev_R_fb, np.clip(prev_q_fb, lo_fb, hi_fb)
                    p0, q, min_self, min_nff = self._resolve_model_clearance(p0, Rp, q, lo_fb, hi_fb, lift)
                    geom_valid = _check_geom_valid(p0, Rp, q, min_self, min_nff)
                p14, rb14 = self.fk14_canonical(p0, Rp, q)
                foot_gaps = five_sphere_min_gaps(p14, rb14)
                H, contact, com_over_sup, post_foot_sep = _compute_post_support(p0, Rp, q, p14, foot_gaps)
                branch_switched = False
                multi_step_active = False
            else:
                # Cold first-call clearance rescue (`prev_emit is None`): flare arms slightly toward collision-free default!
                q_cold_fb = q.copy()
                q_cold_fb[14:22] = 0.5 * q_cold_fb[14:22] + 0.5 * self.q_default[14:22]
                q_cold_fb[15] = min(self.q_hi_hard[15], max(q_cold_fb[15], 0.25))
                q_cold_fb[19] = max(self.q_lo_hard[19], min(q_cold_fb[19], -0.25))
                p_try, q_try, ms_try, mnf_try = self._resolve_model_clearance(
                    p0, Rp, q_cold_fb, self.q_lo_hard, self.q_hi_hard, lift
                )
                if not _check_geom_valid(p_try, Rp, q_try, ms_try, mnf_try):
                    q_cold_fb = self.q_default.copy()
                    p_try, q_try, ms_try, mnf_try = self._resolve_model_clearance(
                        p0, Rp, q_cold_fb, self.q_lo_hard, self.q_hi_hard, lift
                    )
                p0, q, min_self, min_nff = p_try, q_try, ms_try, mnf_try
                p14, rb14 = self.fk14_canonical(p0, Rp, q)
                foot_gaps = five_sphere_min_gaps(p14, rb14)
                H, contact, com_over_sup, post_foot_sep = _compute_post_support(p0, Rp, q, p14, foot_gaps)
                geom_valid = _check_geom_valid(p0, Rp, q, min_self, min_nff)
        else:
            self.consecutive_fallbacks = 0

        # 8b. Stationary-target lower-error feasible incumbent guard + 2-cycle rejection (`R6/R7 C`)!
        prev_sig = getattr(self, "_last_cmd_sig", None)
        is_held_stationary = getattr(self, "same_target_ticks", 0) >= 8
        bal_tol = 0.0025 if is_held_stationary else 1e-5
        lift_tol = 0.0025 if is_held_stationary else 1e-5
        if (
            self.prev_emit is not None
            and prev_sig is not None
            and (not multi_step_active)
            and float(np.max(np.abs(b_in_sig - prev_sig[0]))) <= 1e-5
            and float(np.max(np.abs(R_in_sig - prev_sig[1]))) <= 1e-5
            and float(np.max(np.abs(target_arm_hdg_2x3 - prev_sig[2]))) <= 1e-5
            and abs(float(trust) - prev_sig[3]) <= 1e-4
            and abs(float(support_weight) - prev_sig[4]) <= 1e-4
            and len(prev_sig) >= 7
            and abs(float(self.balance_shift) - prev_sig[5]) <= bal_tol
            and abs(float(lift) - prev_sig[6]) <= lift_tol
        ):
            prev_p_inc, prev_R_inc, prev_q_inc = self.prev_emit
            xy_tol = 0.005 if is_held_stationary else 1e-4
            rot_tol = 0.005 if is_held_stationary else 1e-4
            if float(np.max(np.abs(p0[:2] - prev_p_inc[:2]))) <= xy_tol and float(np.max(np.abs(Rp - prev_R_inc))) <= rot_tol:
                new_arm_res = _arm_vec_res_from_p14(Rp, p14)
                lo_inc = np.maximum(self.q_lo_hard, init_q - 0.20)
                hi_inc = np.minimum(self.q_hi_hard, init_q + 0.20)
                p_base_inc = p0.copy() if is_held_stationary else prev_p_inc.copy()
                p_inc_c, q_inc_c, ms_inc, mnf_inc = self._resolve_model_clearance(
                    p_base_inc, Rp.copy(), np.clip(prev_q_inc.copy(), lo_inc, hi_inc), lo_inc, hi_inc, lift
                )
                inc_valid = _check_geom_valid(p_inc_c, Rp, q_inc_c, ms_inc, mnf_inc)
                if inc_valid:
                    p14_inc, rb14_inc = self.fk14_canonical(p_inc_c, Rp, q_inc_c)
                    inc_arm_res = _arm_vec_res_from_p14(Rp, p14_inc)
                    prev2_q = getattr(self, "_prev2_emit_q", None)
                    recent_qs = getattr(self, "_held_recent_q", ())
                    best_pose_cur = getattr(self, "_held_best_pose", None)
                    best_sum_ref = float(best_pose_cur[0]) if best_pose_cur is not None else float(np.sum(inc_arm_res))
                    multi_lag_repeat = bool(
                        self.same_target_ticks >= 28
                        and float(np.max(np.abs(q - prev_q_inc))) > 1e-4
                        and any(float(np.max(np.abs(q - qh))) <= 0.020 for qh in recent_qs)
                        and float(np.sum(new_arm_res)) >= best_sum_ref - 5e-4
                    )
                    if multi_lag_repeat:
                        self._held_locked = True
                        self.arm_escape_plan = [None, None]
                        self.arm_branch_goal = [None, None]
                    two_cycle = bool(
                        is_held_stationary
                        and (
                            multi_lag_repeat
                            or (
                                prev2_q is not None
                                and float(np.max(np.abs(q - prev_q_inc))) > 0.005
                                and float(np.max(np.abs(q - prev2_q))) <= 0.015
                                and float(np.sum(new_arm_res)) >= float(np.sum(inc_arm_res)) - 2e-4
                            )
                        )
                    )
                    regressed = (
                        (not geom_valid)
                        or two_cycle
                        or (
                            float(np.max(new_arm_res)) > float(np.max(inc_arm_res)) + 2e-4
                            and float(np.sum(new_arm_res)) > float(np.sum(inc_arm_res)) + 2e-4
                        )
                        or float(np.sum(new_arm_res)) > float(np.sum(inc_arm_res)) + 1.5e-3
                    )
                    stalled_high = (
                        getattr(self, "same_target_ticks", 0) >= 4
                        and float(np.max(inc_arm_res)) > 0.085
                        and float(np.sum(new_arm_res)) >= float(np.sum(inc_arm_res)) - 1e-3
                    )
                    if regressed or stalled_high:
                        # Test 3 extra local DLS iterations; if still trapped >85mm on a held command, step along feasible cold target!
                        cand_Direct_trials: list[np.ndarray] = [_dls_refine(q_inc_c, 3)]
                        if getattr(self, "same_target_ticks", 0) >= 4 and float(np.max(inc_arm_res)) > 0.085:
                            if getattr(self, "_held_feas_opt_q", None) is None:
                                cold_ref = Q1FeasibleProjector(n_iters=6)
                                cold_pose_opt = None
                                for _ in range(4):
                                    cold_pose_opt = cold_ref.project(
                                        b_in_sig,
                                        R_in_sig,
                                        prefade_cmd14=prefade_cmd14,
                                        arm_cmd14=arm_cmd14,
                                        age_s=age_s,
                                        trust=trust,
                                        support_weight=support_weight,
                                        flat_foot_mode=flat_foot_mode,
                                    )
                                assert cold_pose_opt is not None
                                self._held_feas_opt_q = cold_pose_opt.q.astype(np.float64).copy()
                            q_feas_opt = self._held_feas_opt_q
                            assert q_feas_opt is not None
                            q_step_opt = q_inc_c.copy()
                            for side_opt, sl_opt in ((0, slice(14, 18)), (1, slice(18, 22))):
                                if float(inc_arm_res[side_opt]) > 0.085:
                                    q_step_opt[sl_opt] = np.clip(
                                        q_inc_c[sl_opt] + np.clip(q_feas_opt[sl_opt] - q_inc_c[sl_opt], -0.198, 0.198),
                                        lo[sl_opt],
                                        hi[sl_opt],
                                    )
                            cand_Direct_trials.append(q_step_opt)

                        accepted_ref = False
                        best_ref_sum = float(np.sum(inc_arm_res)) - 1e-5
                        for q_ref_try in cand_Direct_trials:
                            p_ref_c, q_ref_c, ms_ref, mnf_ref = self._resolve_model_clearance(
                                p0.copy(), Rp.copy(), q_ref_try, lo, hi, lift
                            )
                            if _check_geom_valid(p_ref_c, Rp, q_ref_c, ms_ref, mnf_ref):
                                p14_ref, rb14_ref = self.fk14_canonical(p_ref_c, Rp, q_ref_c)
                                ref_arm_res = _arm_vec_res_from_p14(Rp, p14_ref)
                                if (
                                    float(np.max(ref_arm_res)) <= float(np.max(inc_arm_res)) + 1e-4
                                    and float(np.sum(ref_arm_res)) <= best_ref_sum
                                ):
                                    best_ref_sum = float(np.sum(ref_arm_res))
                                    p0, q, min_self, min_nff = p_ref_c, q_ref_c, ms_ref, mnf_ref
                                    p14, rb14 = p14_ref, rb14_ref
                                    foot_gaps = five_sphere_min_gaps(p14, rb14)
                                    H, contact, com_over_sup, post_foot_sep = _compute_post_support(p0, Rp, q, p14, foot_gaps)
                                    geom_valid = True
                                    branch_switched = False
                                    fallback_used = False
                                    self.consecutive_fallbacks = 0
                                    accepted_ref = True
                        if (not accepted_ref) and regressed:
                            p0, q, min_self, min_nff = p_inc_c, q_inc_c, ms_inc, mnf_inc
                            p14, rb14 = p14_inc, rb14_inc
                            foot_gaps = five_sphere_min_gaps(p14, rb14)
                            H, contact, com_over_sup, post_foot_sep = _compute_post_support(p0, Rp, q, p14, foot_gaps)
                            geom_valid = True
                            branch_switched = False
                            fallback_used = False
                            self.consecutive_fallbacks = 0

        # 8c. Long-hold progress budget & multi-period cycle lock (`R8 1.C`: FGP k=3322 & PICO k=4854; untouched for <28 ticks)!
        if self.same_target_ticks >= 16 and self.prev_emit is not None:
            if not hasattr(self, "_held_recent_q"):
                self._held_recent_q = deque(maxlen=16)
            cur_arm_res_post = _arm_vec_res_from_p14(Rp, p14)
            cur_sum_post = float(np.sum(cur_arm_res_post))
            cur_max_post = float(np.max(cur_arm_res_post))
            best_pose_prev = getattr(self, "_held_best_pose", None)
            if geom_valid and (best_pose_prev is None or cur_sum_post < float(best_pose_prev[0]) - 2e-4):
                self._held_best_pose = (cur_sum_post, cur_max_post, p0.copy(), Rp.copy(), q.copy())
                self._held_no_improve_ticks = 0
            else:
                self._held_no_improve_ticks = getattr(self, "_held_no_improve_ticks", 0) + 1

            if self.same_target_ticks >= 28:
                prev_p_h, prev_R_h, prev_q_h = self.prev_emit
                dq_cur_h = float(np.max(np.abs(q - prev_q_h)))
                repeated_any_lag = bool(
                    dq_cur_h > 1e-4
                    and any(float(np.max(np.abs(q - qh))) <= 0.020 for qh in self._held_recent_q)
                    and (best_pose_prev is not None and cur_sum_post >= float(best_pose_prev[0]) - 5e-4)
                )
                budget_stalled = bool(
                    self.same_target_ticks >= 36
                    and getattr(self, "_held_no_improve_ticks", 0) >= 8
                    and dq_cur_h > 1e-4
                )
                if repeated_any_lag or budget_stalled:
                    self._held_locked = True
                    self.arm_escape_plan = [None, None]
                    self.arm_branch_goal = [None, None]

                if bool(getattr(self, "_held_locked", False)):
                    lo_lk = np.maximum(self.q_lo_hard, init_q - 0.20)
                    hi_lk = np.minimum(self.q_hi_hard, init_q + 0.20)
                    best_p_now = getattr(self, "_held_best_pose", None)
                    q_goal_lk = best_p_now[4] if best_p_now is not None else prev_q_h
                    dq_goal_lk = float(np.max(np.abs(q_goal_lk - prev_q_h)))
                    q_try_lk = np.clip(prev_q_h + np.clip(q_goal_lk - prev_q_h, -0.195, 0.195), lo_lk, hi_lk)
                    p_lk, q_lk, ms_lk, mnf_lk = self._resolve_model_clearance(
                        p0.copy(), Rp.copy(), q_try_lk, lo_lk, hi_lk, lift
                    )
                    if _check_geom_valid(p_lk, Rp, q_lk, ms_lk, mnf_lk):
                        p0, q, min_self, min_nff = p_lk, q_lk, ms_lk, mnf_lk
                        p14, rb14 = self.fk14_canonical(p0, Rp, q)
                        foot_gaps = five_sphere_min_gaps(p14, rb14)
                        H, contact, com_over_sup, post_foot_sep = _compute_post_support(p0, Rp, q, p14, foot_gaps)
                        geom_valid = True
                        branch_switched = False
                        fallback_used = False
                        self.consecutive_fallbacks = 0
                        if dq_goal_lk > 1e-4 and float(np.max(np.abs(q - prev_q_h))) < 1e-4:
                            lk_res = _arm_vec_res_from_p14(Rp, p14)
                            self._held_best_pose = (float(np.sum(lk_res)), float(np.max(lk_res)), p0.copy(), Rp.copy(), q.copy())
            self._held_recent_q.append(q.copy())
        elif self.same_target_ticks >= 4:
            if not hasattr(self, "_held_recent_q"):
                self._held_recent_q = deque(maxlen=16)
            self._held_recent_q.append(q.copy())

        self._last_cmd_sig = (
            b_in_sig,
            R_in_sig,
            target_arm_hdg_2x3.copy(),
            float(trust),
            float(support_weight),
            float(self.balance_shift),
            float(lift),
        )

        self.prev_foot_z = p14[list(ANKLES_2), 2].copy()
        self.prev_feet_hdg = feet_hdg.copy()

        self._prev2_emit_q = self.prev_emit[2].copy() if self.prev_emit is not None else None
        self.q_cur = q.copy()
        self.p_cur = p0.copy()
        self.R_cur = Rp.copy()
        self.prev_emit = (p0.copy(), Rp.copy(), q.copy())

        proj_wrist_rel = (p14[list(WRISTS_2)] - p14[0:1]) @ H
        wrist_res = np.linalg.norm(proj_wrist_rel - raw_wrist_rel, axis=-1)
        pf_wrist_res = np.linalg.norm(proj_wrist_rel - prefade_wrist_rel, axis=-1)

        proj_arm_hdg = (p14[[10, 13]] - p14[[8, 11]]) @ H
        unclamped_arm_hdg = np.stack((arm_hdg_l_wri, arm_hdg_r_wri), axis=0)
        unclamped_res = np.linalg.norm(proj_arm_hdg - unclamped_arm_hdg, axis=-1)
        arm_vec_res = np.linalg.norm(proj_arm_hdg - target_arm_hdg_2x3, axis=-1)
        fk_emit_post, _, _ = self.fk(p0, Rp, q)
        self.last_emitted_arm_res = arm_vec_res.copy()
        self.last_emitted_wri_res = np.array(
            [
                float(np.linalg.norm(fk_emit_post[19] - b[10])),
                float(np.linalg.norm(fk_emit_post[24] - b[13])),
            ],
            dtype=np.float64,
        )
        proj_tilt_deg = float(np.degrees(np.arccos(np.clip(Rp[2, 2], -1.0, 1.0))))
        ik_ms = (perf_counter_ns() - t0_ns) * 1e-6

        diag = HumanIntentDiagnostics(
            sample_id=sid,
            packet_stamp_s=float(packet_stamp_s),
            prefade_wrist_rel_pelvis=prefade_wrist_rel.astype(np.float32),
            raw_wrist_rel_pelvis=raw_wrist_rel.astype(np.float32),
            proj_wrist_rel_pelvis=proj_wrist_rel.astype(np.float32),
            prefade_wrist_residual_m=pf_wrist_res.astype(np.float32),
            wrist_residual_m=wrist_res.astype(np.float32),
            unclamped_arm_vector_residual_m=unclamped_res.astype(np.float32),
            arm_vector_residual_m=arm_vec_res.astype(np.float32),
            raw_ankle_world=raw_ankle_world.astype(np.float32),
            proj_sole_min_gap_m=foot_gaps.astype(np.float32),
            prefade_pelvis_tilt_deg=prefade_tilt_deg,
            raw_pelvis_tilt_deg=raw_tilt_deg,
            raw_chest_tilt_deg=raw_chest_tilt_deg,
            proj_pelvis_tilt_deg=proj_tilt_deg,
            com_backward_shift_m=float(self.balance_shift),
            post_fk_foot_lat_sep_m=post_foot_sep,
            post_fk_com_over_support_m=com_over_sup,
            commanded_lift_m=float(lift),
            trust=float(np.clip(trust, 0.0, 1.0)),
            support_weight=float(support_weight),
            arm_branch_switched=bool(branch_switched),
            geometry_valid=geom_valid,
            ik_solve_ms=float(ik_ms),
            fallback_used=bool(fallback_used),
        )
        return ProjectedPoseQ1(
            p=p0.astype(np.float32),
            R=Rp.astype(np.float32),
            q=q.astype(np.float32),
            body_p14=p14.astype(np.float32),
            body_R14=rb14.astype(np.float32),
            contact=contact,
            age_s=float(np.clip(age_s, 0.0, 1.0)),
            trust=float(np.clip(trust, 0.0, 1.0)),
            diag=diag,
        )


def compute_stand_pose_q1() -> ProjectedPoseQ1:
    proj = Q1FeasibleProjector(n_iters=1)
    p0 = np.array([0.0, 0.0, 0.4205], dtype=np.float64)
    R0 = np.eye(3, dtype=np.float64)
    q0 = proj.q_default.copy()
    p14, rb14 = proj.fk14_canonical(p0, R0, q0)
    dz = -float(five_sphere_min_gaps(p14, rb14).min())
    p0[2] += dz
    p14[:, 2] += dz
    foot_gaps = five_sphere_min_gaps(p14, rb14)
    w_rel = (p14[list(WRISTS_2)] - p14[0:1]).astype(np.float32)
    z2 = np.zeros(2, dtype=np.float32)
    diag = HumanIntentDiagnostics(
        sample_id=0,
        packet_stamp_s=-1.0,
        prefade_wrist_rel_pelvis=w_rel,
        raw_wrist_rel_pelvis=w_rel,
        proj_wrist_rel_pelvis=w_rel,
        prefade_wrist_residual_m=z2,
        wrist_residual_m=z2,
        unclamped_arm_vector_residual_m=z2,
        arm_vector_residual_m=z2,
        raw_ankle_world=p14[list(ANKLES_2)].astype(np.float32),
        proj_sole_min_gap_m=foot_gaps.astype(np.float32),
        prefade_pelvis_tilt_deg=0.0,
        raw_pelvis_tilt_deg=0.0,
        raw_chest_tilt_deg=0.0,
        proj_pelvis_tilt_deg=0.0,
        com_backward_shift_m=0.0,
        post_fk_foot_lat_sep_m=float(p14[3, 1] - p14[6, 1]),
        post_fk_com_over_support_m=0.0,
        commanded_lift_m=0.0,
        trust=0.0,
        support_weight=1.0,
        arm_branch_switched=False,
        geometry_valid=True,
        ik_solve_ms=0.0,
    )
    return ProjectedPoseQ1(
        p=p0.astype(np.float32),
        R=R0.astype(np.float32),
        q=q0.astype(np.float32),
        body_p14=p14.astype(np.float32),
        body_R14=rb14.astype(np.float32),
        contact=np.ones(2, dtype=np.float32),
        age_s=1.0,
        trust=0.0,
        diag=diag,
    )


STAND_POSE_Q1 = compute_stand_pose_q1()


# Raw OpenXR measurements and the causal contact tracker


C_OPENXR = np.array([[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])
FEET = [7, 8, 10, 11]  # left/right ankle, left/right toe

def chirality_sign(p):
    """Signed anatomical volume in m³. Check on an upright opening stance."""
    p = np.asarray(p, dtype=float)
    if p.shape != (24, 3):
        raise ValueError("Expected 24 positions")
    forward = (p[10] - p[7] + p[11] - p[8]) * 0.5
    return float(np.cross(p[1] - p[2], p[9] - p[0]) @ forward)


def _array(value, shape):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite SMPL array with shape {shape}")
    return a


def _tracker(row):
    # The recorded coord field is historical. The hardware globals are
    # OpenXR, as verified from the signed volume of the raw standing pose.
    if row.get("coord", "openxr") not in ("unity_yup", "openxr", "openxr_yup"):
        raise ValueError("Unrecognised PICO coordinate frame")
    b = _array(row["body_joints_24_7"], (24, 7))
    if (np.linalg.norm(b[:, 3:], axis=1) < 1e-6).any():
        raise ValueError("Zero PICO quaternion")
    return b


TRACKED = list(TRACKED_14)
SMPL14 = list(SMPL_14)
PARENT14 = list(PARENT_14)
_PARENT = [0, *PARENT14[1:]]
_SEG = SEG_TPOSE_14
Q1_LEN = Q1_SEG_LEN_14


ANCHORS = [1, 4, 8, 11]
LIMBS = [2, 3, 5, 6, 9, 10, 12, 13]
ANKLES = [3, 6]
HEEL_LOCAL = np.array([-.0585, 0., -.04])
TOE_LOCAL = np.array([.115, 0., -.04])
_SOLES = np.stack([HEEL_LOCAL, HEEL_LOCAL, TOE_LOCAL, TOE_LOCAL])
_FEET = [3, 6, 3, 6]
_CONTACT_PITCH = np.pi / 18

def _yaw(R):
    angle = np.arctan2(R[..., 1, 0], R[..., 0, 0])
    c, s = np.cos(angle), np.sin(angle)
    z, o = np.zeros_like(c), np.ones_like(c)
    return np.stack((c, -s, z, s, c, z, z, z, o), axis=-1).reshape(c.shape + (3, 3))


def sole_points(p, Rb):
    """L heel, R heel, L toe, R toe. Ignore roll in the ground contact model."""
    R = Rb[..., _FEET, :, :]
    yaw = np.arctan2(R[..., 1, 0], R[..., 0, 0])
    # As in YQ45, limit the sole proxy to ±10 degrees. The observed body
    # rotation in the command retains the full calibrated pitch and roll.
    pitch = np.clip(np.arcsin(np.clip(-R[..., 2, 0], -1., 1.)), -_CONTACT_PITCH, _CONTACT_PITCH)
    x = _SOLES[:, 0] * np.cos(pitch) + _SOLES[:, 2] * np.sin(pitch)
    z = _SOLES[:, 2] * np.cos(pitch) - _SOLES[:, 0] * np.sin(pitch)
    return p[..., _FEET, :] + np.stack((x * np.cos(yaw), x * np.sin(yaw), z), axis=-1)


def _tree(delta):
    """Sum parent→child world vectors, preserving the root in row zero."""
    for k, parent in enumerate(PARENT14[1:], 1):
        delta[k] += delta[parent]
    return delta


def _project(p, Rb, lift):
    """Reimpose the rigid segments after filtering, including during a stale fade."""
    d = p - p[_PARENT]
    d[0] = p[0]
    d[ANCHORS] = (Rb[[0, 0, 7, 7]] @ _SEG[ANCHORS, :, None])[..., 0]
    lengths = np.linalg.norm(d[LIMBS], axis=-1)
    # Antipodal directions can cancel when interpolating. Use the current
    # parent attitude for this degenerate case, preserving exact lengths.
    for j in np.flatnonzero(lengths < 1e-9):
        k = LIMBS[j]
        d[k] = Rb[PARENT14[k]] @ _SEG[k]
        lengths[j] = Q1_LEN[k]
    d[LIMBS] *= (Q1_LEN[LIMBS] / lengths)[:, None]
    out = _tree(d)
    out[:, 2] += lift - sole_points(out, Rb)[:, 2].min()
    return out


# Q1 has an offset ankle-pitch joint. Express its default stance on the fixed
# T-pose chords too, so a dropout cannot inject a spurious change of leg length.
STAND_P14 = _project(STAND_P14_RAW, STAND_RB14, 0.)
class CausalKinematicGlobalTracker:
    """Contact selection in measured human space, no-slip integration on Q1."""

    def __init__(self):
        self.xy = np.zeros(2)
        self.stamp = self.contact = self.flight_start = None
        self.lift = 0.
        self.clipped = False

    def takeoff(self, witness4, root_z, arrival_s):
        if self.stamp is None:
            return False
        dt = arrival_s - self.stamp
        return (0 < dt <= .12 and root_z - self.root_z > .5 * dt and
                (witness4[:, 2] - self.witness[:, 2]).min() > .22 * dt)

    def unsupported(self, p, Rb, witness4, arrival_s, stance):
        """A stance heuristic for kneeling or collapsed lower-body estimates.

        The equal-segment approximation at Q1 knee flexion of 140 degrees
        gives cos(70°) of standing extension. Apply it only when *both* legs
        are this short in Z and neither shoe is in the contact pitch range.
        Keep high single-knee lifts, flat-foot squats and airborne tucks.
        """
        if p[0, 2] - p[[7, 8], 2].min() >= stance * np.cos(np.deg2rad(70)):
            return False
        if np.any(np.abs(Rb[ANKLES, 2, 0]) <= np.sin(_CONTACT_PITCH)):
            return False
        if self.flight_start is not None and arrival_s - self.flight_start <= .55:
            if arrival_s - self.stamp <= .12 and np.all(witness4[:, 2] > self.takeoff_z):
                return False
        return not self.takeoff(witness4, p[0, 2], arrival_s)

    def update(self, p, Rb, witness4, root_z, arrival_s, scale):
        feet = sole_points(p, Rb)
        if self.stamp is not None:
            dt = arrival_s - self.stamp
            if dt <= 0:
                raise ValueError("Expected increasing packet times")
            step = witness4 - self.witness
            prev_z = self.witness[:, 2]
            z = witness4[:, 2]
            clearance = np.maximum(prev_z - prev_z.min(), z - z.min())
            travel = np.linalg.norm(step[:, :2], axis=1)
            speed = travel / max(dt, 1e-3)
            score = (speed / 0.10) + (clearance / 0.025)
            if self.contact is not None and 0 <= self.contact < len(score):
                score[self.contact] -= 0.15
            self.contact = c = int(np.argmin(score))
            delta = self.feet[c, :2] - feet[c, :2]
            dist = np.linalg.norm(delta)
            self.clipped = bool(dist > 2 * dt)
            self.xy += delta * (2 * dt / dist if self.clipped else 1.)

            # A common upward displacement releases the vertical constraint.
            # Freeze the takeoff datum through the apex and short descent.
            if self.flight_start is None and self.takeoff(witness4, root_z, arrival_s):
                self.flight_start = self.stamp
                self.takeoff_z = prev_z.copy()
            if self.flight_start is not None:
                self.lift = float(scale * (z - self.takeoff_z).min())
                if self.lift <= 0 or arrival_s - self.flight_start > .55 or dt > .12:
                    self.flight_start = None
                    self.lift = 0.
        self.feet = feet
        self.witness = witness4.copy()
        self.root_z = root_z
        self.stamp = arrival_s
        return p + [*self.xy, self.lift - feet[:, 2].min()]


def _fade_to_stand(packet, weight):
    if packet is None:
        return STAND_P14.copy(), STAND_RB14.copy()
    if weight >= 1:
        return packet
    p, R = packet
    H = _yaw(R[0])
    neutral_p = STAND_P14 @ H.T + [*p[0, :2], 0.]
    neutral_R = H @ STAND_RB14
    if weight <= 0:
        return neutral_p, neutral_R
    turn = rotvec_np(neutral_R.transpose(0, 2, 1) @ R)
    out_R = neutral_R @ rotmat_np(weight * turn)
    lift = weight * sole_points(p, R)[:, 2].min()
    return _project(neutral_p + weight * (p - neutral_p), out_R, lift), out_R


_W = 34.
_ARM = Q1_LEN[9] + Q1_LEN[10]
_REACH = min(.98 * _ARM, _ARM - .003)
_MIN_REACH = abs(Q1_LEN[9] - Q1_LEN[10]) + .003
_TILT = np.deg2rad(52.)
_SOFT = np.deg2rad(3.)
def parse_packet(mode, row):
    """Keep the actual OpenXR globals. Never rebuild a PICO wrist by FK."""
    if mode != "pico":
        raise ValueError("Expected a PICO frame")
    b = _tracker(row)
    C = C_OPENXR
    p = b[:, :3] @ C.T
    R = C @ quat_xyzw_to_mat64(b[:, 3:]) @ C.T
    return p, R, p[FEET]


def _soft_tilt(R):
    """Saturate only excess inclination, preserving the tilt axis and twist."""
    if R[2, 2] >= np.cos(_TILT):
        return R
    axis = np.cross(_UP, R[:, 2])
    sine = np.linalg.norm(axis)
    if sine < 1e-10:
        axis = R[:, 0]
    else:
        axis /= sine
    excess = np.arctan2(sine, R[2, 2]) - _TILT
    delta = _SOFT * np.tanh(excess / _SOFT) - excess
    return rotmat_np(delta * axis) @ R


def _reach(length):
    """C1 shoulder-wrist distance with room for both flexion and extension."""
    band = .008
    lo, hi = _MIN_REACH + band, _REACH - band
    mid = np.clip(length, lo, hi)
    return mid + band * np.tanh((length - mid) / band)


def _perp(v, axis):
    return v - (v @ axis) * axis


def _unit(v):
    return v / np.linalg.norm(v)


def _plane(axis, hint, chest, side, previous, dt):
    """Regularize the projected elbow pole near collinearity, limit axial spin."""
    fallback = _perp(chest @ [-.45, side * .65, -1.], axis)
    if np.linalg.norm(fallback) < 1e-5:
        fallback = _perp(chest[:, 0], axis)
    fallback = _unit(fallback)
    pole = _perp(hint, axis)
    # The elbow is inferred. Reduce its leverage as its projection vanishes.
    pole += .04 * fallback
    pole = _unit(pole) if np.linalg.norm(pole) > 1e-6 else fallback
    if previous is None or dt > .24:
        return pole
    prior = _perp(previous, axis)
    if np.linalg.norm(prior) < 1e-5:
        return pole
    prior = _unit(prior)
    across = np.cross(axis, prior)
    delta = np.arctan2(across @ pole, prior @ pole)
    angle = np.clip(delta, -8. * dt, 8. * dt)
    return np.cos(angle) * prior + np.sin(angle) * across


def _canonical(link, direction, normal):
    """Map the actual Q1 T-pose chord (including its X offset) and hinge axis."""
    d = _unit(direction)
    n = _unit(_perp(normal, d))
    rest = _SEG[link] / Q1_LEN[link]
    return np.stack((d, np.cross(n, d), n), axis=1) @ np.stack((rest, np.cross(_UP, rest), _UP))


def _arm(q, rb, j, side, wrist, hint, previous, dt):
    """Analytic intersection of two spheres in the controller's bend plane."""
    d = wrist - q[j]
    length = np.linalg.norm(d)
    axis = d / length if length > 1e-8 else -rb[7, :, 2]
    pole = _plane(axis, hint - q[j], rb[7], side, previous, dt)
    reach = _reach(length)
    a, b = Q1_LEN[j+1:j+3]
    along = (a*a - b*b + reach*reach) / (2 * reach)
    radius = np.sqrt(max(0., a*a - along*along))
    q[j+1] = q[j] + along * axis + radius * pole
    q[j+2] = q[j] + reach * axis
    normal = side * np.cross(axis, pole)
    for k in (j, j+1):
        rb[k] = _canonical(k+1, q[k+1] - q[k], normal)
    return pole


_LEG4 = [1, 4, 2, 5]  # SMPL left thigh/shin, right thigh/shin


class PicoMapper:
    """One standing calibration. Only accepted packets commit elbow history."""

    def __init__(self, p, R, pico_neck_hmd="auto"):
        self.A = _yaw(R[0]).T
        self.waist_offset = R[0].T @ _yaw(R[0])
        self.spine_offset = R[9].T @ _yaw(R[9])
        raw_leg_off = R[_LEG4].transpose(0, 2, 1) @ _yaw(R[_LEG4])
        rv = rotvec_np(raw_leg_off)
        limit = math.radians(22.0)
        clipped_rv = rv * (limit / np.maximum(limit, np.linalg.norm(rv, axis=1, keepdims=True)))
        self.leg_offset = rotmat_np(clipped_rv)
        self.head_dz = float(p[15, 2] - p[0, 2])
        self.head_tilt = float(np.degrees(np.arccos(np.clip(R[15, 2, 2], -1., 1.))))
        detect = self.head_tilt > 25. or self.head_dz < .53
        self.neck_hmd = detect if pico_neck_hmd == "auto" else pico_neck_hmd == "always"
        self.ankle_offset = R[[7, 8]].transpose(0, 2, 1) @ _yaw(R[[7, 8]])
        J = smpl_rest_robot()
        self.leg_parents = np.array([[0, 0], [1, 2], [4, 5]])
        self.leg_offsets = J[np.array([[1, 2], [4, 5], [7, 8]])] - J[self.leg_parents]
        # The two PICO humeri have fixed lengths even as the controller-to-
        # elbow distances stretch. Use their mean to size a neutral SMPL arm.
        upper = np.linalg.norm(J[[18, 19]] - J[[16, 17]], axis=1).mean()
        lower = np.linalg.norm(J[[20, 21]] - J[[18, 19]], axis=1).mean()
        measured = np.linalg.norm(p[[18, 19]] - p[[16, 17]], axis=1).mean()
        factor = measured / upper if .75 * upper <= measured <= 1.25 * upper else 1.
        self.human_arm = (upper + lower) * factor
        self.arm_scale = _ARM / self.human_arm
        self.previous = (None, None)
        self.last = None
        self.stance = self.extension(R).mean()
        if self.stance < .60:
            raise ValueError("Expected upright SMPL legs at calibration")
        self.scale = .3785 / self.stance

    def extension(self, R):
        """Rigid SMPL hip, knee and ankle displacements along world Z."""
        R_cal_legs = np.einsum("nij,njk->nik", R[_LEG4], self.leg_offset)
        waist_z = (R[0] @ self.waist_offset)[2]
        # Match leg_offsets rows (waist, thigh, shin), columns (left, right).
        parent_z = np.stack(([waist_z, waist_z], R_cal_legs[::2, 2], R_cal_legs[1::2, 2]))
        return -(parent_z * self.leg_offsets).sum(axis=(0, 2))

    def orientations(self, R):
        rb = self.A @ R[SMPL14]
        rb[0] = _soft_tilt(self.A @ (R[0] @ self.waist_offset))
        rb[[1, 2, 4, 5]] = rb[[1, 2, 4, 5]] @ self.leg_offset
        rb[[3, 6]] = rb[[3, 6]] @ self.ankle_offset
        if self.neck_hmd:
            spine = self.A @ (R[9] @ self.spine_offset)
            delta = rotvec_np(rb[0].T @ spine)
            delta = delta * np.array([0.15, 0.15, 0.65])
            rb[7] = rb[0] @ rotmat_np(delta)
        return rb

    def map(self, p, R, elapsed_s=0., *, rb=None):
        q = np.zeros((14, 3))
        if rb is None:
            rb = self.orientations(R)
        # SMPL rest chords aligned to Q1 T-pose, as in YQ-47 rigid leg FK.
        for j in range(1, 7):
            parent = PARENT14[j]
            q[j] = q[parent] + rb[parent] @ _SEG[j]
        q[7] = rb[0] @ _SEG[7]
        poles = []
        dt = 0. if self.last is None else elapsed_s - self.last
        for k, (j, side) in enumerate(((8, 1), (11, -1))):
            q[j] = q[7] + rb[7] @ _SEG[j]
            # Express the clean shoulder in human metres. This compensates
            # for Q1's proportionally taller torso before scaling the reach.
            shoulder = p[0] + self.A.T @ q[j] / self.arm_scale
            wrist = q[j] + self.arm_scale * (self.A @ (p[20+k] - shoulder))
            hint = q[j] + self.arm_scale * (self.A @ (p[18+k] - shoulder))
            if self.neck_hmd:
                # A common shift of the tracked arm cancels in the segment directions.
                upper = self.A @ (p[18+k] - p[16+k])
                forearm = self.A @ (p[20+k] - p[18+k])
                if np.linalg.norm(upper) > 1e-8 and np.linalg.norm(forearm) > 1e-8:
                    hint_dir = q[j] + Q1_LEN[j+1] * _unit(upper)
                    wrist_dir = hint_dir + Q1_LEN[j+2] * _unit(forearm)
                    wrist = 0.5 * wrist + 0.5 * wrist_dir
                    hint = 0.5 * hint + 0.5 * hint_dir
            poles.append(_arm(q, rb, j, side, wrist, hint, self.previous[k], dt))
            # rb[j+2] is the controller's global attitude in opening axes.
        self.previous, self.last = poles, elapsed_s
        return q, rb


def _rigid(packet):
    """Restore chest and arm FK after filtering or a stale fade."""
    p, R = packet
    p = p.copy()
    for j in range(7, 14):
        parent = PARENT14[j]
        p[j] = p[parent] + R[parent] @ _SEG[j]
    return p, R


class _PicoStream:
    """Opening pose calibration, no-slip odometry and 50 Hz causal filter."""

    def __init__(self, mode, data=None, *, clip=None, pico_neck_hmd="auto"):
        if mode != "pico" or clip is not None:
            raise ValueError("The deployment bundle accepts only PICO streams")
        if pico_neck_hmd not in ("auto", "always", "never"):
            raise ValueError("pico_neck_hmd must be auto, always or never")
        self.pico_neck_hmd = pico_neck_hmd
        if data is None:
            data = ((), ())


        self.times, self.rows = data
        if (len(self.times) != len(self.rows) or not np.isfinite(self.times).all()
                or np.any(np.diff(self.times) < 0)):
            raise ValueError("Expected ordered arrivals and one row per timestamp")
        self.mode = mode
        self.pico = mode == "pico"
        self.cal = self.scale = self.last_hw = self.candidate = None
        self.human = self.packet = self.raw = None
        self.tracker = CausalKinematicGlobalTracker()
        self.idx = self.rejected = self.duplicates = self.accepted = self.status = 0
        self.rejection_reasons = Counter()
        self.stamp = -1.
        self.time = self.window_time = -np.inf
        self.x = self.q = None
        self.w = _W
        self.decay = np.exp(-self.w * .02)

    def _reject(self, status):
        self.status = status
        self.rejected += 1
        reason = {1: "time", 2: "invalid_geometry", 3: "pelvis_tilt", 4: "opening",
                  5: "malformed", 6: "jump", 7: "unsupported"}[status]
        self.rejection_reasons[reason] += 1
        return self.packet, self.stamp


    def push_decoded(self, p, R, witness4, arrival_s):
        if not np.isfinite(arrival_s) or arrival_s <= self.stamp:
            return self._reject(1)
        if (p.shape != (24, 3) or R.shape != (24, 3, 3) or witness4.shape != (4, 3)
                or not all(np.isfinite(x).all() for x in (p, R, witness4))):
            return self._reject(2)
        if self.human is None:
            ankles = p[[7, 8], 2]
            forward = (p[10] - p[7]) + (p[11] - p[8])
            if (p[0, 2] - ankles.mean() < .60 or np.ptp(ankles) > .08
                    or R[0, 2, 2] < .7 or np.cross(p[1] - p[2], _UP) @ forward <= 0):
                return self._reject(4)
            try:
                self.cal = PicoMapper(p, R, self.pico_neck_hmd)
            except ValueError:
                return self._reject(4)
            self.calibrated_at = arrival_s
            self.scale = self.cal.scale
        # Test support on the rigid leg estimate, keeping the four independent
        # raw ankle/toe observations as odometry witnesses.
        rigid = p.copy()
        rigid[[7, 8], 2] = p[0, 2] - self.cal.extension(R)
        rb = self.cal.orientations(R)
        if self.tracker.unsupported(rigid, rb, witness4, arrival_s, self.cal.stance):
            return self._reject(7)
        if (self.human is not None and np.linalg.norm(p[0] - self.human[0][0]) > .35 and
                (self.candidate is None or np.linalg.norm(p[0] - self.candidate) > .35)):
            self.candidate = p[0].copy()
            return self._reject(6)
        self.candidate = None
        mapped, rb = self.cal.map(p, R, arrival_s - self.calibrated_at, rb=rb)
        grounded = self.tracker.update(mapped, rb, witness4, p[0, 2], arrival_s, self.scale)
        self.packet = grounded, rb
        self.human = p.copy(), R.copy()
        self.accepted += 1
        self.status = 0
        self.stamp = arrival_s
        return self.packet, self.stamp


    def sample(self, now):
        """Advance the exact 20 ms critically damped response, keeping unit bones."""
        if not np.isfinite(now) or now < self.time or self.stamp > now:
            raise ValueError("Clock reversal or packet pushed before its arrival")
        if now == self.time:
            return self.raw, self.stamp
        self.time = now
        while self.idx < len(self.times) and self.times[self.idx] <= now:
            self.push(self.rows[self.idx], float(self.times[self.idx]))
            self.idx += 1
        if self.packet is None:
            return None, self.stamp
        p, R = self.packet
        q = mat_to_quat_xyzw64(R)
        if self.q is not None:
            q[(q * self.q).sum(-1) < 0] *= -1
        self.q = q
        x = np.concatenate((p.ravel(), q.ravel(), [self.tracker.lift]))
        if self.x is None:
            self.v = np.zeros_like(x)
        else:
            d = self.x - x
            b = (self.v + self.w * d) * .02
            x += self.decay * (d + b)
            self.v = self.decay * (self.v - self.w * b)
        self.x = x
        out_R = quat_xyzw_to_mat64(x[42:-1].reshape(14, 4))
        self.raw = _rigid((_project(x[:42].reshape(14, 3), out_R, x[-1]), out_R))
        return self.raw, self.stamp

    def trust(self, now):
        if self.packet is None:
            return 0.
        start, stop = (.240, .650) if self.pico else (.080, .400)
        return float(np.clip((stop - (now - self.stamp)) / (stop - start), 0., 1.))


def _blend_pose14(
    a: tuple[np.ndarray, np.ndarray],
    b: tuple[np.ndarray, np.ndarray],
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    u = float(np.clip(alpha, 0.0, 1.0))
    pa, Ra = a
    pb, Rb = b
    p_out = pa + u * (pb - pa)
    rotvec = rotvec_np(Ra.transpose(0, 2, 1) @ Rb)
    R_out = Ra @ rotmat_np(u * rotvec)
    return p_out, R_out


def _validate_so3_batch(R: np.ndarray) -> bool:
    if not isinstance(R, np.ndarray) or R.shape != (24, 3, 3) or not np.isfinite(R).all():
        return False
    gram = np.matmul(R.transpose(0, 2, 1), R) - np.eye(3, dtype=np.float64)[None]
    if float(np.max(np.abs(gram))) > 2.5e-2:
        return False
    dets = np.linalg.det(R)
    return bool(np.all(np.isfinite(dets)) and np.all(dets >= 0.95) and np.all(dets <= 1.05))


_MAX_SAFE_PACKET_INT = 1 << 62
_SEQ_KEYS = ("seq", "sequence", "frame_id")
_NS_KEYS = ("source_ns", "timestamp_ns", "hw_source_ns")


def _safe_nonneg_int(val: object, field_name: str) -> int:
    """Validate bounded non-negative integer field without calling `np.isfinite` on huge ints (`R4 #8a`)."""
    if isinstance(val, bool):
        raise ValueError(f"Boolean not allowed for {field_name}")
    if isinstance(val, (int, np.integer)):
        iv = int(val)
    elif isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv) or not fv.is_integer():
            raise ValueError(f"Non-integer or non-finite float for {field_name}: {val}")
        iv = int(fv)
    else:
        raise ValueError(f"Invalid type for {field_name}: {type(val).__name__}")
    if iv < 0 or iv > _MAX_SAFE_PACKET_INT:
        raise ValueError(f"Out-of-range integer for {field_name}: {iv}")
    return iv


def _extract_session_id(row: object) -> str | int | None:
    if not isinstance(row, dict):
        return None
    found: str | int | None = None
    if "session_id" in row and row["session_id"] is not None:
        s_top = row["session_id"]
        if isinstance(s_top, bool) or not isinstance(s_top, (str, int)):
            raise ValueError("Invalid session_id type")
        found = s_top
    for sub_name in ("sample", "fgp"):
        if sub_name in row and row[sub_name] is not None:
            sub = row[sub_name]
            if not isinstance(sub, dict):
                raise ValueError(f"Nested {sub_name} must be a dict")
            if "session_id" in sub and sub["session_id"] is not None:
                s_sub = sub["session_id"]
                if isinstance(s_sub, bool) or not isinstance(s_sub, (str, int)):
                    raise ValueError(f"Invalid {sub_name}.session_id type")
                if found is not None and found != s_sub:
                    raise ValueError("Conflicting top-level and nested session_id")
                found = s_sub
    return found


def _extract_canonical_packet_identity(
    mode: str, row: object
) -> tuple[tuple[str, int] | None, int | None, int | None]:
    """Validate ALL sequence/timestamp fields in `row` and return `(canonical_id, hw_ns, seq_num)` (`R4 #8`)."""
    if not isinstance(row, dict):
        raise ValueError("Packet row must be a dict")

    top_seq: int | None = None
    top_ns: int | None = None
    for k in _SEQ_KEYS:
        if k in row and row[k] is not None:
            v = _safe_nonneg_int(row[k], k)
            if top_seq is None:
                top_seq = v
    for k in _NS_KEYS:
        if k in row and row[k] is not None:
            v = _safe_nonneg_int(row[k], k)
            if k == "source_ns" or top_ns is None:
                top_ns = v

    nested_seq: int | None = None
    nested_ns: int | None = None
    for sub_name in ("sample", "fgp"):
        if sub_name in row and row[sub_name] is not None:
            sub = row[sub_name]
            if not isinstance(sub, dict):
                raise ValueError(f"Nested {sub_name} must be a dict")
            for k in _SEQ_KEYS:
                if k in sub and sub[k] is not None:
                    v = _safe_nonneg_int(sub[k], f"{sub_name}.{k}")
                    if nested_seq is None:
                        nested_seq = v
            for k in ("source_ns", "timestamp_ns"):
                if k in sub and sub[k] is not None:
                    v = _safe_nonneg_int(sub[k], f"{sub_name}.{k}")
                    if nested_ns is None:
                        nested_ns = v

    if mode == "pico":
        if "source_ns" not in row or row["source_ns"] is None:
            raise ValueError("PICO packet missing source_ns")
        hw = _safe_nonneg_int(row["source_ns"], "source_ns")
        return ("pico_ns", hw), hw, None

    seq_val = nested_seq if nested_seq is not None else top_seq
    ns_val = nested_ns if nested_ns is not None else top_ns
    if seq_val is not None:
        return ("seq", seq_val), ns_val, seq_val
    if ns_val is not None:
        return ("ns", ns_val), ns_val, None
    return None, None, None


def _pose_only_digest(p: np.ndarray, R: np.ndarray) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    h.update(np.round(p, 6).astype(np.float32).tobytes())
    h.update(np.round(R, 5).astype(np.float32).tobytes())
    return h.digest()


@dataclass
class FeasibleWindow11:
    """Stacked 11-frame `[t-1, t, ..., t+9]` feasible Q1 reference window."""

    q: np.ndarray            # (11, 22) FP32
    p: np.ndarray            # (11, 3) FP32
    R: np.ndarray            # (11, 3, 3) FP32
    body_p14: np.ndarray     # (11, 14, 3) FP32
    body_R14: np.ndarray     # (11, 14, 3, 3) FP32
    contact: np.ndarray      # (11, 2) FP32
    age_s: np.ndarray        # (11,) FP32
    trust: np.ndarray        # (11,) FP32
    frames: tuple[ProjectedPoseQ1, ...]
    session_epoch: int


class FeasibleFIFO11:
    """Oldest-first 11-frame FIFO (`[t-1, t..t+9]`) initialized cleanly on first push."""

    def __init__(self) -> None:
        self._buf: deque[ProjectedPoseQ1] = deque(maxlen=REF_WINDOW_FRAMES)

    def clear(self) -> None:
        self._buf.clear()

    def push(self, pose: ProjectedPoseQ1, *, session_epoch: int = 0) -> FeasibleWindow11:
        if not self._buf:
            for _ in range(REF_WINDOW_FRAMES):
                self._buf.append(pose)
        else:
            self._buf.append(pose)
        frames = tuple(self._buf)
        return FeasibleWindow11(
            q=np.stack([f.q for f in frames], axis=0),
            p=np.stack([f.p for f in frames], axis=0),
            R=np.stack([f.R for f in frames], axis=0),
            body_p14=np.stack([f.body_p14 for f in frames], axis=0),
            body_R14=np.stack([f.body_R14 for f in frames], axis=0),
            contact=np.stack([f.contact for f in frames], axis=0),
            age_s=np.array([f.age_s for f in frames], dtype=np.float32),
            trust=np.array([f.trust for f in frames], dtype=np.float32),
            frames=frames,
            session_epoch=int(session_epoch),
        )


class PicoFeasibleSource(_PicoStream):
    """Causal 50 Hz SMPL-24 -> Feasible Q1 `FeasibleWindow11` frontend."""

    def __init__(
        self,
        mode: str = "pico",
        data=None,
        *,
        clip: str | None = None,
        pico_neck_hmd: str = "auto",
        flat_foot_mode: bool = False,
        ik_iters: int = 3,
    ) -> None:
        super().__init__(mode, data=data, clip=clip, pico_neck_hmd=pico_neck_hmd)
        self.projector = Q1FeasibleProjector(n_iters=ik_iters)
        self.fifo11 = FeasibleFIFO11()
        self.flat_foot_mode = bool(flat_foot_mode)
        self.session_id = None
        self.session_epoch = 0
        self.clock_resets = 0
        self.state_name = "CALIBRATING"
        self.smooth_trust = 0.0
        self.foot_weight = 1.0
        self.unplanted_ticks = 0
        self.recovery_anchor: tuple[tuple[np.ndarray, np.ndarray], int] | None = None
        self.tick_count = 0
        self.sample_seq = 0
        self.last_emitted_14: tuple[np.ndarray, np.ndarray] | None = None
        self.last_pose: ProjectedPoseQ1 = STAND_POSE_Q1
        self.hold_xy: np.ndarray = np.zeros(2, dtype=np.float64)
        self._window11: FeasibleWindow11 | None = None
        self._seen_digests: deque[bytes] = deque(maxlen=128)
        self._seen_packet_ids: deque[tuple[object, tuple[str, int]]] = deque(maxlen=2048)
        self._retired_sessions: set[object] = set()
        self.last_seq: int | None = None
        self._last_accepted_arr: float | None = None
        self._hw_to_host_offset: float | None = None
        self._offset_last_arr: float = 0.0
        self._fwd_hw_candidate: tuple[int, float] | None = None
        self._rollback_quarantine: list[tuple[int, object, float, tuple[str, int] | None]] = []
        self._session_se2: tuple[np.ndarray, np.ndarray] | None = None
        self._pending_session_anchor_pose: ProjectedPoseQ1 | None = None
        self._last_committed_delivered_pose: ProjectedPoseQ1 | None = None
        self._future_arrival_queue: list[tuple[float, int, str, tuple[object, ...]]] = []
        self._future_queue_seq: int = 0
        self._inside_sample: bool = False
        self._dirty_at_current_time: bool = False
        self._pre_tick_full_stream_snap: dict[str, object] | None = None
        self._post_commit_arrivals_at_window_time: list[tuple[str, float, tuple[object, ...]]] = []
        self._replaying_same_time: bool = False
        self._consumed_window_time: float = -np.inf
        self._consumed_window11: FeasibleWindow11 | None = None
        self._consumed_stamp: float = -1.0
        self._prestart_log: list[tuple[float, int, str, tuple[object, ...]]] = []
        self._initial_clean_state: dict[str, object] | None = None

    def mark_consumed(self, now: float) -> None:
        """Freeze the reference frame consumed by the actor at `now` so post-inference observer reads cannot rewrite it (`R8 4.D`)."""
        t_c = float(now)
        if math.isfinite(self.window_time) and abs(t_c - float(self.window_time)) <= 1e-12 and self._window11 is not None:
            self._consumed_window_time = float(self.window_time)
            self._consumed_window11 = self._window11
            self._consumed_stamp = float(self.stamp)

    def _apply_session_se2_14(
        self, pose14: tuple[np.ndarray, np.ndarray] | None
    ) -> tuple[np.ndarray, np.ndarray] | None:
        if pose14 is None or self._session_se2 is None:
            return pose14
        R_se2, t_se2 = self._session_se2
        p_in, R_in = pose14
        p_out = np.asarray(p_in, dtype=np.float64) @ R_se2.T
        p_out[:, :2] += t_se2[None, :]
        R_out = np.einsum("ij,bjk->bik", R_se2, np.asarray(R_in, dtype=np.float64))
        return p_out, R_out

    def _snapshot_stream_state(self) -> dict[str, object]:
        return {
            "session_id": self.session_id,
            "session_epoch": self.session_epoch,
            "clock_resets": self.clock_resets,
            "cal": copy.deepcopy(self.cal),
            "calibrated_at": getattr(self, "calibrated_at", None),
            "scale": self.scale,
            "last_hw": self.last_hw,
            "last_seq": self.last_seq,
            "_last_accepted_arr": self._last_accepted_arr,
            "_hw_to_host_offset": self._hw_to_host_offset,
            "_offset_last_arr": self._offset_last_arr,
            "_fwd_hw_candidate": self._fwd_hw_candidate,
            "candidate": None if self.candidate is None else self.candidate.copy(),
            "human": None if self.human is None else (self.human[0].copy(), self.human[1].copy()),
            "packet": None if self.packet is None else (self.packet[0].copy(), self.packet[1].copy()),
            "raw": None if self.raw is None else (self.raw[0].copy(), self.raw[1].copy()),
            "tracker": copy.deepcopy(self.tracker),
            "stamp": self.stamp,
            "time": self.time,
            "window_time": self.window_time,
            "x": None if self.x is None else self.x.copy(),
            "v": None if getattr(self, "v", None) is None else self.v.copy(),
            "q": None if self.q is None else self.q.copy(),
            "fifo11": copy.deepcopy(self.fifo11),
            "projector": copy.deepcopy(self.projector),
            "smooth_trust": self.smooth_trust,
            "foot_weight": self.foot_weight,
            "support_weight": float(getattr(self, "support_weight", self.foot_weight)),
            "unplanted_ticks": self.unplanted_ticks,
            "state_name": self.state_name,
            "recovery_anchor": copy.deepcopy(self.recovery_anchor),
            "hold_xy": self.hold_xy.copy(),
            "last_pose": copy.deepcopy(self.last_pose),
            "last_emitted_14": copy.deepcopy(self.last_emitted_14),
            "last_cmd14": copy.deepcopy(getattr(self, "last_cmd14", None)),
            "command": copy.deepcopy(getattr(self, "command", None)),
            "_window": copy.deepcopy(getattr(self, "_window", None)),
            "_window11": self._window11,
            "_seen_digests": deque(self._seen_digests, maxlen=128),
            "_seen_packet_ids": deque(self._seen_packet_ids, maxlen=2048),
            "_retired_sessions": set(self._retired_sessions),
            "_rollback_quarantine": copy.deepcopy(self._rollback_quarantine),
            "_session_se2": copy.deepcopy(self._session_se2),
            "_pending_session_anchor_pose": copy.deepcopy(self._pending_session_anchor_pose),
            "_last_committed_delivered_pose": copy.deepcopy(self._last_committed_delivered_pose),
            "_future_arrival_queue": copy.deepcopy(self._future_arrival_queue),
            "_future_queue_seq": int(self._future_queue_seq),
            "_dirty_at_current_time": self._dirty_at_current_time,
            "_consumed_window_time": float(self._consumed_window_time),
            "_consumed_window11": self._consumed_window11,
            "_consumed_stamp": float(self._consumed_stamp),
            "accepted": int(self.accepted),
            "duplicates": int(self.duplicates),
            "rejected": int(getattr(self, "rejected", 0)),
            "rejection_reasons": copy.deepcopy(getattr(self, "rejection_reasons", None)),
            "status": int(getattr(self, "status", 0)),
            "tick_count": int(self.tick_count),
            "sample_seq": int(self.sample_seq),
            "idx": int(getattr(self, "idx", 0)),
        }

    def _restore_stream_state(self, snap: dict[str, object]) -> None:
        for k, val in snap.items():
            if k == "rejection_reasons" and val is None:
                continue
            setattr(self, k, val)

    def _perform_clean_session_switch(self, new_session_id=None, *, switch_arr_s: float | None = None) -> None:
        """Reset per-session calibration/clocks while preserving host commit clock & actual delivered pose (`R5–R7 D`)."""
        prev_delivered: ProjectedPoseQ1 | None = None
        if self._pending_session_anchor_pose is not None:
            prev_delivered = self._pending_session_anchor_pose
        elif self._last_committed_delivered_pose is not None:
            prev_delivered = self._last_committed_delivered_pose
        elif self._window11 is not None and len(self._window11.frames) > 1:
            prev_delivered = self._window11.frames[1]

        hot_reconnect = bool(
            switch_arr_s is not None
            and self._last_accepted_arr is not None
            and 0.0 <= (float(switch_arr_s) - float(self._last_accepted_arr)) <= (0.240 if self.pico else 0.080)
        )
        preserved_trust = float(self.smooth_trust) if hot_reconnect else 0.0

        self.session_id = new_session_id
        self.session_epoch += 1
        self.clock_resets += 1
        self.cal = None
        self.scale = None
        self.last_hw = None
        self.last_seq = None
        self._hw_to_host_offset = None
        self._offset_last_arr = 0.0
        self._fwd_hw_candidate = None
        self.candidate = None
        self.human = None
        self.packet = None
        self.raw = None
        self.tracker = CausalKinematicGlobalTracker()
        self.stamp = -1.0
        self.time = -np.inf
        if (
            math.isfinite(self._consumed_window_time)
            and math.isfinite(self.window_time)
            and abs(float(self.window_time) - float(self._consumed_window_time)) <= 1e-12
            and self._consumed_window11 is not None
        ):
            self._window11 = self._consumed_window11
        else:
            self._window11 = None
        self.x = None
        self.q = None
        self.fifo11.clear()
        self.projector.reset_for_session_switch()
        if prev_delivered is not None:
            self.projector.p_cur = prev_delivered.p.astype(np.float64).copy()
            self.projector.R_cur = prev_delivered.R.astype(np.float64).copy()
            self.projector.q_cur = prev_delivered.q.astype(np.float64).copy()
            self.projector.prev_emit = (
                self.projector.p_cur.copy(),
                self.projector.R_cur.copy(),
                self.projector.q_cur.copy(),
            )
            self.hold_xy = prev_delivered.p[:2].astype(np.float64).copy()
        self._pending_session_anchor_pose = prev_delivered
        self._session_se2 = None
        self.smooth_trust = preserved_trust
        self.foot_weight = 1.0
        self.unplanted_ticks = 0
        self.state_name = "CALIBRATING"
        self._rollback_quarantine.clear()
        self._seen_digests.clear()
        if (
            not self._inside_sample
            and math.isfinite(self.window_time)
            and switch_arr_s is not None
            and float(switch_arr_s) <= float(self.window_time) + 1e-12
        ):
            self._dirty_at_current_time = True
        if prev_delivered is not None:
            self.recovery_anchor = (
                (prev_delivered.body_p14.astype(np.float64).copy(), prev_delivered.body_R14.astype(np.float64).copy()),
                self.tick_count,
            )
        else:
            self.recovery_anchor = None

    def _commit_session_se2_from_unblended_first_packet(self) -> None:
        """Align new session's freshly calibrated mapper frame into the previous delivered pose's common SE(2) frame (`R5 D`)."""
        anc = self._pending_session_anchor_pose
        if anc is None or self.packet is None:
            return
        g0, Rb0 = self.packet
        H_anc = yaw_mat64(anc.R.astype(np.float64))
        H_new0 = yaw_mat64(np.asarray(Rb0[0], dtype=np.float64))
        R_se2 = H_anc @ H_new0.T
        t_se2 = anc.p[:2].astype(np.float64) - (R_se2[:2, :2] @ np.asarray(g0[0, :2], dtype=np.float64))
        self._session_se2 = (R_se2, t_se2)

    def _update_pico_acquisition_stamp(self, hw: int, arr: float, prev_stamp: float) -> None:
        """Asymmetric minimum-latency envelope mapper: tracks <=500 ppm crystal drift without masking Wi-Fi backlog (`R5 D`)."""
        hw_s = float(hw) * 1e-9
        if self._hw_to_host_offset is None:
            self._hw_to_host_offset = arr - hw_s
            self._offset_last_arr = arr
        else:
            dt_arr = max(0.0, arr - self._offset_last_arr)
            target_off = arr - hw_s
            if target_off < self._hw_to_host_offset:
                # Lower queueing delay than previous baseline -> tighten causal lower-bound offset immediately
                self._hw_to_host_offset = target_off
            else:
                # Delayed arrival -> cap upward offset drift to crystal skew (500 ppm) so backlog ages out trust!
                self._hw_to_host_offset += min(target_off - self._hw_to_host_offset, 5e-4 * dt_arr)
            self._offset_last_arr = arr
        acq_s = min(arr, hw_s + self._hw_to_host_offset)
        if prev_stamp >= 0.0:
            acq_s = max(float(prev_stamp), acq_s)
        self.stamp = float(acq_s)

    def _reconcile_prestart_future_arrivals(self, first_now: float) -> None:
        if math.isfinite(self.window_time) or not self._prestart_log:
            return
        has_future = any(item[0] > first_now + 1e-12 for item in self._prestart_log)
        entries = list(self._prestart_log)
        init_snap = self._initial_clean_state
        self._prestart_log.clear()
        self._initial_clean_state = None
        if not has_future or init_snap is None:
            return
        self._restore_stream_state(copy.deepcopy(init_snap))
        for arr_i, seq_i, kind_i, payload_i in entries:
            if arr_i <= first_now + 1e-12:
                if kind_i == "raw":
                    self._ingest_raw_packet(payload_i[0], arr_i)
                else:
                    self._ingest_decoded_packet(payload_i[0], payload_i[1], payload_i[2], arr_i)
            else:
                self._future_arrival_queue.append((arr_i, seq_i, kind_i, payload_i))

    def _drain_future_arrivals(self, up_to_now: float) -> None:
        if not math.isfinite(self.window_time) and self._prestart_log:
            self._reconcile_prestart_future_arrivals(up_to_now)
        if not self._future_arrival_queue:
            return
        self._future_arrival_queue.sort(key=lambda item: (item[0], item[1]))
        while self._future_arrival_queue and self._future_arrival_queue[0][0] <= up_to_now + 1e-12:
            arr_q, _, kind_q, payload_q = self._future_arrival_queue.pop(0)
            if kind_q == "raw":
                self._ingest_raw_packet(payload_q[0], arr_q)
            else:
                self._ingest_decoded_packet(payload_q[0], payload_q[1], payload_q[2], arr_q)

    def push(self, row, arrival_s: float):
        """Queue future arrivals (`arr > window_time`) causally, or validate & ingest at `arr` (`B3`, `R4 #8`, `R5 D`, `R6 D`)."""
        if (
            isinstance(arrival_s, bool)
            or not isinstance(arrival_s, (int, float, np.integer, np.floating))
            or not math.isfinite(float(arrival_s))
        ):
            return self._reject(1)
        arr = float(arrival_s)
        if not self._inside_sample:
            if not self._replaying_same_time and math.isfinite(self.window_time):
                self._post_commit_arrivals_at_window_time.append(("raw", arr, (copy.deepcopy(row),)))
            if math.isfinite(self.window_time) and arr > self.window_time + 1e-12:
                if self._future_arrival_queue and arr < self._future_arrival_queue[-1][0]:
                    return self._reject(1)
                self._future_queue_seq += 1
                self._future_arrival_queue.append((arr, self._future_queue_seq, "raw", (copy.deepcopy(row),)))
                return self.packet, self.stamp
            if not math.isfinite(self.window_time):
                if self._initial_clean_state is None and not self._prestart_log and self.accepted == 0:
                    self._initial_clean_state = self._snapshot_stream_state()
                self._future_queue_seq += 1
                self._prestart_log.append((arr, self._future_queue_seq, "raw", (copy.deepcopy(row),)))
        return self._ingest_raw_packet(row, arr)

    def _ingest_raw_packet(self, row, arr: float):
        try:
            sess = _extract_session_id(row)
            pkt_id, hw, seq_num = _extract_canonical_packet_identity(self.mode, row)
            p, R, feet = parse_packet(self.mode, row)
        except (AttributeError, ValueError, TypeError, KeyError, IndexError, OverflowError):
            return self._reject(5)

        is_sess_change = sess is not None and self.session_id is not None and sess != self.session_id
        if is_sess_change:
            if sess in self._retired_sessions:
                return self._reject(1)
            if self._last_accepted_arr is not None and arr < self._last_accepted_arr:
                return self._reject(1)
        else:
            eff_sess = sess if sess is not None else self.session_id
            if eff_sess is not None and eff_sess in self._retired_sessions:
                return self._reject(1)

        eff_sess_key = sess if sess is not None else self.session_id

        # Canonical packet-ID duplicate & monotonicity checks BEFORE pose/candidate state updates (`R4 #8b`, `R5 D`)!
        is_rollback_candidate = False
        if not is_sess_change and pkt_id is not None:
            if (eff_sess_key, pkt_id) in self._seen_packet_ids:
                self.duplicates += 1
                self.status = -1
                return self.packet, self.stamp
            if seq_num is not None and self.last_seq is not None and seq_num <= self.last_seq:
                self.duplicates += 1
                self.status = -1
                return self.packet, self.stamp
            if self.pico and hw is not None and self.last_hw is not None:
                if hw == self.last_hw or (0 < self.last_hw - hw <= int(5e9)):
                    self.duplicates += 1
                    self.status = -1
                    return self.packet, self.stamp
                if hw < self.last_hw - int(5e9):
                    is_rollback_candidate = True
                else:
                    self._rollback_quarantine.clear()
            elif not self.pico and hw is not None and self.last_hw is not None and hw <= self.last_hw:
                # Reject frozen/non-increasing hardware timestamps even if an outer sequence counter incremented (`R5 D`)!
                self.duplicates += 1
                self.status = -1
                return self.packet, self.stamp

        if not is_sess_change and self._last_accepted_arr is not None and arr <= self._last_accepted_arr:
            return self._reject(1)

        # Validate geometry, SO(3), and anatomical hip separation BEFORE quarantine or session staging!
        if (
            not isinstance(p, np.ndarray)
            or p.shape != (24, 3)
            or not isinstance(feet, np.ndarray)
            or feet.shape != (4, 3)
            or not np.isfinite(p).all()
            or not np.isfinite(feet).all()
            or float(np.linalg.norm(p[1] - p[2])) < 0.05
            or not _validate_so3_batch(R)
        ):
            if pkt_id is not None:
                self._seen_packet_ids.append((eff_sess_key, pkt_id))
            return self._reject(2)

        if float(R[0, 2, 2]) >= 0.50 and chirality_sign(p) <= 0.0:
            if pkt_id is not None:
                self._seen_packet_ids.append((eff_sess_key, pkt_id))
            return self._reject(4 if self.human is None or is_sess_change or is_rollback_candidate else 2)

        # Fallback pose-only digest ONLY when packet carries no canonical sequence or hardware timestamp ID
        pose_digest: bytes | None = None
        if pkt_id is None and not is_sess_change:
            pose_digest = _pose_only_digest(p, R)
            if pose_digest in self._seen_digests:
                self.duplicates += 1
                self.status = -1
                return self.packet, self.stamp

        # Quarantine unannounced >5 s hardware clock rollbacks until 3 consecutive valid monotone packets arrive
        if is_rollback_candidate and hw is not None:
            if self._rollback_quarantine and (
                hw <= self._rollback_quarantine[-1][0] or arr <= self._rollback_quarantine[-1][2]
            ):
                self._rollback_quarantine.clear()
            self._rollback_quarantine.append((hw, (p.copy(), R.copy(), feet.copy()), arr, pkt_id))
            if pkt_id is not None:
                self._seen_packet_ids.append((eff_sess_key, pkt_id))
            if len(self._rollback_quarantine) < 3:
                self.duplicates += 1
                self.status = -1
                return self.packet, self.stamp
            q_items = list(self._rollback_quarantine)
            snap = self._snapshot_stream_state()
            prev_acc0 = self.accepted
            self._perform_clean_session_switch(sess if sess is not None else self.session_id, switch_arr_s=q_items[0][2])
            out = (self.packet, self.stamp)
            first_q_accepted = True
            for q_hw, (qp, qR, qf), q_arr, q_pid in q_items:
                prev_acc = self.accepted
                prev_st = float(self.stamp)
                out = self._ingest_decoded_packet(qp, qR, qf, q_arr)
                if self.accepted > prev_acc:
                    if first_q_accepted:
                        self._commit_session_se2_from_unblended_first_packet()
                        first_q_accepted = False
                    self.last_hw = q_hw
                    self._last_accepted_arr = q_arr
                    self._update_pico_acquisition_stamp(q_hw, q_arr, prev_st)
                    if q_pid is not None:
                        self._seen_packet_ids.append((self.session_id, q_pid))
            if self.accepted == prev_acc0:
                self._restore_stream_state(snap)
                self._rollback_quarantine.clear()
                return self.packet, self.stamp
            return out

        # Stage forward hardware clock jumps (>250 ms) on PICO: NEVER commit offset until spatial acceptance (`R5 D`)!
        staged_fwd_offset: tuple[float, float] | None = None
        clear_fwd_candidate = False
        if not is_sess_change and self.pico and hw is not None and self.last_hw is not None and self._hw_to_host_offset is not None:
            hw_s = float(hw) * 1e-9
            pred_host = hw_s + self._hw_to_host_offset
            prev_arr = self._last_accepted_arr if self._last_accepted_arr is not None else arr
            if pred_host > arr + 0.25 and (hw - self.last_hw) * 1e-9 > (arr - prev_arr) + 0.25:
                if self._fwd_hw_candidate is None or not (
                    0 < hw - self._fwd_hw_candidate[0] <= int(0.5e9) and arr > self._fwd_hw_candidate[1]
                ):
                    self._fwd_hw_candidate = (hw, arr)
                    if pkt_id is not None:
                        self._seen_packet_ids.append((eff_sess_key, pkt_id))
                    return self._reject(1)
                # Second corroborating forward-clock stamp: stage offset commit strictly until `accepted > prev_accepted`!
                staged_fwd_offset = (arr - hw_s, arr)
                clear_fwd_candidate = True
            else:
                clear_fwd_candidate = True

        # Stage session switch transactionally: commit ONLY if opening calibration & push_decoded succeed!
        snap_switch = self._snapshot_stream_state() if is_sess_change else None
        old_sess = self.session_id
        if is_sess_change:
            self._perform_clean_session_switch(sess, switch_arr_s=arr)

        prev_accepted = self.accepted
        prev_st_before = float(self.stamp)
        out = self._ingest_decoded_packet(p, R, feet, arr)
        if pkt_id is not None:
            self._seen_packet_ids.append((sess if is_sess_change else eff_sess_key, pkt_id))

        if self.accepted > prev_accepted:
            if is_sess_change:
                if old_sess is not None:
                    self._retired_sessions.add(old_sess)
                self._commit_session_se2_from_unblended_first_packet()
            elif sess is not None and self.session_id is None:
                self.session_id = sess
            if clear_fwd_candidate:
                self._fwd_hw_candidate = None
            if staged_fwd_offset is not None:
                self._hw_to_host_offset, self._offset_last_arr = staged_fwd_offset
            self._last_accepted_arr = arr
            if pose_digest is not None:
                self._seen_digests.append(pose_digest)
            if seq_num is not None:
                self.last_seq = seq_num
            if hw is not None:
                self.last_hw = hw
                if self.pico:
                    self._update_pico_acquisition_stamp(hw, arr, prev_st_before)
            out = (self.packet, self.stamp)
            if (not self._inside_sample) and math.isfinite(self.window_time) and arr <= float(self.window_time) + 1e-12:
                self._dirty_at_current_time = True
        else:
            if staged_fwd_offset is not None:
                # Spatial rejection on second forward-clock packet -> discard poisoned clock candidate (`front/probes.py`)!
                self._fwd_hw_candidate = None
            if snap_switch is not None:
                pkt_ids_now = deque(self._seen_packet_ids, maxlen=2048)
                rej_now = int(getattr(self, "rejected", 0))
                dup_now = int(self.duplicates)
                st_now = int(getattr(self, "status", 0))
                self._restore_stream_state(snap_switch)
                self._seen_packet_ids = pkt_ids_now
                self.rejected = rej_now  # type: ignore[attr-defined]
                self.duplicates = dup_now
                self.status = st_now
                out = (self.packet, self.stamp)
        return out

    def _ingest_decoded_packet(self, p, R, witness4, arrival_s: float):
        p_a = np.asarray(p, dtype=np.float64)
        R_a = np.asarray(R, dtype=np.float64)
        w_a = np.asarray(witness4, dtype=np.float64)
        if p_a.shape != (24, 3) or w_a.shape != (4, 3) or not np.isfinite(p_a).all() or not np.isfinite(w_a).all():
            return self._reject(2)
        if not _validate_so3_batch(R_a):
            return self._reject(2)
        prev_acc = self.accepted
        res = super().push_decoded(p_a, R_a, w_a, float(arrival_s))
        if (
            (not self._inside_sample)
            and self.accepted > prev_acc
            and math.isfinite(self.window_time)
            and float(arrival_s) <= float(self.window_time) + 1e-12
        ):
            self._dirty_at_current_time = True
        return res

    def push_decoded(self, p, R, witness4, arrival_s):
        """Guard `push_decoded` directly against zero/non-SO(3) matrices and future-arrival leaks (`B3`, `R5 D`, `R6 D`)."""
        if (
            isinstance(arrival_s, bool)
            or not isinstance(arrival_s, (int, float, np.integer, np.floating))
            or not math.isfinite(float(arrival_s))
        ):
            return self._reject(1)
        arr = float(arrival_s)
        if not self._inside_sample:
            if not self._replaying_same_time and math.isfinite(self.window_time):
                self._post_commit_arrivals_at_window_time.append(
                    ("decoded", arr, (np.array(p, copy=True), np.array(R, copy=True), np.array(witness4, copy=True)))
                )
            if math.isfinite(self.window_time) and arr > self.window_time + 1e-12:
                if self._future_arrival_queue and arr < self._future_arrival_queue[-1][0]:
                    return self._reject(1)
                self._future_queue_seq += 1
                self._future_arrival_queue.append(
                    (arr, self._future_queue_seq, "decoded", (np.array(p, copy=True), np.array(R, copy=True), np.array(witness4, copy=True)))
                )
                return self.packet, self.stamp
            if not math.isfinite(self.window_time):
                if self._initial_clean_state is None and not self._prestart_log and self.accepted == 0:
                    self._initial_clean_state = self._snapshot_stream_state()
                self._future_queue_seq += 1
                self._prestart_log.append(
                    (arr, self._future_queue_seq, "decoded", (np.array(p, copy=True), np.array(R, copy=True), np.array(witness4, copy=True)))
                )
        return self._ingest_decoded_packet(p, R, witness4, arr)

    def trust(self, now: float) -> float:
        return float(self.smooth_trust)

    def raw_trust(self, now: float) -> float:
        return float(super().trust(now))

    def _update_state_machine(self, raw_tr: float, old_tr: float, age_s: float) -> None:
        if self.packet is None:
            self.state_name = "CALIBRATING"
            return
        if raw_tr - old_tr > 0.10 and self.last_emitted_14 is not None and self.recovery_anchor is None:
            self.recovery_anchor = (self.last_emitted_14, self.tick_count)
        if self.recovery_anchor is not None:
            self.state_name = "REACQUIRE"
        elif raw_tr >= 0.999 and age_s <= (0.240 if self.pico else 0.080):
            self.state_name = "TRACKING"
        elif raw_tr > 0.0:
            self.state_name = "SHORT_HOLD"
        else:
            self.state_name = "CONTROLLED_HOLD"

    def sample(self, now: float):
        if not np.isfinite(now) or (math.isfinite(self.window_time) and now < self.window_time):
            raise ValueError("Clock reversal or non-finite sample time")
        self._drain_future_arrivals(float(now))
        self._inside_sample = True
        try:
            return super().sample(now)
        finally:
            self._inside_sample = False

    def window11(self, now: float, *, consume: bool = False) -> tuple[FeasibleWindow11, float]:
        """Idempotent causal 50 Hz filter + constrained Q1 projector returning 11-frame window (`R5–R8 D`)."""
        if not np.isfinite(now) or (math.isfinite(self.window_time) and now < self.window_time):
            raise ValueError("Clock reversal or non-finite window11 time")
        if (
            math.isfinite(self._consumed_window_time)
            and abs(float(now) - float(self._consumed_window_time)) <= 1e-12
            and self._consumed_window11 is not None
        ):
            return self._consumed_window11, self._consumed_stamp
        if now == self.window_time and self._window11 is not None and (not self._dirty_at_current_time):
            if consume:
                self.mark_consumed(now)
            return self._window11, self.stamp

        if now == self.window_time and self._dirty_at_current_time and self._pre_tick_full_stream_snap is not None:
            replay_calls = list(self._post_commit_arrivals_at_window_time)
            self._restore_stream_state(copy.deepcopy(self._pre_tick_full_stream_snap))
            self._drain_future_arrivals(float(now))
            self._prestart_log.clear()
            self._initial_clean_state = None
            # Advance any preloaded dataset rows up to `now` BEFORE replaying post-preview live arrivals (`front/causal`)!
            if hasattr(self, "times") and hasattr(self, "rows") and hasattr(self, "idx"):
                self._inside_sample = True
                try:
                    while self.idx < len(self.times) and float(self.times[self.idx]) <= float(now):
                        self.push(self.rows[self.idx], float(self.times[self.idx]))
                        self.idx += 1
                finally:
                    self._inside_sample = False
            self._replaying_same_time = True
            try:
                for kind_r, arr_r, pay_r in replay_calls:
                    if arr_r <= float(now) + 1e-12:
                        if kind_r == "raw":
                            self._ingest_raw_packet(pay_r[0], arr_r)
                        else:
                            self._ingest_decoded_packet(pay_r[0], pay_r[1], pay_r[2], arr_r)
                    else:
                        if self._future_arrival_queue and arr_r < self._future_arrival_queue[-1][0]:
                            self._reject(1)
                        else:
                            self._future_queue_seq += 1
                            self._future_arrival_queue.append((arr_r, self._future_queue_seq, kind_r, copy.deepcopy(pay_r)))
            finally:
                self._replaying_same_time = False
            self._post_commit_arrivals_at_window_time = replay_calls
        else:
            self._drain_future_arrivals(float(now))
            self._prestart_log.clear()
            self._initial_clean_state = None
            self._post_commit_arrivals_at_window_time.clear()
            # Consumed windows can never be revised. Avoid a full projector
            # and filter snapshot on this hot path. A preview may be revised
            # by another arrival with exactly the same timestamp.
            self._pre_tick_full_stream_snap = None if consume else self._snapshot_stream_state()

        packet, stamp = self.sample(now)
        if now != self.window_time or self._window11 is None or self._dirty_at_current_time:
            self._dirty_at_current_time = False
            self.sample_seq += 1
            raw_tr = self.raw_trust(now)
            old_tr = self.smooth_trust
            age_s = 1.0 if (packet is None or stamp < 0.0) else float(np.clip(now - stamp, 0.0, 1.0))
            self._update_state_machine(raw_tr, old_tr, age_s)
            self.smooth_trust = min(raw_tr, old_tr + 0.10) if packet is not None else 0.0

            # Keep untouched filtered human intent strictly separate from recovery/fade blending (`R4 #8`)!
            prefade14: tuple[np.ndarray, np.ndarray] | None = None
            if packet is not None:
                prefade14 = (packet[0].copy(), packet[1].copy())
                if self.pico:
                    prefade14 = _rigid(prefade14)
                prefade14 = self._apply_session_se2_14(prefade14)
                _, raw_r = packet
                if float((-raw_r[[3, 6], 2, 0]).min()) > 0.50:
                    self.unplanted_ticks += 1
                else:
                    self.unplanted_ticks = 0
                if self.unplanted_ticks >= 8:
                    self.foot_weight = max(0.40, self.foot_weight - 0.048)
                else:
                    self.foot_weight = min(1.0, self.foot_weight + 0.020)
            self.support_weight = self.foot_weight

            cmd_leg = _fade_to_stand(packet, self.smooth_trust * self.foot_weight)
            cmd_arm = _fade_to_stand(packet, self.smooth_trust)
            if self.pico:
                cmd_leg = _rigid(cmd_leg)
                cmd_arm = _rigid(cmd_arm)
            cmd_leg = self._apply_session_se2_14(cmd_leg)  # type: ignore[assignment]
            cmd_arm = self._apply_session_se2_14(cmd_arm)  # type: ignore[assignment]
            assert cmd_leg is not None and cmd_arm is not None
            # Keep leg-support attenuation separate from trustworthy hands (`B2` line 159)!
            p_comb = cmd_leg[0].copy()
            r_comb = cmd_leg[1].copy()
            dR_chest = r_comb[7] @ cmd_arm[1][7].T
            p_comb[8:14] = p_comb[7:8] + (cmd_arm[0][8:14] - cmd_arm[0][7:8]) @ dR_chest.T
            r_comb[8:14] = dR_chest @ cmd_arm[1][8:14]
            cmd14 = (p_comb, r_comb)
            arm_target14: tuple[np.ndarray, np.ndarray] = (cmd_arm[0].copy(), cmd_arm[1].copy())

            if self.recovery_anchor is not None:
                orig14, k0 = self.recovery_anchor
                u = min(1.0, (self.tick_count - k0 + 1) * 0.10)
                s = u * u * (3.0 - 2.0 * u)
                cmd14 = _blend_pose14(orig14, cmd14, s)
                arm_target14 = _blend_pose14(orig14, arm_target14, s)
                if u >= 1.0:
                    self.recovery_anchor = None
                    if raw_tr >= 0.999:
                        self.state_name = "TRACKING"

            self.last_cmd14 = (cmd14[0].copy(), cmd14[1].copy())

            if self._pending_session_anchor_pose is not None:
                anc = self._pending_session_anchor_pose
                self._pending_session_anchor_pose = None
                self.fifo11.clear()
                self.fifo11.push(anc, session_epoch=self.session_epoch)
                self.fifo11._buf.clear()
                self.fifo11._buf.append(anc)
                anc14 = (anc.body_p14.astype(np.float64), anc.body_R14.astype(np.float64))
                pose_q1 = anc
                for step_j in range(1, REF_WINDOW_FRAMES):
                    frac_j = float(step_j) / float(REF_WINDOW_FRAMES - 1)
                    if packet is None or self.smooth_trust <= 1e-6:
                        pose_q1 = self.projector.project_hold(
                            self.hold_xy,
                            sample_id=self.sample_seq,
                            packet_stamp_s=float(stamp),
                            age_s=float(age_s),
                            support_weight=float(self.foot_weight),
                        )
                    else:
                        c_step = _blend_pose14(anc14, cmd14, frac_j)
                        a_step = _blend_pose14(anc14, arm_target14, frac_j)
                        pf_step = _blend_pose14(anc14, prefade14, frac_j) if prefade14 is not None else None
                        pose_q1 = self.projector.project(
                            c_step[0],
                            c_step[1],
                            prefade_cmd14=pf_step,
                            arm_cmd14=a_step,
                            sample_id=self.sample_seq,
                            packet_stamp_s=float(stamp),
                            age_s=age_s,
                            trust=self.smooth_trust,
                            support_weight=self.foot_weight,
                            flat_foot_mode=self.flat_foot_mode,
                        )
                        self.hold_xy = pose_q1.p[:2].astype(np.float64).copy()
                    if step_j < REF_WINDOW_FRAMES - 1:
                        self.fifo11._buf.append(pose_q1)
                self._window11 = self.fifo11.push(pose_q1, session_epoch=self.session_epoch)
            else:
                if packet is None or self.smooth_trust <= 1e-6:
                    # Route stand hold through bounded <=0.20 rad/tick projector transition (`R4 #7b`)!
                    pose_q1 = self.projector.project_hold(
                        self.hold_xy,
                        sample_id=self.sample_seq,
                        packet_stamp_s=float(stamp),
                        age_s=float(age_s),
                        support_weight=float(self.foot_weight),
                    )
                else:
                    pose_q1 = self.projector.project(
                        cmd14[0],
                        cmd14[1],
                        prefade_cmd14=prefade14,
                        arm_cmd14=arm_target14,
                        sample_id=self.sample_seq,
                        packet_stamp_s=float(stamp),
                        age_s=age_s,
                        trust=self.smooth_trust,
                        support_weight=self.foot_weight,
                        flat_foot_mode=self.flat_foot_mode,
                    )
                    self.hold_xy = pose_q1.p[:2].astype(np.float64).copy()
                self._window11 = self.fifo11.push(pose_q1, session_epoch=self.session_epoch)

            if self._last_committed_delivered_pose is not None:
                prev_deliv_c = self._last_committed_delivered_pose
                dq_deliv = float(np.max(np.abs(self._window11.q[1] - prev_deliv_c.q)))
                dxy_deliv = float(np.linalg.norm(self._window11.p[1, :2] - prev_deliv_c.p[:2]))
                if dq_deliv > 0.2005 or dxy_deliv > 0.0455:
                    raise RuntimeError(
                        f"Delivered frame-1 transition exceeded causal bounds: dq={dq_deliv:.6f} rad, dxy={dxy_deliv:.6f} m"
                    )
            self._last_committed_delivered_pose = self._window11.frames[1]
            self.last_pose = pose_q1
            self.last_emitted_14 = (pose_q1.body_p14.astype(np.float64), pose_q1.body_R14.astype(np.float64))
            self.command = (pose_q1.body_p14, pose_q1.body_R14)
            self._window = (self._window11.body_p14[1:], self._window11.body_R14[1:])
            self.window_time = now
            self.tick_count += 1
        if consume:
            self.mark_consumed(now)
        return self._window11, stamp

    def consume_window11(self, now: float) -> tuple[FeasibleWindow11, float]:
        return self.window11(now, consume=True)

    def window(self, now: float):
        w11, stamp = self.window11(now)
        return (w11.body_p14[1:], w11.body_R14[1:]), stamp


Source = PicoFeasibleSource


class CoMSupportGuard:
    """Apply a bounded backward pitch to a copy of each newly projected pose.

    Rotate the rigid FK tree around the forward stance sphere. This leaves even
    saturated ankle joints within their projected limits. The independent
    clearance model checks every changed frame before it enters actor preview.
    """

    MAX_PITCH = 0.24
    SLEW = 0.018  # rad per 50 Hz tick
    MARGIN_M = 0.005

    def __init__(self) -> None:
        self.projector = Q1FeasibleProjector()
        self._previous: FeasibleWindow11 | None = None
        self._actor: FeasibleWindow11 | None = None
        self._angles: tuple[float, ...] = ()
        self.delivered_pitch = 0.0

    def _correct(self, f: ProjectedPoseQ1, previous: float) -> tuple[ProjectedPoseQ1, float]:
        gaps = f.diag.proj_sole_min_gap_m
        stance = int(gaps.argmin())
        swing = 1 - stance
        squat = (f.diag.geometry_valid and f.trust > 0.0 and f.contact[stance] > 0.6
                 and f.contact[swing] < 0.1 and gaps[stance] < 0.005 and gaps[swing] > 0.04
                 and min(f.q[3], f.q[9]) > 1.2 and f.q[6 * stance + 4] < -0.70)
        if not squat and not previous:
            return f, 0.0

        H = yaw_mat64(f.R)
        ankle = ANKLES_2[stance]
        foot = f.body_R14[ankle] @ R_TPOSE14[ankle]
        spheres = f.body_p14[ankle] + SPHERES_5_NP @ foot.T
        pivot = spheres[(spheres @ H[:, 0]).argmax()]
        target = 0.0
        if squat:
            pos, rot, _ = self.projector.fk(f.p, f.R, f.q)
            com = _BODY_MASS_W @ (pos + (rot @ _BODY_IPOS[..., None])[..., 0])
            dx, dy, height = (com - pivot) @ H
            # Pitch can correct a forward overrun only close to the stance line.
            if dx > 0.0 and abs(dy) < 0.060 and height > 0.0:
                target = min(self.MAX_PITCH, math.atan2(dx + self.MARGIN_M, height))
        angle = float(np.clip(target, previous - self.SLEW, previous + self.SLEW))
        if angle == 0.0:
            return f, 0.0

        A = H @ so3_exp64(np.array([0.0, -angle, 0.0])) @ H.T
        bp = (f.body_p14 - pivot) @ A.T + pivot
        bR = A @ f.body_R14
        bp[:, 2] += gaps[stance] - five_sphere_min_gaps(bp, bR)[stance]
        new_gaps = five_sphere_min_gaps(bp, bR)
        if (new_gaps.min() < -1e-6 or bR[0, 2, 2] < 0.45
                or not 0.18 <= bp[0, 2] - f.diag.commanded_lift_m <= 0.52
                or self.projector._min_nonfoot_clearance_fast(bp[0], bR[0], f.q) < -1e-6):
            return f, 0.0
        bp, bR = bp.astype(np.float32), bR.astype(np.float32)
        return replace(f, p=bp[0], R=bR[0], body_p14=bp, body_R14=bR,
                       diag=replace(f.diag, proj_sole_min_gap_m=new_gaps)), angle

    def window11(self, original: FeasibleWindow11) -> FeasibleWindow11:
        """Each preview frame is emitted once, including during a session switch."""
        prev, actor = self._previous, self._actor
        if original is prev and actor is not None:
            return actor
        if (prev is not None and actor is not None and original.session_epoch == prev.session_epoch
                and all(a is b for a, b in zip(prev.frames[1:], original.frames[:-1]))):
            frames, angles = actor.frames[1:], self._angles[1:]
        else:
            # The source may rebuild the whole FIFO on an epoch change.
            frames, angles = (), ()
        for f in original.frames[len(frames):]:
            corrected, angle = self._correct(f, angles[-1] if angles else 0.0)
            frames += (corrected,)
            angles += (angle,)
        self._previous = original
        self._angles = angles
        self.delivered_pitch = angles[1]
        self._actor = original
        if any(angles):
            self._actor = replace(original, frames=frames,
                                  p=np.stack([f.p for f in frames]), R=np.stack([f.R for f in frames]),
                                  body_p14=np.stack([f.body_p14 for f in frames]),
                                  body_R14=np.stack([f.body_R14 for f in frames]))
        return self._actor


class ModeReferences:
    """Build the actor's continuous 11-frame window in the robot's yaw frame."""

    def __init__(self):
        self.fifo = FeasibleFIFO11()
        self.fk_model = Q1FeasibleProjector()
        self.last = None
        self.mode = "stand_hold"
        self.xy = np.zeros(2, np.float32)
        self.start = None
        self.blend_step = 0

    def from_joints(self, pose, rotation, joints, *, ground=False):
        """Recompute all 14 links after interpolation to stay on the Q1 FK manifold."""
        p = pose.p.copy()
        bp, br = self.fk_model.fk14_canonical(p, rotation, joints)
        if ground:
            dz = float(five_sphere_min_gaps(bp, br).min())
            bp[:, 2] -= dz
            p[2] -= dz
        gaps = five_sphere_min_gaps(bp, br).astype(np.float32)
        return replace(pose, p=p, R=rotation.astype(np.float32), q=joints.astype(np.float32),
                       body_p14=bp.astype(np.float32), body_R14=br.astype(np.float32),
                       age_s=0. if ground else pose.age_s, trust=1. if ground else pose.trust,
                       diag=replace(pose.diag, proj_sole_min_gap_m=gaps))

    def push(self, pose):
        self.last = pose
        return self.fifo.push(pose)

    def next_window(self, mode, robot_R, pico_pose=None):
        if mode != self.mode:
            if self.last is None:
                raise RuntimeError("Must initialize in stand_hold")
            self.mode = mode
            self.blend_step = 0
            self.start = self.last
            self.xy = self.last.p[:2].copy()
            if mode in ("pico_tracker", "human_smpl"):
                self.heading = yaw_mat_np(self.last.R) @ yaw_mat_np(pico_pose.R).T
                self.origin = pico_pose.p[:2].copy()

        if mode in ("pico_tracker", "human_smpl"):
            raw = pico_pose
            H = self.heading
            xy = self.xy - H[:2, :2] @ self.origin
        elif mode == "stand_hold":
            raw = replace(STAND_POSE_Q1, age_s=0., trust=1.)
            H, xy = yaw_mat_np(robot_R), self.xy
        else:
            raise ValueError(f"Unknown mode {mode}")
        translation = np.array([*xy, 0.], dtype=np.float32)
        pose = replace(raw, p=H @ raw.p + translation, R=H @ raw.R,
                       body_p14=raw.body_p14 @ H.T + translation, body_R14=H @ raw.body_R14)
        if self.start is not None:
            self.blend_step += 1
            t = self.blend_step / 10.
            u = t * t * (3. - 2. * t)
            a = self.start
            if self.blend_step == 10:
                self.start = None
            else:
                pose = replace(pose, p=a.p + u * (pose.p - a.p),
                               contact=a.contact + u * (pose.contact - a.contact))
                pose = self.from_joints(pose, slerp_np(a.R, pose.R, u), a.q + u * (pose.q - a.q))
        return self.push(pose)


class PicoInput:
    """Validate each chronological arrival before updating calibration or freshness."""

    def __init__(self, pico_neck_hmd: str = "auto"):
        self.pico_neck_hmd = pico_neck_hmd
        self.source = PicoFeasibleSource(pico_neck_hmd=self.pico_neck_hmd)
        self.calibrated = False
        self.neutral_since = None
        self.neutral_buf = []
        self.anchor = None
        self.last_valid = -math.inf

    def fresh(self, now):
        return self.last_valid <= now < self.last_valid + 0.220

    def ingest(self, row, now):
        src = self.source
        if now < src.window_time:
            return False
        before = src.accepted
        epoch = src.session_epoch
        # Live callers own the monotonic clock and never preview future frames.
        # Ingest directly so a button on this packet sees its validated timestamp.
        src._ingest_raw_packet(row, now)
        if src.accepted == before:
            return False
        if epoch != src.session_epoch:
            self.calibrated = False
            self.neutral_since = None
            self.neutral_buf.clear()
        interrupted = self.neutral_since is not None and not self.fresh(now)
        self.last_valid = min(src.stamp, now)
        if self.calibrated:
            return True
        p, R = src.human
        ankles = p[[7, 8], 2]
        upright = (R[0, 2, 2] >= math.cos(math.radians(25.)) and
                   p[0, 2] - ankles.mean() >= .60 and np.ptp(ankles) <= .08)
        if not upright or not self.fresh(now):
            self.neutral_since = None
            self.neutral_buf.clear()
            self.last_valid = -math.inf
            self.source = PicoFeasibleSource(pico_neck_hmd=self.pico_neck_hmd)
            return False
        points = p[[0, 7, 8, 20, 21]]
        if interrupted or (self.neutral_since is not None and np.any(
                np.linalg.norm(points - self.anchor, axis=1) > [.08, .08, .08, .15, .15])):
            # Discard the interrupted opening mapper as well as its timer.
            self.source = PicoFeasibleSource(pico_neck_hmd=self.pico_neck_hmd)
            self.source._ingest_raw_packet(row, now)
            self.neutral_since = None
            self.neutral_buf.clear()
            if not self.source.accepted:
                self.last_valid = -math.inf
                return False
        if self.neutral_since is None:
            self.neutral_since = now
            self.anchor = points
        # Each accepted packet owns fresh copies of p and R.
        self.neutral_buf.append(self.source.human)
        if now >= self.neutral_since + 1.2:
            positions, rotations = zip(*self.neutral_buf)
            p_mean = np.mean(positions, axis=0)
            U, _, Vt = np.linalg.svd(np.mean(rotations, axis=0))
            U[np.linalg.det(U @ Vt) < 0, :, -1] *= -1
            R_mean = U @ Vt
            src = self.source
            try:
                src.cal = PicoMapper(p_mean, R_mean, src.pico_neck_hmd)
            except ValueError:
                self.__init__(pico_neck_hmd=self.pico_neck_hmd)
                return False
            src.scale = src.cal.scale
            # Remap the transition packet before the first operator readout.
            # Rebase the sole witnesses without integrating an extra time step.
            mapped, rb = src.cal.map(p, R, now - src.calibrated_at)
            src.tracker.feet = sole_points(mapped, rb)
            dz = src.tracker.lift - src.tracker.feet[:, 2].min()
            src.packet = mapped + [*src.tracker.xy, dz], rb
            self.neutral_buf.clear()
            self.calibrated = True
        return True

    def sample(self, now):
        if self.source.accepted == 0 or not self.fresh(now):
            return None
        window, _ = self.source.consume_window11(now)
        # The common FIFO delays the newest projection exactly once (9 ticks).
        return window.frames[-1]
