"""Pure-NumPy Deployment Stream Adapter, Keep-Alive Client & 630D Feature Builder (`FGPSMPLStreamV7`).

Zero PyTorch / zero MuJoCo runtime dependencies (`python -I` verified).
Bit-for-bit aligned with `fgp_v7_features.FGPSMPLStreamV7` and `build_fgp_630d_np`.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import http.client
import json
import math
import threading
import time
from typing import Any, Callable
from urllib.parse import urlparse

import numpy as np
from morphmimic_v4_runtime_np import (
    MorphMimicTeleopPipelineNP,
    V4PreviewSnapshot,
    decay_v4_snapshot_np,
    parse_fgp_frame,
)
from teleop_config import load_teleop_limits

Q1_NOMINAL_PELVIS_Z = 0.4213

FGP_TO_Q1 = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
SMPL_TRACKED = [0, 1, 4, 7, 2, 5, 8, 9, 16, 18, 20, 17, 19, 21]

_PELVIS = 0
_L_HIP, _L_KNEE, _L_ANK = 1, 2, 3
_R_HIP, _R_KNEE, _R_ANK = 4, 5, 6
_TORSO = 7
_UPPER_BODY = slice(7, 14)

BONE_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 7),
    (1, 2),
    (2, 3),
    (4, 5),
    (5, 6),
    (8, 9),
    (9, 10),
    (11, 12),
    (12, 13),
)

FGP_430_DIM = 430
GAIT_200_DIM = 200
FGP_630_DIM = FGP_430_DIM + GAIT_200_DIM


def _mat_to_quat_wxyz_np(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    qw = np.sqrt(np.clip(1.0 + m00 + m11 + m22, 1e-10, None)) * 0.5
    qx = np.sqrt(np.clip(1.0 + m00 - m11 - m22, 1e-10, None)) * 0.5
    qy = np.sqrt(np.clip(1.0 - m00 + m11 - m22, 1e-10, None)) * 0.5
    qz = np.sqrt(np.clip(1.0 - m00 - m11 + m22, 1e-10, None)) * 0.5
    cand = np.stack(
        (
            np.stack((qw, (m21 - m12) / (4.0 * qw), (m02 - m20) / (4.0 * qw), (m10 - m01) / (4.0 * qw)), axis=-1),
            np.stack(((m21 - m12) / (4.0 * qx), qx, (m01 + m10) / (4.0 * qx), (m02 + m20) / (4.0 * qx)), axis=-1),
            np.stack(((m02 - m20) / (4.0 * qy), (m01 + m10) / (4.0 * qy), qy, (m12 + m21) / (4.0 * qy)), axis=-1),
            np.stack(((m10 - m01) / (4.0 * qz), (m02 + m20) / (4.0 * qz), (m12 + m21) / (4.0 * qz), qz), axis=-1),
        ),
        axis=-2,
    )
    idx = np.argmax(np.stack((qw, qx, qy, qz), axis=-1), axis=-1)
    q = np.take_along_axis(cand, idx[..., None, None], axis=-2).squeeze(-2)
    q = q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12, None)
    sign = np.where(q[..., :1] < 0.0, -1.0, 1.0).astype(np.float32)
    return (q * sign).astype(np.float32)


def _quat_wxyz_to_mat_np(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    q = q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12, None)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    out = np.stack(
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ),
        axis=-1,
    )
    return out.reshape(q.shape[:-1] + (3, 3)).astype(np.float32)


def _so3_log_np(rotation: np.ndarray) -> np.ndarray:
    q = _mat_to_quat_wxyz_np(rotation)
    vec = q[..., 1:]
    sin_half = np.linalg.norm(vec, axis=-1, keepdims=True)
    half = np.arctan2(sin_half, q[..., :1])
    scale = np.where(sin_half < 1e-6, 2.0 / np.clip(q[..., :1], 1e-6, None), 2.0 * half / (sin_half + 1e-12))
    return (vec * scale).astype(np.float32)


def _so3_exp_np(rotvec: np.ndarray) -> np.ndarray:
    rv = np.asarray(rotvec, dtype=np.float64)
    ang = float(np.linalg.norm(rv))
    if ang < 1e-7:
        wx, wy, wz = rv
        return np.array([[1.0, -wz, wy], [wz, 1.0, -wx], [-wy, wx, 1.0]], dtype=np.float32)
    x, y, z = (rv / ang)
    c, s = float(np.cos(ang)), float(np.sin(ang))
    comp = 1.0 - c
    return np.array(
        [
            [c + x * x * comp, x * y * comp - z * s, x * z * comp + y * s],
            [y * x * comp + z * s, c + y * y * comp, y * z * comp - x * s],
            [z * x * comp - y * s, z * y * comp + x * s, c + z * z * comp],
        ],
        dtype=np.float32,
    )


def _yaw_mat_np(rotation: np.ndarray) -> np.ndarray:
    r = np.asarray(rotation, dtype=np.float32)
    fx, fy = r[..., 0, 0], r[..., 1, 0]
    norm = np.sqrt(fx * fx + fy * fy + 1e-9)
    c, s = fx / norm, fy / norm
    z, o = np.zeros_like(c), np.ones_like(c)
    return np.stack((c, -s, z, s, c, z, z, z, o), axis=-1).reshape(r.shape[:-2] + (3, 3)).astype(np.float32)


def _mat_to_6d_np(rotation: np.ndarray) -> np.ndarray:
    r = np.asarray(rotation, dtype=np.float32)
    return r[..., :, :2].reshape(r.shape[:-2] + (6,)).astype(np.float32)


def _unit_vec_np(v: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), np.float32(eps))


def _knee_bend_np(hip: np.ndarray, knee: np.ndarray, ank: np.ndarray) -> np.ndarray:
    u1 = _unit_vec_np(knee - hip)
    u2 = _unit_vec_np(ank - knee)
    cross_n = np.linalg.norm(np.cross(u1, u2), axis=-1)
    dot = np.sum(u1 * u2, axis=-1)
    return np.arctan2(cross_n, dot).astype(np.float32)


def _soft_stance_np(z_clr_m: np.ndarray, v_xy_m_s: np.ndarray) -> np.ndarray:
    z_ex = np.maximum(z_clr_m - np.float32(0.004), np.float32(0.0))
    v_ex = np.maximum(v_xy_m_s - np.float32(0.05), np.float32(0.0))
    return np.exp(-np.float32(60.0) * z_ex - np.float32(2.5) * v_ex).astype(np.float32)


def _window_indices_np(num_frames_total: int, f_idx: int, num_frames: int) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    f_now = min(max(int(f_idx), 0), max(num_frames_total - 1, 0))
    offsets = np.arange(-(num_frames - 1), 1, dtype=np.int64)
    hist_f = np.clip(f_now + offsets, 0, f_now)
    prev_f = np.clip(hist_f - 1, 0, f_now)
    prev2_f = np.clip(prev_f - 1, 0, f_now)
    return f_now, hist_f, prev_f, prev2_f


def build_fgp_630d_np(
    body_p: np.ndarray,
    root_R: np.ndarray,
    f_idx: int,
    *,
    num_frames: int = 10,
    dt: float = 0.02,
    h_nom: float = Q1_NOMINAL_PELVIS_Z,
) -> np.ndarray:
    """Build exact 630D causal FGP feature (`[430D human_smpl, 200D lower_gait]`) in pure NumPy."""
    T = len(body_p)
    f_now, hist_f, prev_f, prev2_f = _window_indices_np(T, f_idx, num_frames)
    dt_f = np.float32(dt)
    h_f = np.float32(h_nom)
    heading_t = _yaw_mat_np(root_R[f_now]).T.astype(np.float32)

    bp_h = np.asarray(body_p[hist_f], dtype=np.float32)
    bp_p = np.asarray(body_p[prev_f], dtype=np.float32)
    bp_p2 = np.asarray(body_p[prev2_f], dtype=np.float32)
    R_h = np.asarray(root_R[hist_f], dtype=np.float32)
    R_p = np.asarray(root_R[prev_f], dtype=np.float32)

    p_h = bp_h[:, _PELVIS, :]
    p_p = bp_p[:, _PELVIS, :]
    p_now = bp_h[-1, _PELVIS, :]
    v_world = (p_h - p_p) / dt_f
    w_world = _so3_log_np(R_h @ np.swapaxes(R_p, -1, -2)) / dt_f
    R_h_t = np.swapaxes(R_h, -1, -2)

    p_delta = (heading_t[None, :, :] @ (p_h - p_now[None, :])[..., None]).squeeze(-1) / h_f
    z_norm = p_h[..., 2:3] / h_f
    rot_6d = _mat_to_6d_np(heading_t[None, :, :] @ R_h)
    v_local = (R_h_t @ v_world[..., None]).squeeze(-1) / h_f
    w_local = (R_h_t @ w_world[..., None]).squeeze(-1) * np.float32(0.2)

    bones = []
    for a, b in BONE_PAIRS:
        vec = bp_h[:, b, :] - bp_h[:, a, :]
        vec_h = (heading_t[None, :, :] @ vec[..., None]).squeeze(-1)
        bones.append(_unit_vec_np(vec_h))
    bone_feat = np.concatenate(bones, axis=-1)
    feat_430 = np.concatenate((p_delta, z_norm, rot_6d, v_local, w_local, bone_feat), axis=-1).reshape(-1)

    l_h, l_p, l_p2 = bp_h[:, _L_ANK], bp_p[:, _L_ANK], bp_p2[:, _L_ANK]
    r_h, r_p, r_p2 = bp_h[:, _R_ANK], bp_p[:, _R_ANK], bp_p2[:, _R_ANK]

    z_floor_win = np.float32(min(float(np.min(l_h[:, 2])), float(np.min(r_h[:, 2]))))
    z_clr_l_m = np.maximum(l_h[:, 2] - z_floor_win, np.float32(0.0))
    z_clr_r_m = np.maximum(r_h[:, 2] - z_floor_win, np.float32(0.0))
    z_clr_l_pm = np.maximum(l_p[:, 2] - z_floor_win, np.float32(0.0))
    z_clr_r_pm = np.maximum(r_p[:, 2] - z_floor_win, np.float32(0.0))

    z_clr_l = (z_clr_l_m / h_f)[:, None]
    z_clr_r = (z_clr_r_m / h_f)[:, None]
    z_clr_dz = ((l_h[:, 2] - r_h[:, 2]) / h_f)[:, None]

    v_l_w = (l_h - l_p) / dt_f
    v_r_w = (r_h - r_p) / dt_f
    v_l_h = (heading_t[None, :, :] @ v_l_w[..., None]).squeeze(-1) / h_f
    v_r_h = (heading_t[None, :, :] @ v_r_w[..., None]).squeeze(-1) / h_f

    v_l_xy = np.hypot(v_l_w[:, 0], v_l_w[:, 1])
    v_r_xy = np.hypot(v_r_w[:, 0], v_r_w[:, 1])
    v_l_pxy = np.hypot(l_p[:, 0] - l_p2[:, 0], l_p[:, 1] - l_p2[:, 1]) / dt_f
    v_r_pxy = np.hypot(r_p[:, 0] - r_p2[:, 0], r_p[:, 1] - r_p2[:, 1]) / dt_f

    knee_l = _knee_bend_np(bp_h[:, _L_HIP], bp_h[:, _L_KNEE], l_h)
    knee_r = _knee_bend_np(bp_h[:, _R_HIP], bp_h[:, _R_KNEE], r_h)
    knee_l_p = _knee_bend_np(bp_p[:, _L_HIP], bp_p[:, _L_KNEE], l_p)
    knee_r_p = _knee_bend_np(bp_p[:, _R_HIP], bp_p[:, _R_KNEE], r_p)
    dknee_l = ((knee_l - knee_l_p) / dt_f) * np.float32(0.1)
    dknee_r = ((knee_r - knee_r_p) / dt_f) * np.float32(0.1)

    c_l = _soft_stance_np(z_clr_l_m, v_l_xy)
    c_r = _soft_stance_np(z_clr_r_m, v_r_xy)
    c_l_p = _soft_stance_np(z_clr_l_pm, v_l_pxy)
    c_r_p = _soft_stance_np(z_clr_r_pm, v_r_pxy)

    vz_pel = ((p_h[:, 2] - p_p[:, 2]) / dt_f / h_f)[:, None]
    feat_200 = np.concatenate(
        (
            z_clr_l,
            z_clr_r,
            z_clr_dz,
            v_l_h,
            v_r_h,
            knee_l[:, None],
            knee_r[:, None],
            dknee_l[:, None],
            dknee_r[:, None],
            c_l[:, None],
            c_r[:, None],
            (np.float32(1.0) - c_l)[:, None],
            (np.float32(1.0) - c_r)[:, None],
            np.maximum(c_l - c_l_p, np.float32(0.0))[:, None],
            np.maximum(c_r - c_r_p, np.float32(0.0))[:, None],
            vz_pel,
        ),
        axis=-1,
    ).reshape(-1)
    return np.concatenate((feat_430, feat_200), axis=0).astype(np.float32)


def _vec_tilt_rotvec_xy(vec: np.ndarray) -> np.ndarray:
    nrm = float(np.linalg.norm(vec))
    if nrm < 1e-6:
        return np.zeros(2, dtype=np.float64)
    u = np.asarray(vec, dtype=np.float64) / nrm
    axis_xy = np.array([-u[1], u[0]], dtype=np.float64)
    sin_a = float(np.linalg.norm(axis_xy))
    if sin_a < 1e-7:
        return np.zeros(2, dtype=np.float64)
    ang = float(np.arctan2(sin_a, float(np.clip(u[2], -1.0, 1.0))))
    return axis_xy * (ang / sin_a)


def _interpolate_rotation_np(a: np.ndarray, b: np.ndarray, weight: float) -> np.ndarray:
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b, dot = -b, -dot
    if dot > 0.9995:
        return _quat_wxyz_to_mat_np(a + weight * (b - a))
    angle = np.arccos(np.clip(dot, 0.0, 1.0))
    q = (np.sin((1.0 - weight) * angle) * a + np.sin(weight * angle) * b) / np.sin(angle)
    return _quat_wxyz_to_mat_np(q)


@dataclass
class SMPLTickV7:
    segment: int
    stamp_ns: int
    feat_630: np.ndarray
    root_xy: np.ndarray
    root_rotation: np.ndarray
    body_q1: np.ndarray
    v4_snap: V4PreviewSnapshot | None = None
    v4_root_R: np.ndarray | None = None


class FGPSMPLStreamV7:
    """Real-time 50 Hz FGP SMPL24 adapter emitting 630D features with bone-length scale & static lock."""

    def __init__(
        self,
        dt: float = 0.02,
        *,
        standing_height_m: float | None = None,
        outage_grace_ms: float | None = None,
        timeout_ms: float | None = None,
        enable_tilt_debias: bool = True,
        enable_vel_conditioning: bool = True,
        tilt_ema_tau_s: float = 10.0,
        max_tilt_bias_deg: float = 5.0,
        max_pelvis_bias_deg: float = 6.0,
        max_pelvis_pitch_deg: float | None = None,
        max_pelvis_roll_deg: float | None = None,
        vel_stance_beta: float = 0.78,
        vel_stance_beta_walk: float = 0.30,
        vel_deadband_lo_m_s: float | None = None,
        vel_deadband_hi_m_s: float | None = None,
        vel_ema_tau_s: float | None = None,
        vel_max_accel_m_s2: float | None = None,
        max_interp_steps: int = 8,
        enable_clock_pll: bool = True,
        pose_ema_tau_s: float | None = None,
        joint_ema_tau_s: float | None = None,
        max_yaw_rate_rad_s: float | None = None,
        min_ankle_sep_m: float | None = None,
        ankle_sep_soft_m: float = 0.04,
        lazy_v4_ik: bool = False,
        fgp_foot_lift_boost: bool | None = None,
        upright_pitch_guard: bool | None = None,
        fgp_auto_debias: bool | None = None,
        limits_cfg: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        cfg = load_teleop_limits() if limits_cfg is None else limits_cfg
        pc_cfg = cfg["pc_pacing_and_calibration"]
        eff_outage_ms = float(pc_cfg["stream_fresh_timeout_ms"] if outage_grace_ms is None else outage_grace_ms)
        eff_timeout_ms = float(pc_cfg["fgp_http_timeout_ms"] if timeout_ms is None else timeout_ms)
        eff_pel_p_deg = float(pc_cfg["fgp_max_pelvis_pitch_deg"] if max_pelvis_pitch_deg is None else max_pelvis_pitch_deg)
        eff_pel_r_deg = float(pc_cfg["fgp_max_pelvis_roll_deg"] if max_pelvis_roll_deg is None else max_pelvis_roll_deg)
        eff_vdb_lo = float(pc_cfg["fgp_vel_deadband_lo_m_s"] if vel_deadband_lo_m_s is None else vel_deadband_lo_m_s)
        eff_vdb_hi = float(pc_cfg["fgp_vel_deadband_hi_m_s"] if vel_deadband_hi_m_s is None else vel_deadband_hi_m_s)
        eff_v_tau = float(pc_cfg["fgp_vel_ema_tau_s"] if vel_ema_tau_s is None else vel_ema_tau_s)
        eff_v_acc = float(pc_cfg["fgp_vel_max_accel_m_s2"] if vel_max_accel_m_s2 is None else vel_max_accel_m_s2)
        eff_pose_tau = float(pc_cfg["fgp_pose_ema_tau_s"] if pose_ema_tau_s is None else pose_ema_tau_s)
        eff_joint_tau = float(pc_cfg["fgp_joint_ema_tau_s"] if joint_ema_tau_s is None else joint_ema_tau_s)
        eff_yaw_rate = float(pc_cfg["fgp_max_yaw_rate_rad_s"] if max_yaw_rate_rad_s is None else max_yaw_rate_rad_s)
        eff_ank_sep = float(pc_cfg["fgp_min_ankle_sep_m"] if min_ankle_sep_m is None else min_ankle_sep_m)

        self.dt = float(dt)
        self.period_ns = round(self.dt * 1e9)
        self.timeout_ns = int(eff_timeout_ms * 1e6)
        self.outage_grace_ns = int(eff_outage_ms * 1e6)
        self.fixed_height = standing_height_m
        self.height = standing_height_m
        self.enable_tilt_debias = bool(enable_tilt_debias)
        self._debias_learning_enabled: bool = True
        self.enable_vel_conditioning = bool(enable_vel_conditioning)
        self.tilt_ema_tau_s = float(tilt_ema_tau_s)
        self.max_tilt_bias_rad = float(np.radians(max_tilt_bias_deg))
        self.max_pelvis_bias_rad = float(np.radians(max_pelvis_bias_deg))
        self.max_pelvis_pitch_rad = float(np.radians(eff_pel_p_deg))
        self.max_pelvis_roll_rad = float(np.radians(eff_pel_r_deg))
        self.vel_stance_beta = float(vel_stance_beta)
        self.vel_stance_beta_walk = float(vel_stance_beta_walk)
        self.vel_deadband_lo = eff_vdb_lo
        self.vel_deadband_hi = eff_vdb_hi
        self.vel_ema_tau_s = eff_v_tau
        self.vel_max_accel = eff_v_acc
        self.max_interp_steps = int(max_interp_steps)
        self.enable_clock_pll = bool(enable_clock_pll)
        self.pose_ema_tau_s = eff_pose_tau
        self.joint_ema_tau_s = eff_joint_tau
        self.max_yaw_rate_rad_s = eff_yaw_rate
        self.min_ankle_sep_m = eff_ank_sep
        self.ankle_sep_soft_m = float(ankle_sep_soft_m)

        self.identity: tuple[str, int] | None = None
        self.last_sequence = 0
        self.last_source_ns = 0
        self.last_arrival_ns: int | None = None
        self.last_valid_arrival_ns: int | None = None
        self.segment = 0
        self.events: Counter[str] = Counter()
        self.history: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=16)
        self.previous: tuple[int, np.ndarray, np.ndarray] | None = None
        self.lazy_v4_ik = bool(lazy_v4_ik)
        self.v4_pipe = MorphMimicTeleopPipelineNP(
            dt=self.dt,
            use_ik=True,
            lazy_ik=True,
            fgp_foot_lift_boost=fgp_foot_lift_boost,
            upright_pitch_guard=upright_pitch_guard,
            fgp_auto_debias=fgp_auto_debias,
            limits_cfg=cfg,
        )
        self._last_v4_snap: V4PreviewSnapshot | None = None
        self._last_v4_root_R: np.ndarray | None = None
        self._v4_dirty: bool = False
        self._reset_conditioning()

    def _reset_conditioning(self) -> None:
        self._cond_frames = 0
        self._torso_bias_xy = np.zeros(2, dtype=np.float64)
        self._pelvis_rel_bias_xy = np.zeros(2, dtype=np.float64)
        self._prev_pelvis_rot_h = np.zeros(2, dtype=np.float64)
        self._vel_init = False
        self._prev_vel_stamp = 0
        self._raw_pelvis_xy = np.zeros(2, dtype=np.float64)
        self._cond_pelvis_xy = np.zeros(2, dtype=np.float64)
        self._prev_lank_xy = np.zeros(2, dtype=np.float64)
        self._prev_rank_xy = np.zeros(2, dtype=np.float64)
        self._prev_kl = 0.0
        self._prev_kr = 0.0
        self._v_xy_filt = np.zeros(2, dtype=np.float64)
        self._pll_stamp_ns: int | None = None
        self._pll_period_ns: float | None = None
        self._pll_prev_raw_ns: int | None = None
        self._pll_prev_seq: int | None = None
        self._filt_rot_q: np.ndarray | None = None
        self._filt_rel_body_h: np.ndarray | None = None

    def set_debias_learning(self, enabled: bool) -> None:
        """Enable or pause online tilt-bias EMA updates (pause in Planner while leaning over laptop)."""
        self._debias_learning_enabled = bool(enabled)

    def reset_tilt_bias(self) -> None:
        """Zero accumulated torso/pelvis tilt bias when cleanly entering FGP teleoperation."""
        self._torso_bias_xy[:] = 0.0
        self._pelvis_rel_bias_xy[:] = 0.0
        self._cond_frames = 0

    def invalidate(self, reason: str) -> None:
        if self.previous is not None:
            self.events[reason] += 1
        self.previous = None
        self.history.clear()
        self._reset_conditioning()
        self.v4_pipe.reset()
        self._last_v4_snap = None
        self._last_v4_root_R = None
        self._v4_dirty = False

    def _pll_clock(self, raw_stamp: int, seq: int) -> int:
        if not self.enable_clock_pll:
            return int(raw_stamp)
        if self._pll_stamp_ns is None or self._pll_prev_raw_ns is None or self._pll_prev_seq is None:
            self._pll_stamp_ns = int(raw_stamp)
            self._pll_prev_raw_ns = int(raw_stamp)
            self._pll_prev_seq = int(seq)
            self._pll_period_ns = None
            return self._pll_stamp_ns
        dseq = max(1, int(seq) - int(self._pll_prev_seq))
        dt_raw = int(raw_stamp) - int(self._pll_prev_raw_ns)
        per_step = dt_raw / float(dseq)
        if self._pll_period_ns is None:
            self._pll_period_ns = float(np.clip(per_step, 15_000_000.0, 50_000_000.0))
        elif dseq == 1 and 12_000_000 <= dt_raw <= 55_000_000:
            self._pll_period_ns = 0.97 * self._pll_period_ns + 0.03 * float(dt_raw)
        pred = float(self._pll_stamp_ns) + float(dseq) * self._pll_period_ns
        err = float(raw_stamp) - pred
        # Gentle phase lock keeps effective tick dt smooth without drifting from wall clock.
        corr = float(np.clip(0.08 * err, -3_000_000.0, 3_500_000.0))
        new_stamp = max(self._pll_stamp_ns + 10_000_000, int(round(pred + corr)))
        self._pll_stamp_ns = new_stamp
        self._pll_prev_raw_ns = int(raw_stamp)
        self._pll_prev_seq = int(seq)
        return new_stamp

    def push_response(self, response: dict, arrival_ns: int, *, allow_sequence_skip: bool = True) -> list[SMPLTickV7]:
        if not isinstance(response, dict):
            self.invalidate("invalid_frame")
            return []
        sample = response.get("sample")
        sess = response.get("session_id")
        gen = response.get("calibration_id")
        if response.get("status") != "tracking" or response.get("realtime_valid") is not True:
            if (
                self.outage_grace_ns > 0
                and self.previous is not None
                and self.identity == (sess, gen)
                and self.last_valid_arrival_ns is not None
                and 0 <= arrival_ns - self.last_valid_arrival_ns <= self.outage_grace_ns
            ):
                self.events["ignored_transient_outages"] += 1
                return []
            self.invalidate("tracking_lost")
            return []
        if not isinstance(sample, dict) or any(
            response.get(key) != sample.get(key) for key in ("session_id", "calibration_id")
        ):
            self.invalidate("invalid_frame")
            return []
        ticks = self.push_sample(sample, arrival_ns=arrival_ns, allow_sequence_skip=allow_sequence_skip)
        self.last_valid_arrival_ns = int(arrival_ns)
        return ticks

    def _condition_sample(self, rotation: np.ndarray, body: np.ndarray, floor: float, stamp_ns: int) -> tuple[np.ndarray, np.ndarray]:
        rot = rotation.astype(np.float32, copy=True)
        b = body.astype(np.float32, copy=True)
        dt_src = self.dt
        if self._vel_init and stamp_ns > self._prev_vel_stamp:
            dt_src = float(np.clip((stamp_ns - self._prev_vel_stamp) * 1e-9, 0.005, 0.15))

        if self.pose_ema_tau_s > 0.0 or self.max_yaw_rate_rad_s > 0.0:
            q_cur = _mat_to_quat_wxyz_np(rot)
            if self._filt_rot_q is None:
                self._filt_rot_q = q_cur.copy()
            else:
                R_prev = _quat_wxyz_to_mat_np(self._filt_rot_q)
                if self.pose_ema_tau_s > 0.0:
                    a_p = 1.0 - math.exp(-dt_src / self.pose_ema_tau_s)
                    R_sm = _interpolate_rotation_np(self._filt_rot_q, q_cur, a_p)
                else:
                    R_sm = rot
                if self.max_yaw_rate_rad_s > 0.0:
                    yaw_prev = math.atan2(float(R_prev[1, 0]), float(R_prev[0, 0]))
                    yaw_sm = math.atan2(float(R_sm[1, 0]), float(R_sm[0, 0]))
                    dyaw = math.atan2(math.sin(yaw_sm - yaw_prev), math.cos(yaw_sm - yaw_prev))
                    max_dy = self.max_yaw_rate_rad_s * dt_src
                    if abs(dyaw) > max_dy:
                        excess = dyaw - math.copysign(max_dy, dyaw)
                        c, s = math.cos(-excess), math.sin(-excess)
                        Rz_fix = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
                        R_sm = Rz_fix @ R_sm
                rot = R_sm.astype(np.float32)
                self._filt_rot_q = _mat_to_quat_wxyz_np(rot)

        if self.joint_ema_tau_s > 0.0 or self.min_ankle_sep_m > 0.0:
            R_yaw_c = _yaw_mat_np(rot)
            pel_w = b[_PELVIS : _PELVIS + 1].copy()
            # Filter joints in pelvis heading frame so pelvis world XY remains unlagged for velocity conditioning.
            rel_h = (b - pel_w) @ R_yaw_c
            if self.joint_ema_tau_s > 0.0:
                if self._filt_rel_body_h is None:
                    self._filt_rel_body_h = rel_h.copy()
                else:
                    a_j = 1.0 - math.exp(-dt_src / self.joint_ema_tau_s)
                    self._filt_rel_body_h = (1.0 - a_j) * self._filt_rel_body_h + a_j * rel_h
                    rel_h = self._filt_rel_body_h.copy()
            if self.min_ankle_sep_m > 0.0:
                dy = float(rel_h[_L_ANK, 1] - rel_h[_R_ANK, 1])
                soft = max(self.ankle_sep_soft_m, 1e-3)
                x = (self.min_ankle_sep_m - dy) / soft
                deficit = soft * (x + math.log1p(math.exp(-x)) if x > 0.0 else math.log1p(math.exp(x)))
                half_d = 0.5 * deficit
                rel_h[_L_ANK, 1] += half_d
                rel_h[_R_ANK, 1] -= half_d
                rel_h[_L_KNEE, 1] += 0.5 * half_d
                rel_h[_R_KNEE, 1] -= 0.5 * half_d
            b = (pel_w + rel_h @ R_yaw_c.T).astype(np.float32)

        if self.enable_tilt_debias:
            R_yaw = _yaw_mat_np(rot)
            hy = R_yaw.T
            sp_h = hy @ (b[_TORSO] - b[_PELVIS])
            u_torso_h = _vec_tilt_rotvec_xy(sp_h)
            u_pelvis_h = _so3_log_np(hy @ rot)[:2].astype(np.float64)
            w_xy_mag = float(np.linalg.norm(u_pelvis_h - self._prev_pelvis_rot_h)) / max(dt_src, 1e-3) if self._cond_frames > 0 else 0.0
            self._prev_pelvis_rot_h = u_pelvis_h.copy()
            upright_calm = (
                float(np.linalg.norm(u_torso_h)) < np.radians(7.0)
                and float(np.linalg.norm(u_pelvis_h)) < np.radians(15.0)
                and w_xy_mag < 0.7
            )
            if self._debias_learning_enabled and upright_calm:
                alpha = max(1.0 / (self._cond_frames + 1), min(0.25, dt_src / max(self.tilt_ema_tau_s, 0.2)))
                if self._cond_frames >= 18:
                    alpha = min(alpha, dt_src / max(self.tilt_ema_tau_s, 0.2))
                new_t = (1.0 - alpha) * self._torso_bias_xy + alpha * u_torso_h
                new_p = (1.0 - alpha) * self._pelvis_rel_bias_xy + alpha * (u_pelvis_h - new_t)
                nrm_t = float(np.linalg.norm(new_t))
                if nrm_t > self.max_tilt_bias_rad:
                    new_t *= self.max_tilt_bias_rad / nrm_t
                nrm_p = float(np.linalg.norm(new_p))
                if nrm_p > self.max_pelvis_bias_rad:
                    new_p *= self.max_pelvis_bias_rad / nrm_p
                self._torso_bias_xy = new_t
                self._pelvis_rel_bias_xy = new_p

            R_un_torso_w = R_yaw @ _so3_exp_np([-self._torso_bias_xy[0], -self._torso_bias_xy[1], 0.0]) @ hy
            pel_p = b[_PELVIS : _PELVIS + 1].copy()
            b[_UPPER_BODY] = pel_p + (b[_UPPER_BODY] - pel_p) @ R_un_torso_w.T
            rot = R_un_torso_w @ rot

            R_yaw_new = _yaw_mat_np(rot)
            R_un_belt_h = _so3_exp_np([-self._pelvis_rel_bias_xy[0], -self._pelvis_rel_bias_xy[1], 0.0])
            rot = R_yaw_new @ R_un_belt_h @ (R_yaw_new.T @ rot)

            R_yaw_f = _yaw_mat_np(rot)
            res_rv = _so3_log_np(R_yaw_f.T @ rot).astype(np.float64)
            cx = self.max_pelvis_roll_rad * float(np.tanh(res_rv[0] / max(self.max_pelvis_roll_rad, 1e-4)))
            cy = self.max_pelvis_pitch_rad * float(np.tanh(res_rv[1] / max(self.max_pelvis_pitch_rad, 1e-4)))
            rot = R_yaw_f @ _so3_exp_np([cx, cy, float(res_rv[2])])

        if self.enable_vel_conditioning:
            raw_xy = b[_PELVIS, :2].astype(np.float64)
            lank_xy = b[_L_ANK, :2].astype(np.float64)
            rank_xy = b[_R_ANK, :2].astype(np.float64)
            kl = float(_knee_bend_np(b[_L_HIP], b[_L_KNEE], b[_L_ANK]))
            kr = float(_knee_bend_np(b[_R_HIP], b[_R_KNEE], b[_R_ANK]))
            if not self._vel_init:
                self._vel_init = True
                self._prev_vel_stamp = stamp_ns
                self._raw_pelvis_xy = raw_xy.copy()
                self._cond_pelvis_xy = raw_xy.copy()
                self._prev_lank_xy = lank_xy.copy()
                self._prev_rank_xy = rank_xy.copy()
                self._prev_kl, self._prev_kr = kl, kr
                self._v_xy_filt = np.zeros(2, dtype=np.float64)
            else:
                v_pel = (raw_xy - self._raw_pelvis_xy) / dt_src
                v_lank = (lank_xy - self._prev_lank_xy) / dt_src
                v_rank = (rank_xy - self._prev_rank_xy) / dt_src
                dkl = abs(kl - self._prev_kl) / dt_src
                dkr = abs(kr - self._prev_kr) / dt_src
                z_l = float(b[_L_ANK, 2] - floor)
                z_r = float(b[_R_ANK, 2] - floor)
                z_min = min(z_l, z_r)
                w_l = float(np.exp(-40.0 * (z_l - z_min)))
                w_r = float(np.exp(-40.0 * (z_r - z_min)))
                v_stance = (w_l * v_lank + w_r * v_rank) / max(w_l + w_r, 1e-6)
                v_anc = v_pel - v_stance
                c_contact = float(np.clip((0.16 - z_min) / 0.08, 0.0, 1.0))
                spd_raw = float(np.linalg.norm(v_pel))
                dz_lr = abs(z_l - z_r)
                walk_from_spd = float(np.clip((spd_raw - 0.18) / 0.22, 0.0, 1.0))
                walk_from_step = float(np.clip((dz_lr - 0.030) / 0.045, 0.0, 1.0))
                walk_act = max(walk_from_spd, walk_from_step)
                beta_eff = (1.0 - walk_act) * self.vel_stance_beta + walk_act * self.vel_stance_beta_walk
                beta = beta_eff * c_contact
                v_mix = (1.0 - beta) * v_pel + beta * v_anc
                spd = float(np.linalg.norm(v_mix))
                both_planted = abs(z_l - z_r) < 0.025 and z_min < 0.09 and max(dkl, dkr) < 0.25
                if (both_planted and spd < 0.08) or spd <= self.vel_deadband_lo:
                    v_db = np.zeros(2, dtype=np.float64)
                    if both_planted and spd < 0.08:
                        self._v_xy_filt *= 0.5
                elif spd < self.vel_deadband_hi:
                    gain = (spd - self.vel_deadband_lo) / max(self.vel_deadband_hi - self.vel_deadband_lo, 1e-5)
                    v_db = v_mix * gain
                else:
                    v_db = v_mix
                a_vel = 1.0 - float(np.exp(-dt_src / max(self.vel_ema_tau_s, 1e-3)))
                v_target = (1.0 - a_vel) * self._v_xy_filt + a_vel * v_db
                dv = v_target - self._v_xy_filt
                max_dv = self.vel_max_accel * dt_src
                dv_nrm = float(np.linalg.norm(dv))
                if dv_nrm > max_dv:
                    dv = dv * (max_dv / dv_nrm)
                self._v_xy_filt = self._v_xy_filt + dv
                self._cond_pelvis_xy = self._cond_pelvis_xy + self._v_xy_filt * dt_src
                self._prev_vel_stamp = stamp_ns
                self._raw_pelvis_xy = raw_xy.copy()
                self._prev_lank_xy = lank_xy.copy()
                self._prev_rank_xy = rank_xy.copy()
                self._prev_kl, self._prev_kr = kl, kr
            shift_xy = (self._cond_pelvis_xy - raw_xy).astype(np.float32)
            b[:, 0] += shift_xy[0]
            b[:, 1] += shift_xy[1]

        self._cond_frames += 1
        return rot.astype(np.float32), b.astype(np.float32)

    def push_sample(self, sample: dict, *, arrival_ns: int | None = None, allow_sequence_skip: bool = True) -> list[SMPLTickV7]:
        try:
            session, generation = sample["session_id"], sample["calibration_id"]
            sequence, stamp = sample["sequence"], sample["source_ns"]
            if (
                not isinstance(session, str)
                or not session
                or any(type(v) is not int for v in (generation, sequence, stamp))
                or generation < 0
                or min(sequence, stamp) <= 0
            ):
                raise ValueError("Invalid FGP frame identity or timestamp")
            identity = session, generation
            if arrival_ns is not None and self.last_arrival_ns is not None:
                if arrival_ns - self.last_arrival_ns > self.timeout_ns:
                    self.invalidate("arrival_timeout")
            if identity == self.identity:
                if sequence <= self.last_sequence:
                    return []
                if stamp <= self.last_source_ns:
                    raise ValueError("Non-increasing FGP source timestamp")
            joints = np.asarray(sample["joints_m"], dtype=np.float32)
            pose = np.asarray(sample["pose_mat"], dtype=np.float32)
            floor = float(sample["floor_y_m"])
            if joints.shape != (24, 3) or pose.shape != (24, 3, 3):
                raise ValueError("Unexpected SMPL24 shape")
            root = pose[0]
            if not (np.isfinite(joints).all() and np.isfinite(root).all() and np.isfinite(floor)):
                raise ValueError("Nonfinite SMPL data")
            if np.max(np.abs(root.T @ root - np.eye(3))) > 0.02 or np.linalg.det(root) < 0.98:
                raise ValueError("Invalid pelvis rotation")
            body = joints[SMPL_TRACKED] @ FGP_TO_Q1.T
            if any(np.linalg.norm(body[b] - body[a]) < 1e-4 for a, b in BONE_PAIRS):
                raise ValueError("Degenerate SMPL bone")
            l_leg = 0.5 * (
                float(np.linalg.norm(body[_L_KNEE] - body[_L_HIP]))
                + float(np.linalg.norm(body[_L_ANK] - body[_L_KNEE]))
                + float(np.linalg.norm(body[_R_KNEE] - body[_R_HIP]))
                + float(np.linalg.norm(body[_R_ANK] - body[_R_KNEE]))
            )
            bone_height = float(np.clip(l_leg / 0.858, 0.85, 1.05))
        except (IndexError, KeyError, TypeError, ValueError, OverflowError):
            self.invalidate("invalid_frame")
            self.events["rejected_frames"] += 1
            return []

        if identity != self.identity:
            self.invalidate("session_or_calibration_changed")
            self.identity = identity
            self.height = self.fixed_height if self.fixed_height is not None else bone_height
        elif (not allow_sequence_skip and sequence != self.last_sequence + 1) or stamp - self.last_source_ns > self.timeout_ns:
            self.invalidate("source_gap")

        self.last_sequence, self.last_source_ns = sequence, stamp
        self.last_arrival_ns = arrival_ns
        self.events["accepted_frames"] += 1

        eff_stamp = self._pll_clock(stamp, sequence)
        rotation = FGP_TO_Q1 @ root @ FGP_TO_Q1.T
        if (
            self.enable_tilt_debias
            or self.enable_vel_conditioning
            or self.pose_ema_tau_s > 0.0
            or self.joint_ema_tau_s > 0.0
            or self.max_yaw_rate_rad_s > 0.0
            or self.min_ankle_sep_m > 0.0
        ):
            rotation, body = self._condition_sample(rotation, body, floor, eff_stamp)

        if self.previous is None:
            self.segment += 1
            self.next_tick_ns = eff_stamp
            self.origin = np.array([body[0, 0], body[0, 1], floor], dtype=np.float32)
            self.heading = _yaw_mat_np(rotation).T

        body = (body - self.origin) @ self.heading.T
        quat = _mat_to_quat_wxyz_np(self.heading @ rotation)
        old_stamp, old_body, old_quat = self.previous or (eff_stamp - self.period_ns, body, quat)
        self.previous = eff_stamp, body, quat

        assert self.height is not None
        scale_q1 = np.float32(Q1_NOMINAL_PELVIS_Z / self.height)

        ticks: list[SMPLTickV7] = []
        steps_emitted = 0
        while self.next_tick_ns <= eff_stamp and steps_emitted < self.max_interp_steps:
            tick_ns = self.next_tick_ns
            self.next_tick_ns += self.period_ns
            weight = (tick_ns - old_stamp) / (eff_stamp - old_stamp)
            body_at_tick = (old_body + weight * (body - old_body)) * scale_q1
            root_at_tick = _interpolate_rotation_np(old_quat, quat, weight)
            self.history.append((body_at_tick.astype(np.float32), root_at_tick.astype(np.float32)))
            steps_emitted += 1
            if len(self.history) >= 10:
                bodies = np.stack([h[0] for h in self.history])
                roots = np.stack([h[1] for h in self.history])
                feat_630 = build_fgp_630d_np(bodies, roots, len(bodies) - 1, num_frames=10, dt=self.dt, h_nom=Q1_NOMINAL_PELVIS_Z)
                root_xy = body_at_tick[0, :2].astype(np.float32)
                ticks.append(SMPLTickV7(self.segment, tick_ns, feat_630, root_xy, root_at_tick, body_at_tick))
        rb14_v4, Rp_v4, Rt_v4, ll_v4 = parse_fgp_frame(sample)
        self.v4_pipe.push_raw(eff_stamp * 1e-9, rb14_v4, Rp_v4, Rt_v4, ll_v4)
        self._v4_dirty = True
        if not self.lazy_v4_ik:
            snap_res = self.v4_pipe.extract_snapshot(smooth=True, solve_ik=True)
            if snap_res is not None:
                snap_v4, _ = snap_res
                self._last_v4_snap = snap_v4
                self._last_v4_root_R = (snap_v4.R_w[0] if snap_v4.R_w is not None else snap_v4.Rp_w[0]).astype(np.float32).copy()
                self._v4_dirty = False
            if ticks and self._last_v4_snap is not None:
                for _tk in ticks:
                    _tk.v4_snap = self._last_v4_snap
                    _tk.v4_root_R = None if self._last_v4_root_R is None else self._last_v4_root_R.copy()
        if self.next_tick_ns <= eff_stamp:
            self.next_tick_ns = eff_stamp + self.period_ns
        return ticks

    def ensure_v4_snapshot(self) -> tuple[V4PreviewSnapshot | None, np.ndarray | None]:
        if self._v4_dirty or self._last_v4_snap is None:
            snap_res = self.v4_pipe.extract_snapshot(smooth=True, solve_ik=True)
            if snap_res is not None:
                snap_v4, _ = snap_res
                self._last_v4_snap = snap_v4
                self._last_v4_root_R = (
                    snap_v4.R_w[0] if snap_v4.R_w is not None else snap_v4.Rp_w[0]
                ).astype(np.float32).copy()
                self._v4_dirty = False
        return self._last_v4_snap, self._last_v4_root_R


@dataclass(frozen=True)
class FGPQueuedTickV7:
    tick: SMPLTickV7
    arrival_ns: int


FGPQueuedTick = FGPQueuedTickV7


def _decay_tick_motion_v7(
    tick: SMPLTickV7,
    hold_step: int,
    decay: float = 0.75,
    decay_start_step: int = 3,
) -> SMPLTickV7:
    """Shift causal 10-frame 630D FGP history forward; decay velocities only after transient jitter."""
    if int(hold_step) < int(decay_start_step):
        return SMPLTickV7(
            segment=tick.segment,
            stamp_ns=tick.stamp_ns,
            feat_630=np.asarray(tick.feat_630, dtype=np.float32).copy(),
            root_xy=tick.root_xy.copy(),
            root_rotation=tick.root_rotation.copy(),
            body_q1=tick.body_q1.copy(),
            v4_snap=tick.v4_snap,
            v4_root_R=None if tick.v4_root_R is None else np.asarray(tick.v4_root_R, dtype=np.float32).copy(),
        )
    eff_step = int(hold_step) - int(decay_start_step) + 1
    scale = float(decay ** max(eff_step, 1))
    feat = np.asarray(tick.feat_630, dtype=np.float32)
    hist_43 = feat[:FGP_430_DIM].reshape(10, 43).copy()
    latest_43 = hist_43[-1].copy()
    latest_43[0:3] *= scale
    latest_43[10:16] *= scale
    shifted_43 = np.concatenate((hist_43[1:], latest_43[None, :]), axis=0).reshape(FGP_430_DIM)

    hist_20 = feat[FGP_430_DIM:FGP_630_DIM].reshape(10, 20).copy()
    latest_20 = hist_20[-1].copy()
    latest_20[3:9] *= scale
    latest_20[11:13] *= scale
    latest_20[17:20] *= scale
    shifted_20 = np.concatenate((hist_20[1:], latest_20[None, :]), axis=0).reshape(GAIT_200_DIM)

    shifted_630 = np.concatenate((shifted_43, shifted_20), axis=0).astype(np.float32)
    v4_snap_out = (
        None
        if tick.v4_snap is None
        else decay_v4_snapshot_np(tick.v4_snap, hold_step, decay=decay, decay_start_step=decay_start_step)
    )
    return SMPLTickV7(
        segment=tick.segment,
        stamp_ns=tick.stamp_ns,
        feat_630=shifted_630,
        root_xy=tick.root_xy.copy(),
        root_rotation=tick.root_rotation.copy(),
        body_q1=tick.body_q1.copy(),
        v4_snap=v4_snap_out,
        v4_root_R=None if tick.v4_root_R is None else np.asarray(tick.v4_root_R, dtype=np.float32).copy(),
    )


class FGPHttpSourceV7KeepAlive:
    """Poll `/api/smpl` over persistent HTTP keep-alive and emit paced 50 Hz V7 630D ticks."""

    def __init__(
        self,
        url: str,
        dt: float = 0.02,
        *,
        standing_height_m: float | None = None,
        poll_period_s: float = 0.008,
        timeout_s: float = 0.15,
        fresh_ms: float = 220.0,
        hold_grace_ms: float = 220.0,
        max_buffer_ticks: int = 3,
        hold_decay_start_step: int = 3,
        hold_decay: float = 0.75,
        queue_size: int = 24,
        on_sample: Callable[[dict], None] | None = None,
        stream_cls: type[FGPSMPLStreamV7] = FGPSMPLStreamV7,
        **stream_kwargs: Any,
    ) -> None:
        if not url.startswith(("http://", "https://")):
            raise ValueError("FGP URL must start with http:// or https://")
        if poll_period_s <= 0 or timeout_s <= 0 or fresh_ms <= 0 or queue_size < 2:
            raise ValueError("FGP polling parameters must be positive")
        if not (0.0 < float(hold_decay) <= 1.0):
            raise ValueError("hold_decay must be in (0, 1]")
        parsed = urlparse(url.rstrip("/") + "/api/smpl")
        self.url = parsed.geturl()
        self._scheme = parsed.scheme
        self._host = parsed.hostname or "127.0.0.1"
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        self._path = parsed.path or "/api/smpl"
        self._conn: http.client.HTTPConnection | None = None

        self.poll_period_s = float(poll_period_s)
        self.timeout_s = float(timeout_s)
        self.fresh_ns = int(float(fresh_ms) * 1e6)
        self.hold_grace_ns = int(float(hold_grace_ms) * 1e6)
        self.max_buffer_ticks = max(1, int(max_buffer_ticks))
        self.hold_decay_start_step = max(1, int(hold_decay_start_step))
        self.hold_decay = float(hold_decay)
        stream_kwargs.setdefault("lazy_v4_ik", True)
        self.stream = stream_cls(
            dt,
            standing_height_m=standing_height_m,
            outage_grace_ms=fresh_ms,
            **stream_kwargs,
        )
        self.queue: deque[FGPQueuedTickV7] = deque(maxlen=int(queue_size))
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.last_arrival_ns: int | None = None
        self.last_tick: FGPQueuedTickV7 | None = None
        self.hold_steps = 0
        self.dropped_ticks = 0
        self.held_ticks = 0
        self.http_errors = 0
        self.responses = 0
        self.on_sample = on_sample

    def _close_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _fetch_json(self) -> dict[str, Any]:
        if self._conn is None:
            cls = http.client.HTTPSConnection if self._scheme == "https" else http.client.HTTPConnection
            self._conn = cls(self._host, self._port, timeout=self.timeout_s)
        self._conn.request("GET", self._path, headers={"Connection": "keep-alive"})
        resp = self._conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise OSError(f"HTTP {resp.status}")
        return json.loads(body)

    def start(self) -> None:
        if self.thread is not None and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._run, name="q1_fgp_http_v7_ka", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        self._close_conn()

    def ingest(self, response: dict, arrival_ns: int | None = None) -> int:
        arrival = time.monotonic_ns() if arrival_ns is None else int(arrival_ns)
        with self.lock:
            self.responses += 1
            self.last_arrival_ns = arrival
            accepted_before = self.stream.events["accepted_frames"]
            segment = self.stream.segment
            ticks = self.stream.push_response(response, arrival)
            accepted_after = self.stream.events["accepted_frames"]
            if self.stream.previous is None or self.stream.segment != segment:
                self.queue.clear()
                self.last_tick = None
                self.hold_steps = 0
            for tick in ticks:
                if len(self.queue) == self.queue.maxlen:
                    self.queue.popleft()
                    self.dropped_ticks += 1
                self.queue.append(FGPQueuedTickV7(tick=tick, arrival_ns=arrival))
            while len(self.queue) > self.max_buffer_ticks + 1:
                self.queue.popleft()
                self.dropped_ticks += 1
        if accepted_after > accepted_before and self.on_sample is not None:
            self.on_sample(response)
        return len(ticks)

    def pop_paced(
        self,
        now_ns: int | None = None,
        *,
        solve_v4_ik: bool = True,
    ) -> tuple[FGPQueuedTickV7 | None, int, bool]:
        now = time.monotonic_ns() if now_ns is None else int(now_ns)
        with self.lock:
            dropped = 0
            while len(self.queue) > self.max_buffer_ticks:
                self.queue.popleft()
                dropped += 1
            self.dropped_ticks += dropped
            if self.queue:
                queued = self.queue.popleft()
                if solve_v4_ik and (queued.tick.v4_snap is None or getattr(self.stream, "_v4_dirty", False)):
                    snap_v4, rot_v4 = self.stream.ensure_v4_snapshot()
                    if snap_v4 is not None:
                        queued.tick.v4_snap = snap_v4
                        queued.tick.v4_root_R = None if rot_v4 is None else rot_v4.copy()
                self.last_tick = queued
                self.hold_steps = 0
                return queued, dropped, False
            if self.last_tick is not None and 0 <= now - self.last_tick.arrival_ns <= self.hold_grace_ns:
                if solve_v4_ik and (self.last_tick.tick.v4_snap is None or getattr(self.stream, "_v4_dirty", False)):
                    snap_v4, rot_v4 = self.stream.ensure_v4_snapshot()
                    if snap_v4 is not None:
                        self.last_tick.tick.v4_snap = snap_v4
                        self.last_tick.tick.v4_root_R = None if rot_v4 is None else rot_v4.copy()
                self.hold_steps += 1
                self.held_ticks += 1
                decayed = FGPQueuedTickV7(
                    tick=_decay_tick_motion_v7(
                        self.last_tick.tick,
                        self.hold_steps,
                        decay=self.hold_decay,
                        decay_start_step=self.hold_decay_start_step,
                    ),
                    arrival_ns=self.last_tick.arrival_ns,
                )
                return decayed, dropped, True
            return None, dropped, False

    def set_debias_learning(self, enabled: bool) -> None:
        with self.lock:
            self.stream.set_debias_learning(enabled)

    def reset_tilt_bias(self) -> None:
        with self.lock:
            self.stream.reset_tilt_bias()

    def get_latest(self) -> tuple[FGPQueuedTickV7 | None, int]:
        queued, dropped, _ = self.pop_paced()
        return queued, dropped

    def status(self) -> dict[str, Any]:
        now = time.monotonic_ns()
        with self.lock:
            queued = self.queue[-1] if self.queue else self.last_tick
            queue_len = len(self.queue)
            dropped = self.dropped_ticks
            held = self.held_ticks
            responses = self.responses
            http_errors = self.http_errors
            last_arrival = self.last_arrival_ns
            stream_events = dict(self.stream.events)
            source_segment = self.stream.segment
        age_ms = None if queued is None else (now - queued.arrival_ns) / 1e6
        return {
            "url": self.url,
            "thread_alive": bool(self.thread is not None and self.thread.is_alive()),
            "queue_len": queue_len,
            "responses": responses,
            "http_errors": http_errors,
            "dropped_ticks": dropped,
            "held_ticks": held,
            "last_arrival_age_ms": None if last_arrival is None else (now - last_arrival) / 1e6,
            "last_tick_age_ms": age_ms,
            "fresh": age_ms is not None and age_ms <= self.fresh_ns / 1e6,
            "stream_events": stream_events,
            "source_segment": source_segment,
        }

    def _run(self) -> None:
        next_poll = time.monotonic()
        while not self.stop_event.is_set():
            now = time.monotonic()
            if now < next_poll:
                self.stop_event.wait(next_poll - now)
                continue
            next_poll = max(next_poll + self.poll_period_s, time.monotonic())
            try:
                payload = self._fetch_json()
                self.ingest(payload)
            except (OSError, http.client.HTTPException, ValueError, TypeError, OverflowError):
                self._close_conn()
                with self.lock:
                    self.http_errors += 1
                    self.stream.invalidate("http_error")
                    self.queue.clear()
                    self.last_tick = None
                    self.hold_steps = 0
