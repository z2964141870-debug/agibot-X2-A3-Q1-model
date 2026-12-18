"""50 Hz onboard actor & fast-math C++ acceleration for Q1 (RK3576 & x86_64)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort

from q1_fgp_smpl import interpolate_rotation
from q1_kinematics_np import Q1KinematicsNP, TRACKED_BODIES, mat_to_quat_wxyz
from q1_stand_start import project_stand_target
from yq52_fast_math import get_fast_math
import yq52_pure_np_frontend as fe


@dataclass(frozen=True)
class Feedback:
    R: np.ndarray
    omega: np.ndarray
    q: np.ndarray
    qd: np.ndarray
    stamp_ns: int
    imu_s: float
    joint_s: float
    effort: np.ndarray | None = None
    header: object = None


def default_ort_threads() -> int:
    # 1T avoids multi-thread barrier stalls when sharing A72 cores with Q1's RR 80 / HAL camera threads.
    return 1


def configure_policy_rt(cpu_id: int = 7, rr_prio: int = 60) -> None:
    """Pin the calling 50 Hz policy thread to a dedicated A72 core with SCHED_RR (best-effort)."""
    if platform.machine() != "aarch64" or (os.cpu_count() or 0) < 8:
        return
    try:
        os.sched_setaffinity(0, {int(cpu_id)})
    except (AttributeError, OSError, PermissionError):
        pass
    try:
        os.sched_setscheduler(0, os.SCHED_RR, os.sched_param(int(rr_prio)))
    except (AttributeError, OSError, PermissionError):
        pass


def prefer_performance_cores():
    """Pin policy process to big P-cores on x86_64; on ARM64 only apply explicit RK3576_CPU_CORE override."""
    try:
        allowed = os.sched_getaffinity(0)
        if platform.machine() == "aarch64":
            override = os.environ.get("RK3576_CPU_CORE", "").strip()
            if override:
                cores = set()
                for field in override.split(","):
                    lo, _, hi = field.partition("-")
                    cores.update(range(int(lo), int(hi or lo) + 1))
                if cores & allowed and not allowed <= cores:
                    os.sched_setaffinity(0, cores & allowed)
            return
        core_list = Path("/sys/devices/cpu_core/cpus")
        if not core_list.is_file():
            return
        cores = set()
        for field in core_list.read_text().strip().split(","):
            lo, _, hi = field.partition("-")
            cores.update(range(int(lo), int(hi or lo) + 1))
        if cores & allowed and not allowed <= cores:
            os.sched_setaffinity(0, cores & allowed)
    except (AttributeError, OSError, ValueError):
        return


def cpu_session(onnx: Path, *, threads: int | None = None):
    nt = default_ort_threads() if threads is None else int(threads)
    options = ort.SessionOptions()
    options.intra_op_num_threads = nt
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx), options, providers=["CPUExecutionProvider"])
    expected_yq = [("obs_history", [10, 72]), ("goal610", [610]), ("feedback166", [166])]
    expected_v52 = [("obs_history", [10, 72]), ("motion_goal_530", [530])]
    got_in = [(t.name, t.shape[1:]) for t in session.get_inputs()]
    got_out = [(t.name, t.shape[1:]) for t in session.get_outputs()]
    if got_in not in (expected_yq, expected_v52) or got_out != [("action", [22])]:
        raise ValueError(f"Incorrect policy tensor contract, got inputs={got_in} outputs={got_out}")
    for tensors in (session.get_inputs(), session.get_outputs()):
        if any(t.type != "tensor(float)" or (isinstance(t.shape[0], int) and t.shape[0] != 1) for t in tensors):
            raise ValueError("Policy tensors must be float32 with dynamic or unit batch")
    return session


from q1_ik_pure_np import _so3_exp as _v52_so3_exp64, _so3_log as _v52_so3_log64


def _v52_yaw_mat(R: np.ndarray) -> np.ndarray:
    fx = float(R[0, 0])
    fy = float(R[1, 0])
    inv = 1.0 / math.sqrt(fx * fx + fy * fy + 1e-9)
    c = fx * inv
    s = fy * inv
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _v52_clamp_r_ref(R_win10: np.ndarray, max_tilt_rad: float = 0.5585) -> np.ndarray:
    """Bit-exact fast port of morphmimic_v4_runtime_np.clamp_r_ref_live_np (>32 deg tilt guardrail)."""
    # Fast skip only when worst-case tilt arccos(R[2,2]) is guaranteed below max_tilt_rad
    cos_safe = max(0.96, math.cos(0.80 * max_tilt_rad))
    if float(np.min(R_win10[:, 2, 2])) >= cos_safe:
        return R_win10
    out = R_win10.copy()
    for k in range(10):
        Rk = out[k]
        if float(Rk[2, 2]) >= cos_safe:
            continue
        Rk64 = Rk.astype(np.float64)
        Ry = _v52_yaw_mat(Rk).astype(np.float64)
        Rt = Ry.T @ Rk64
        w = _v52_so3_log64(Rt)
        ang = float(np.linalg.norm(w))
        if ang > max_tilt_rad:
            out[k] = (Ry @ _v52_so3_exp64(w * (max_tilt_rad / max(ang, 1e-9)))).astype(np.float32)
    return out


def build_v52_motion_goal530_from_window11(
    w: fe.FeasibleWindow11,
    robot_R: np.ndarray,
    out_530: np.ndarray,
    *,
    max_tilt_rad: float = 0.5585,
) -> None:
    """Bit-exact v5.2 530D motion goal from 11-frame window [t-1, t..t+9] (smooth=True, dt=0.02)."""
    q_ext = np.asarray(w.q, dtype=np.float32)   # (11, 22)
    p_ext = np.asarray(w.p, dtype=np.float32)   # (11, 3)

    # Zero-phase 3-tap [0.25, 0.50, 0.25] binomial smoother without pad concat allocation
    q_sm = np.empty_like(q_ext)
    q_sm[0] = 0.75 * q_ext[0] + 0.25 * q_ext[1]
    q_sm[1:-1] = 0.25 * q_ext[:-2] + 0.50 * q_ext[1:-1] + 0.25 * q_ext[2:]
    q_sm[-1] = 0.25 * q_ext[-2] + 0.75 * q_ext[-1]

    p_sm = np.empty_like(p_ext)
    p_sm[0] = 0.75 * p_ext[0] + 0.25 * p_ext[1]
    p_sm[1:-1] = 0.25 * p_ext[:-2] + 0.50 * p_ext[1:-1] + 0.25 * p_ext[2:]
    p_sm[-1] = 0.25 * p_ext[-2] + 0.75 * p_ext[-1]

    # Exact match to np.gradient(q_sm, 0.02, axis=0)[1:] * 0.1
    qd_w = np.empty((10, 22), dtype=np.float32)
    qd_w[:9] = (q_sm[2:] - q_sm[:-2]) * np.float32(25.0)
    qd_w[9] = (q_sm[10] - q_sm[9]) * np.float32(50.0)
    np.clip(qd_w, -10.0, 10.0, out=qd_w)
    qd_w *= np.float32(0.1)

    q_w = q_sm[1:]
    p_w = p_sm[1:]
    R_w = _v52_clamp_r_ref(np.asarray(w.R[1:], dtype=np.float32), max_tilt_rad=max_tilt_rad)

    h0 = _v52_yaw_mat(R_w[0])
    dp_h = (p_w - p_w[0:1]) @ h0
    rel_R = np.asarray(robot_R, dtype=np.float32).T @ R_w  # broadcasts (3,3) @ (10,3,3) -> (10,3,3)

    out_view = out_530.reshape(10, 53)
    out_view[:, 0:22] = q_w
    out_view[:, 22:44] = qd_w
    out_view[:, 44:46] = dp_h[:, :2]
    out_view[:, 46:47] = p_w[:, 2:3]
    out_view[:, 47:53] = rel_R[:, :, :2].reshape(10, 6)


def stand_kinematics():
    data = json.loads((Path(__file__).resolve().parents[1] / "config/q1_kin_params.json").read_text())
    if tuple(data["joint_names"]) != tuple(fe.Q1_JOINT_NAMES):
        raise ValueError("Inconsistent Q1 joint order")
    return Q1KinematicsNP(dict(data, body_names=data["bodies"], off_quat_wxyz=data["off_q_wxyz"],
                               nominal_root_height=float(fe.STAND_POSE_Q1.p[2]),
                               tracked_idx=[data["bodies"].index(name) for name in TRACKED_BODIES]))


def _fast_yaw_mat(R: np.ndarray) -> np.ndarray:
    """Scalar float32 port of `fe.yaw_mat_np` eliminating per-tick NumPy stack allocations."""
    m00 = float(R[0, 0]); m01 = float(R[0, 1]); m02 = float(R[0, 2])
    m10 = float(R[1, 0]); m11 = float(R[1, 1]); m12 = float(R[1, 2])
    m20 = float(R[2, 0]); m21 = float(R[2, 1]); m22 = float(R[2, 2])

    qw = 0.5 * math.sqrt(max(1.0 + m00 + m11 + m22, 0.0) + 1e-12)
    qx = 0.5 * math.sqrt(max(1.0 + m00 - m11 - m22, 0.0) + 1e-12)
    qy = 0.5 * math.sqrt(max(1.0 - m00 + m11 - m22, 0.0) + 1e-12)
    qz = 0.5 * math.sqrt(max(1.0 - m00 - m11 + m22, 0.0) + 1e-12)

    if qw >= qx and qw >= qy and qw >= qz:
        s4 = 4.0 * qw
        q0, q1, q2, q3 = qw, (m21 - m12) / s4, (m02 - m20) / s4, (m10 - m01) / s4
    elif qx >= qy and qx >= qz:
        s4 = 4.0 * qx
        q0, q1, q2, q3 = (m21 - m12) / s4, qx, (m01 + m10) / s4, (m02 + m20) / s4
    elif qy >= qz:
        s4 = 4.0 * qy
        q0, q1, q2, q3 = (m02 - m20) / s4, (m01 + m10) / s4, qy, (m12 + m21) / s4
    else:
        s4 = 4.0 * qz
        q0, q1, q2, q3 = (m10 - m01) / s4, (m02 + m20) / s4, (m12 + m21) / s4, qz

    qn = max(math.sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3), 1e-8)
    qw_u = q0 / qn
    qz_u = q3 / qn
    den_pol = qw_u * qw_u + qz_u * qz_u
    r_xy_sq = m20 * m20 + m21 * m21
    if m22 < 0.0 and (r_xy_sq < 1e-12 or den_pol < 1e-12):
        n_fb = math.sqrt(m00 * m00 + m10 * m10 + 1e-16)
        if n_fb >= 1e-5:
            c = m00 / n_fb
            s = m10 / n_fb
        else:
            c, s = 1.0, 0.0
    else:
        safe_pol = max(den_pol, 1e-20)
        c = (qw_u * qw_u - qz_u * qz_u) / safe_pol
        s = (2.0 * qw_u * qz_u) / safe_pol

    return np.array(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


class FastFeasibleFIFO11:
    """Pre-allocated contiguous 11-frame FIFO eliminating per-tick np.stack allocations."""

    def __init__(self) -> None:
        self._buf: deque[fe.ProjectedPoseQ1] = deque(maxlen=fe.REF_WINDOW_FRAMES)
        n = fe.REF_WINDOW_FRAMES
        self._q = np.empty((n, 22), dtype=np.float32)
        self._p = np.empty((n, 3), dtype=np.float32)
        self._R = np.empty((n, 3, 3), dtype=np.float32)
        self._bp = np.empty((n, 14, 3), dtype=np.float32)
        self._bR = np.empty((n, 14, 3, 3), dtype=np.float32)
        self._c = np.empty((n, 2), dtype=np.float32)
        self._age = np.empty(n, dtype=np.float32)
        self._trust = np.empty(n, dtype=np.float32)

    def clear(self) -> None:
        self._buf.clear()

    def push(self, pose: fe.ProjectedPoseQ1, *, session_epoch: int = 0) -> fe.FeasibleWindow11:
        if not self._buf:
            for _ in range(fe.REF_WINDOW_FRAMES):
                self._buf.append(pose)
            self._q[:] = pose.q
            self._p[:] = pose.p
            self._R[:] = pose.R
            self._bp[:] = pose.body_p14
            self._bR[:] = pose.body_R14
            self._c[:] = pose.contact
            self._age[:] = pose.age_s
            self._trust[:] = pose.trust
        else:
            self._buf.append(pose)
            self._q[:-1] = self._q[1:]
            self._q[-1] = pose.q
            self._p[:-1] = self._p[1:]
            self._p[-1] = pose.p
            self._R[:-1] = self._R[1:]
            self._R[-1] = pose.R
            self._bp[:-1] = self._bp[1:]
            self._bp[-1] = pose.body_p14
            self._bR[:-1] = self._bR[1:]
            self._bR[-1] = pose.body_R14
            self._c[:-1] = self._c[1:]
            self._c[-1] = pose.contact
            self._age[:-1] = self._age[1:]
            self._age[-1] = pose.age_s
            self._trust[:-1] = self._trust[1:]
            self._trust[-1] = pose.trust
        return fe.FeasibleWindow11(
            q=self._q,
            p=self._p,
            R=self._R,
            body_p14=self._bp,
            body_R14=self._bR,
            contact=self._c,
            age_s=self._age,
            trust=self._trust,
            frames=tuple(self._buf),
            session_epoch=int(session_epoch),
        )


class FastModeReferences(fe.ModeReferences):
    """ModeReferences accelerated via C++17 fk14_canonical, FastFeasibleFIFO11, and _fast_yaw_mat."""

    def __init__(self, fast_math):
        self.fifo = FastFeasibleFIFO11()
        self.fast = fast_math
        self.last = None
        self.mode = "stand_hold"
        self.xy = np.zeros(2, np.float32)
        self.start = None
        self.blend_step = 0

    def next_window(self, mode, robot_R, pico_pose=None):
        if mode != self.mode:
            if self.last is None:
                raise RuntimeError("Must initialize in stand_hold")
            self.mode = mode
            self.blend_step = 0
            self.start = self.last
            self.xy = self.last.p[:2].copy()
            if mode in ("pico_tracker", "human_smpl"):
                self.heading = _fast_yaw_mat(self.last.R) @ _fast_yaw_mat(pico_pose.R).T
                self.origin = pico_pose.p[:2].copy()

        if mode in ("pico_tracker", "human_smpl"):
            raw = pico_pose
            H = self.heading
            xy = self.xy - H[:2, :2] @ self.origin
        elif mode == "stand_hold":
            raw = replace(fe.STAND_POSE_Q1, age_s=0.0, trust=1.0)
            H, xy = _fast_yaw_mat(robot_R), self.xy
        else:
            raise ValueError(f"Unknown mode {mode}")
        translation = np.array([*xy, 0.0], dtype=np.float32)
        pose = replace(
            raw,
            p=H @ raw.p + translation,
            R=H @ raw.R,
            body_p14=raw.body_p14 @ H.T + translation,
            body_R14=H @ raw.body_R14,
        )
        if self.start is not None:
            self.blend_step += 1
            t = self.blend_step / 10.0
            u = t * t * (3.0 - 2.0 * t)
            a = self.start
            if self.blend_step == 10:
                self.start = None
            else:
                pose = replace(
                    pose,
                    p=a.p + u * (pose.p - a.p),
                    contact=a.contact + u * (pose.contact - a.contact),
                )
                pose = self.from_joints(pose, fe.slerp_np(a.R, pose.R, u), a.q + u * (pose.q - a.q))
        return self.push(pose)

    def from_joints(self, pose, rotation, joints, *, ground=False):
        p = np.asarray(pose.p, dtype=np.float32).copy()
        rot32 = np.asarray(rotation, dtype=np.float32)
        q32 = np.asarray(joints, dtype=np.float32)
        bp, br, gaps = self.fast.fk14_canonical(p, rot32, q32)
        if ground:
            dz = float(gaps.min())
            bp[:, 2] -= dz
            p[2] -= dz
            gaps = (gaps - np.float32(dz)).astype(np.float32)
        return replace(
            pose,
            p=p,
            R=rot32,
            q=q32,
            body_p14=bp,
            body_R14=br,
            age_s=0.0 if ground else pose.age_s,
            trust=1.0 if ground else pose.trust,
            diag=replace(pose.diag, proj_sole_min_gap_m=gaps),
        )


class FastStandStart:
    """Fast C++-accelerated stand startup mathematically matching Q1StandStart without unused v5.2 obs overhead."""

    def __init__(self, controller, q, rotation, standing_q, *, transition_s=0.6, goal_rotation=None, max_step=0.2):
        if not np.isfinite(transition_s) or transition_s <= 0:
            raise ValueError("Standing transition duration must be positive and finite")
        self.controller = controller
        self.dt = controller.cfg["dt_s"]
        if not 0 < max_step <= 0.2:
            raise ValueError("Maximum target step must be positive and at most 0.2 rad")
        self.max_step = max_step
        self.target_q = np.asarray(standing_q, dtype=np.float32)
        if self.target_q.shape != controller.default_q.shape or not np.isfinite(self.target_q).all():
            raise ValueError("Standing reference must contain one finite angle per joint")
        if np.any((self.target_q < controller.q_lo) | (self.target_q > controller.q_hi)):
            raise ValueError("Standing reference exceeds configured joint limits")
        initial_excess = np.maximum(controller.q_lo - q, q - controller.q_hi)
        if float(np.max(initial_excess)) > 0.2:
            raise ValueError("Initial posture is too far outside configured joint limits")

        self.transition_ticks = int(np.ceil(transition_s / self.dt))
        self.step_index = 0
        self.stable_ticks = 0
        self.previous = q.copy()
        target_rotation = _fast_yaw_mat(rotation) if goal_rotation is None else goal_rotation
        q_start = mat_to_quat_wxyz(rotation)
        q_end = mat_to_quat_wxyz(target_rotation)

        ticks = np.arange(self.transition_ticks + controller.hist_len + 1)
        progress = 0.5 * (1.0 - np.cos(np.pi * np.clip(ticks * self.dt / transition_s, 0, 1)))
        self.reference_rotations = np.stack([interpolate_rotation(q_start, q_end, x) for x in progress])
        self.reference_joints = (q[None] + progress[:, None] * (self.target_q - q)[None]).astype(np.float32)
        self.controller.reset(q)

    def step(self, rotation, omega, q, qd):
        if not (np.isfinite(q).all() and np.isfinite(qd).all() and np.isfinite(omega).all() and np.isfinite(rotation).all()):
            raise ValueError("Nonfinite StandStart observation")
        frame = min(self.step_index, len(self.reference_rotations) - 1)
        R_ref = self.reference_rotations[frame]
        q_ref = self.reference_joints[frame]
        pose = self.controller.references.from_joints(fe.STAND_POSE_Q1, R_ref, q_ref, ground=True)
        desired = self.controller._infer(self.controller.references.push(pose))
        target = project_stand_target(self.controller, desired, q, qd, self.previous, max_step=self.max_step)

        tilt = float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1.0, 1.0))))
        tracking_error = float(np.max(np.abs(q - q_ref)))
        projection = float(np.max(np.abs(target - desired)))
        estimated_pd = self.controller.kp * (target - q) - self.controller.kd * qd
        controller_ready = np.isfinite(target).all() and np.isfinite(estimated_pd).all()
        stable_now = (
            self.step_index >= self.transition_ticks
            and tilt < 8.0
            and np.linalg.norm(omega) < 0.5
            and np.max(np.abs(qd)) < 1.0
            and tracking_error < 0.25
        )
        self.stable_ticks = self.stable_ticks + 1 if stable_now else 0
        result = {
            "target_step_rad": float(np.max(np.abs(target - self.previous))),
            "target_projection_rad": projection,
            "target_error_rad": float(np.max(np.abs(target - q))),
            "peak_estimated_pd_nm": float(np.max(np.abs(estimated_pd))),
            "tilt_deg": tilt,
            "stand_reference_error_rad": tracking_error,
            "controller_ready": bool(controller_ready),
            "load_release_ready": self.stable_ticks * self.dt >= 0.2,
            "posture_ready": self.stable_ticks * self.dt >= 0.2,
        }
        self.previous = target
        self.step_index += 1
        return target, result


class Policy:
    """One actor, one history, one C++ fast-math kernel, and one actuator state."""

    kp, kd, eff = fe.KP_NP, fe.KD_NP, fe.EFF_NP
    q_lo, q_hi, default_q = fe.Q_LO_NP, fe.Q_HI_NP, fe.DEFAULT_Q_NP
    hist_len, action_scale = 10, 0.5
    cfg = {"dt_s": 0.020, "joint_names": fe.Q1_JOINT_NAMES}

    def __init__(self, onnx, stand_start, com_support_guard, *, threads: int | None = None,
                 vel_ema_alpha: float = 1.0, target_ema_alpha: float = 1.0,
                 v52_max_tilt_rad: float = 0.5585):
        if not (0.0 < vel_ema_alpha <= 1.0 and 0.0 < target_ema_alpha <= 1.0):
            raise ValueError("EMA alphas must be in (0, 1]")
        self.vel_ema_alpha = vel_ema_alpha
        self.target_ema_alpha = target_ema_alpha
        self.v52_max_tilt_rad = float(v52_max_tilt_rad)
        self._reset_ema()
        self.fast = get_fast_math()
        self.session = cpu_session(onnx, threads=threads)
        self.history = np.empty((1, self.hist_len, 72), np.float32)
        self.references = FastModeReferences(self.fast)
        self.guard = fe.CoMSupportGuard() if com_support_guard else None
        self.standing_up = stand_start
        self.starter = None
        self.kin = None
        self.initial = None
        self.ticks = 0
        self.ort_ms = None
        self.stand_status = {}
        self.error_xy = np.zeros(2, np.float32)

        # Pre-allocated contiguous C++ I/O buffers
        self.is_v52_goal530 = ([t.name for t in self.session.get_inputs()] == ["obs_history", "motion_goal_530"])
        self._obs_buf = np.empty(72, np.float32)
        self._goal_buf = np.empty((1, 610), np.float32)
        self._goal530_buf = np.empty((1, 530), np.float32)
        self._fb_buf = np.empty((1, 166), np.float32)
        self._u_sent = np.empty(22, np.float32)
        self._a_sent = np.empty(22, np.float32)
        self._pd_excess = np.empty(22, np.float32)
        self._prev_act = np.empty(22, np.float32)
        if self.is_v52_goal530:
            self._inputs = {"obs_history": self.history, "motion_goal_530": self._goal530_buf}
        else:
            self._inputs = {"obs_history": self.history, "goal610": self._goal_buf, "feedback166": self._fb_buf}

    def _reset_ema(self):
        self._qd_obs_ema = self._omega_obs_ema = self._q_req_ema = None

    def reset(self, q):
        self._reset_ema()
        self.initial = np.ascontiguousarray(q, dtype=np.float32).copy()

    def warmup(self, n: int = 3) -> None:
        """Warm ORT CPUExecutionProvider buffers & pages before starting the live 50 Hz loop."""
        self.history.fill(0.0)
        self._goal_buf.fill(0.0)
        self._goal530_buf.fill(0.0)
        self._fb_buf.fill(0.0)
        for _ in range(int(n)):
            self.session.run(["action"], self._inputs)

    def step(self, obs, goal, q, qd, *, modality):
        if modality != "robot_pose" or not np.isfinite(obs).all():
            raise ValueError("Invalid StandStart observation")
        q_ref = goal.reshape(self.hist_len, 59)[-1, 15:37]
        frame = min(self.starter.step_index, len(self.starter.reference_rotations) - 1)
        R_ref = self.starter.reference_rotations[frame]
        pose = self.references.from_joints(fe.STAND_POSE_Q1, R_ref, q_ref, ground=True)
        target = self._infer(self.references.push(pose))
        return target, self.kp * (target - q) - self.kd * qd, self.telemetry

    def evaluate(self, fb, previous, mode, pico_pose):
        self.fb, self.previous = fb, previous
        if self.initial is None:
            self.reset(fb.q)
            if self.standing_up:
                self.starter = FastStandStart(self, fb.q, fb.R, fe.STAND_POSE_Q1.q)
        if self.standing_up:
            target, self.stand_status = self.starter.step(fb.R, fb.omega, fb.q, fb.qd)
            if self.stand_status["posture_ready"]:
                self.standing_up = False
                self._reset_ema()
        else:
            if mode != self.references.mode:
                self._q_req_ema = None
            window = self.references.next_window(mode, fb.R, pico_pose)
            target = self._infer(window)
        self.ticks += 1
        return target

    def _infer(self, window):
        fb = self.fb
        np.clip((self.previous - self.default_q) / self.action_scale, -4.0, 4.0, out=self._prev_act)
        w = self.guard.window11(window) if self.guard is not None else window

        # Only the actor sees filtered velocities. PD projection uses the measured qd.
        qd_obs, om_obs = fb.qd, fb.omega
        a = self.vel_ema_alpha
        if a < 1.0:
            if self._qd_obs_ema is None:
                qd_obs, om_obs = qd_obs.copy(), om_obs.copy()
            else:
                qd_obs = a * qd_obs + (1.0 - a) * self._qd_obs_ema
                om_obs = a * om_obs + (1.0 - a) * self._omega_obs_ema
            self._qd_obs_ema, self._omega_obs_ema = qd_obs, om_obs

        self.fast.infer_pre(
            np.ascontiguousarray(fb.q, np.float32),
            np.ascontiguousarray(qd_obs, np.float32),
            np.ascontiguousarray(om_obs, np.float32),
            np.ascontiguousarray(fb.R, np.float32),
            self._prev_act,
            np.ascontiguousarray(w.q, np.float32),
            np.ascontiguousarray(w.p, np.float32),
            np.ascontiguousarray(w.R, np.float32),
            np.ascontiguousarray(w.contact, np.float32),
            np.ascontiguousarray(w.body_p14, np.float32),
            np.ascontiguousarray(w.body_R14, np.float32),
            np.ascontiguousarray(w.age_s, np.float32),
            np.ascontiguousarray(w.trust, np.float32),
            self.error_xy,
            self._obs_buf,
            self._goal_buf[0],
            self._fb_buf[0],
        )
        if not self.ticks:
            self.history[0, :] = self._obs_buf
        else:
            self.history[0, :-1] = self.history[0, 1:]
            self.history[0, -1] = self._obs_buf

        if self.is_v52_goal530:
            build_v52_motion_goal530_from_window11(
                w, fb.R, self._goal530_buf[0], max_tilt_rad=self.v52_max_tilt_rad,
            )
            if not (np.isfinite(self.history).all() and np.isfinite(self._goal530_buf).all()):
                raise ValueError("Nonfinite v5.2 policy input")
        elif not (np.isfinite(self.history).all() and np.isfinite(self._goal_buf).all() and np.isfinite(self._fb_buf).all()):
            raise ValueError("Nonfinite YQ policy input")
        start = perf_counter_ns()
        action, = self.session.run(["action"], self._inputs)
        self.ort_ms = (perf_counter_ns() - start) / 1e6
        if action.shape != (1, 22) or action.dtype != np.float32 or not np.isfinite(action).all():
            raise ValueError("Malformed policy output")
        self.raw = action[0]
        a_for_bridge = self.raw
        b = self.target_ema_alpha
        if b < 1.0:
            q_req = self.default_q + self.action_scale * np.clip(self.raw, -4.0, 4.0)
            if self._q_req_ema is not None:
                q_req = b * q_req + (1.0 - b) * self._q_req_ema
            self._q_req_ema = q_req
            a_for_bridge = np.clip((q_req - self.default_q) / self.action_scale, -4.0, 4.0)
        self.fast.apply_bridge(
            a_for_bridge,
            fb.q,
            fb.qd,
            self.previous,
            self.initial,
            self.ticks,
            self._u_sent,
            self._a_sent,
            self._pd_excess,
        )
        target = self._u_sent.copy()
        self.telemetry = {"final_pd_excess_nm": self._pd_excess.copy()}
        return target
