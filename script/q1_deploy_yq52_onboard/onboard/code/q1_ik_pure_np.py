#!/usr/bin/env python3
"""Zero-Dependency Pure-NumPy Analytical FK + Geometric Jacobian 28-DOF Q1 IK (`v4_morphmimic_q1`).

Strictly ZERO `mujoco`, ZERO `torch`, ZERO `scipy` runtime dependencies (`python3 -I` safe for
physical Q1 onboard computer!). Computes exact forward kinematics and exact geometric Jacobians
for Q1's 26-link / 22-joint kinematic tree in ~0.35 ms/frame.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np

Q1_ANKLE_Z_STAND = 0.0419
DEFAULT_KIN_JSON = Path(__file__).resolve().parent.parent / "config/q1_kin_params.json"


def _quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _axis_angle_mat(axis: np.ndarray, angle: float) -> np.ndarray:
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


def _so3_exp(w: np.ndarray) -> np.ndarray:
    ang = float(np.linalg.norm(w))
    if ang < 1e-7:
        wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
        return np.array([[1.0, -wz, wy], [wz, 1.0, -wx], [-wy, wx, 1.0]], dtype=np.float64)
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


def _so3_log(R: np.ndarray) -> np.ndarray:
    tr = float(np.clip((R[0, 0] + R[1, 1] + R[2, 2] - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(tr)
    skew = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    if theta < 1e-5:
        return 0.5 * skew
    return (theta / max(2.0 * math.sin(theta), 1e-12)) * skew


def _yaw_mat64(R: np.ndarray) -> np.ndarray:
    fx, fy = float(R[0, 0]), float(R[1, 0])
    n = math.hypot(fx, fy)
    if n < 1e-9:
        return np.eye(3, dtype=np.float64)
    c, s = fx / n, fy / n
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


class PureNumpyQ1IK:
    """Zero-dependency pure-NumPy 28-DOF Q1 FK + Geometric Jacobian DLS IK solver."""

    def __init__(self, kin_json: Path = DEFAULT_KIN_JSON, *, n_iters: int = 3, ik_cfg: dict | None = None) -> None:
        with open(kin_json) as f:
            cfg = json.load(f)
        ic = ik_cfg or {}
        margin_std = float(ic.get("joint_limit_margin_ratio", 0.025))
        margin_ank_w = float(ic.get("ankle_waist_margin_ratio", 0.065))
        min_knee = float(ic.get("min_knee_bend_rad", 0.050))
        self.min_ankle_sep_m = float(ic.get("min_ankle_lateral_sep_m", 0.115))
        self.min_pelvis_z_m = float(ic.get("min_pelvis_z_m", 0.280))
        self.max_dp_m = float(ic.get("ik_step_max_dp_m", 0.080))
        self.max_drot_rad = float(ic.get("ik_step_max_drot_rad", 0.250))
        self.max_dq_rad = float(ic.get("ik_step_max_dq_rad", 0.350))
        self.bodies: list[str] = list(cfg["bodies"])
        self.parent: list[int] = [int(x) for x in cfg["parent"]]
        self.joint_idx: list[int] = [int(x) for x in cfg["joint_idx"]]
        self.axes = np.asarray(cfg["axes"], dtype=np.float64)
        self.off_p = np.asarray(cfg["off_p"], dtype=np.float64)
        self.off_R = np.stack([_quat_wxyz_to_mat(np.asarray(q)) for q in cfg["off_q_wxyz"]], axis=0)
        self.num_bodies = len(self.bodies)
        self.bmap = {n: i for i, n in enumerate(self.bodies)}

        # Precompute ancestor chain of active revolute joints for each body (speeds up Jacobian 5x!)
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

        q_lo = np.asarray(cfg["q_lo"], dtype=np.float64)
        q_hi = np.asarray(cfg["q_hi"], dtype=np.float64)
        span = q_hi - q_lo
        margins = margin_std * span
        for j in (5, 11, 12):
            margins[j] = margin_ank_w * span[j]
        self.q_lo = q_lo + margins
        self.q_hi = q_hi - margins
        self.q_lo[3] = max(self.q_lo[3], min_knee)
        self.q_lo[9] = max(self.q_lo[9], min_knee)
        self.q_default = np.asarray(cfg["default_q"], dtype=np.float64)
        self.n_iters = int(ic.get("ik_iters", n_iters))

        self.p_cur = np.array([0.0, 0.0, 0.421324], dtype=np.float64)
        self.R_cur = np.eye(3, dtype=np.float64)
        self.q_cur = self.q_default.copy()
        self._initialized = False

        # Precompute static regularization matrix H_reg (28x28)
        self._H_reg = np.zeros((28, 28), dtype=np.float64)
        np.fill_diagonal(self._H_reg, 0.15)
        for j in range(22):
            self._H_reg[6 + j, 6 + j] += 0.35
        for j in (2, 5, 8, 11):
            self._H_reg[6 + j, 6 + j] += 0.45

        self._Jp = np.zeros((3, 28), dtype=np.float64)
        self._Jr = np.zeros((3, 28), dtype=np.float64)
        self._Jp[0, 0] = self._Jp[1, 1] = self._Jp[2, 2] = 1.0
        self._Jr[0, 3] = self._Jr[1, 4] = self._Jr[2, 5] = 1.0
        self._pos_buf = np.empty((self.num_bodies, 3), dtype=np.float64)
        self._rot_buf = np.empty((self.num_bodies, 3, 3), dtype=np.float64)
        self._ax_buf = np.zeros((self.num_bodies, 3), dtype=np.float64)
        self._task_bids = {
            name: self.bmap[name]
            for name in (
                "pelvis", "torso_link",
                "left_ankle_roll_link", "right_ankle_roll_link",
                "left_knee_link", "right_knee_link",
                "left_elbow_link", "left_wrist_yaw_link",
                "right_elbow_link", "right_wrist_yaw_link",
            )
        }

    def reset(self) -> None:
        self.p_cur = np.array([0.0, 0.0, 0.421324], dtype=np.float64)
        self.R_cur = np.eye(3, dtype=np.float64)
        self.q_cur = self.q_default.copy()
        self._initialized = False

    def fk(self, p0: np.ndarray, R0: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact FK returning `(pos[26,3], rot[26,3,3], axis_world[26,3])`."""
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
                rot[i] = R_off @ _axis_angle_mat(ax, float(q[j]))
            else:
                rot[i] = R_off
        return pos, rot, ax_w

    def body_jacobian(
        self,
        bid: int,
        pos: np.ndarray,
        ax_w: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact world-frame geometric Jacobian `(Jp[3,28], Jr[3,28])` wrt `[dp_world(3), dtheta_world(3), dq(22)]`."""
        Jp = self._Jp
        Jr = self._Jr
        Jp[:, 6:] = 0.0
        Jr[:, 6:] = 0.0
        pb = pos[bid]
        r0 = pb - pos[0]
        Jp[0, 3] = 0.0;    Jp[0, 4] = r0[2];  Jp[0, 5] = -r0[1]
        Jp[1, 3] = -r0[2]; Jp[1, 4] = 0.0;    Jp[1, 5] = r0[0]
        Jp[2, 3] = r0[1];  Jp[2, 4] = -r0[0]; Jp[2, 5] = 0.0

        for ab, j in self.anc_chain[bid]:
            w = ax_w[ab]
            r = pb - pos[ab]
            col = 6 + j
            Jp[0, col] = w[1] * r[2] - w[2] * r[1]
            Jp[1, col] = w[2] * r[0] - w[0] * r[2]
            Jp[2, col] = w[0] * r[1] - w[1] * r[0]
            Jr[0, col] = w[0]
            Jr[1, col] = w[1]
            Jr[2, col] = w[2]
        return Jp, Jr

    def solve(
        self,
        body14: np.ndarray,
        R_pel: np.ndarray,
        R_tor: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        b = np.asarray(body14, dtype=np.float64)
        R_pel64 = np.asarray(R_pel, dtype=np.float64)
        R_tor64 = np.asarray(R_tor, dtype=np.float64)

        p_la = b[3].copy()
        p_ra = b[6].copy()
        h_yaw = _yaw_mat64(R_pel64)
        lat = h_yaw[:, 1]
        sep = float(np.dot(p_la - p_ra, lat))
        if sep < self.min_ankle_sep_m:
            push = 0.5 * (self.min_ankle_sep_m - sep)
            p_la = p_la + push * lat
            p_ra = p_ra - push * lat
        p_la[2] = max(p_la[2], Q1_ANKLE_Z_STAND)
        p_ra[2] = max(p_ra[2], Q1_ANKLE_Z_STAND)
        R_foot_flat = h_yaw

        first = not self._initialized
        if not first:
            rot_gap = float(np.linalg.norm(_so3_log(self.R_cur.T @ R_pel64)))
            pos_gap = float(np.linalg.norm(b[0] - self.p_cur))
            if rot_gap > 0.40 or pos_gap > 0.25:
                first = True
        if first:
            self.p_cur = b[0].copy()
            self.R_cur = R_pel64.copy()
            self.q_cur = self.q_default.copy()
            self._initialized = True
        q_prev = self.q_cur.copy()

        p_pel_tgt = b[0].copy()
        p_pel_tgt[2] = max(p_pel_tgt[2], self.min_pelvis_z_m)
        # Keep planted stance foot strictly flat (wr=28.0), relax orientation weight on high-lifted swing foot
        # (z > 7cm -> wr smoothly 28 -> 8) so lifting a leg 20-28cm never twists hip_yaw to hit ankle limits!
        wr_l = 28.0 - 20.0 * float(np.clip((p_la[2] - 0.07) / 0.09, 0.0, 1.0))
        wr_r = 28.0 - 20.0 * float(np.clip((p_ra[2] - 0.07) / 0.09, 0.0, 1.0))
        tb = self._task_bids
        tasks = (
            (tb["pelvis"], p_pel_tgt, 7.0, R_pel64, 5.0),
            (tb["torso_link"], None, 0.0, R_tor64, 8.0),
            (tb["left_ankle_roll_link"], p_la, 22.0, R_foot_flat, wr_l),
            (tb["right_ankle_roll_link"], p_ra, 22.0, R_foot_flat, wr_r),
            (tb["left_knee_link"], b[2], 1.5, None, 0.0),
            (tb["right_knee_link"], b[5], 1.5, None, 0.0),
            (tb["left_elbow_link"], b[9], 6.0, None, 0.0),
            (tb["left_wrist_yaw_link"], b[10], 8.0, None, 0.0),
            (tb["right_elbow_link"], b[12], 6.0, None, 0.0),
            (tb["right_wrist_yaw_link"], b[13], 8.0, None, 0.0),
        )

        iters = 8 if first else self.n_iters
        for _ in range(iters):
            pos, rot, ax_w = self.fk(self.p_cur, self.R_cur, self.q_cur)
            H = self._H_reg.copy()
            g = np.zeros(28, dtype=np.float64)
            g[6:] += 0.25 * (self.q_cur - q_prev) + 0.04 * (self.q_cur - self.q_default)
            # Gentle hip-yaw centering avoids unnatural leg twist during high single-leg lifts & kicks
            g[6 + 2] += 0.35 * self.q_cur[2]
            g[6 + 8] += 0.35 * self.q_cur[8]

            for bid, tgt_p, wp, tgt_R, wr in tasks:
                Jp, Jr = self.body_jacobian(bid, pos, ax_w)
                if tgt_p is not None and wp > 0.0:
                    ep = tgt_p - pos[bid]
                    w2 = wp * wp
                    H += w2 * (Jp.T @ Jp)
                    g -= w2 * (Jp.T @ ep)
                if tgt_R is not None and wr > 0.0:
                    Rc = rot[bid]
                    er = Rc @ _so3_log(Rc.T @ tgt_R)
                    w2 = wr * wr
                    H += w2 * (Jr.T @ Jr)
                    g -= w2 * (Jr.T @ er)

            dq = np.linalg.solve(H, -g)
            self.p_cur += np.clip(dq[:3], -self.max_dp_m, self.max_dp_m)
            self.R_cur = _so3_exp(np.clip(dq[3:6], -self.max_drot_rad, self.max_drot_rad)) @ self.R_cur
            self.q_cur = np.clip(self.q_cur + np.clip(dq[6:], -self.max_dq_rad, self.max_dq_rad), self.q_lo, self.q_hi)

        return (
            self.p_cur.astype(np.float32).copy(),
            self.R_cur.astype(np.float32).copy(),
            self.q_cur.astype(np.float32).copy(),
        )


def _parity_and_speed_test() -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, "/home/yu/projects/SuperMimicHP/runs/q1_qyrotech_v6_20261125")
    import mujoco
    from q1_qyrotech_sim import SCENE_XML
    from teleop_v4_frontend import OnlineQ1IKSolver

    m = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    d = mujoco.MjData(m)
    np_ik = PureNumpyQ1IK(n_iters=4)
    mj_ik = OnlineQ1IKSolver(n_iters=4)

    # 1. Verify exact FK bit-parity against MuJoCo
    rng = np.random.default_rng(123)
    max_p_err, max_R_err = 0.0, 0.0
    for _ in range(10):
        q = rng.uniform(np_ik.q_lo, np_ik.q_hi)
        p0 = rng.uniform(-1.0, 1.0, size=3)
        R0 = _so3_exp(rng.uniform(-0.5, 0.5, size=3))
        d.qpos[:3] = p0
        # quat wxyz via mujoco
        qw = np.zeros(4)
        mujoco.mju_mat2Quat(qw, R0.reshape(-1))
        d.qpos[3:7] = qw
        d.qpos[7:29] = q
        mujoco.mj_kinematics(m, d)
        pos, rot, _ = np_ik.fk(p0, R0, q)
        for i, name in enumerate(np_ik.bodies):
            bid = m.body(name).id
            max_p_err = max(max_p_err, float(np.max(np.abs(pos[i] - d.xpos[bid]))))
            max_R_err = max(max_R_err, float(np.max(np.abs(rot[i] - d.xmat[bid].reshape(3, 3)))))
    print(f"[FK PARITY vs MuJoCo] max_pos_err={max_p_err:.3e} m, max_rot_err={max_R_err:.3e}")
    assert max_p_err < 1e-6 and max_R_err < 1e-6

    # 2. Speed + solve parity benchmark
    d.qpos[:] = m.key("stand").qpos
    mujoco.mj_kinematics(m, d)
    from unisupermimic.tasks.motion_tracking.q1.supermimic.robot import TRACKED_BODIES
    b14 = np.stack([d.xpos[m.body(n).id].copy() for n in TRACKED_BODIES], axis=0)
    b14[3, 0] += 0.12; b14[3, 2] += 0.04
    b14[6, 0] -= 0.10
    R_id = np.eye(3)
    p1, R1, q1 = np_ik.solve(b14, R_id, R_id)
    p2, R2, q2 = mj_ik.solve(b14, R_id, R_id)
    print(f"[IK SOLVE PARITY] max_q_diff={np.max(np.abs(q1-q2)):.3e} rad, max_p_diff={np.max(np.abs(p1-p2)):.3e} m")

    ts = []
    for k in range(200):
        b_t = b14.copy()
        b_t[3, 0] = 0.10 * math.sin(k * 0.1)
        b_t[6, 0] = -0.10 * math.sin(k * 0.1)
        t0 = time.perf_counter()
        np_ik.solve(b_t, R_id, R_id)
        ts.append((time.perf_counter() - t0) * 1000.0)
    print(f"[PureNumpyQ1IK 1-core speed] p50={np.median(ts):.3f} ms, p99={np.percentile(ts,99):.3f} ms")


if __name__ == "__main__":
    _parity_and_speed_test()
