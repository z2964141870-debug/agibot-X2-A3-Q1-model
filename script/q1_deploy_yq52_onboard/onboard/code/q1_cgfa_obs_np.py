"""Q1StandStart dependencies from the v5.2 CGFA and robot_pose module."""

from __future__ import annotations

import numpy as np

from q1_kinematics_np import (
    SOLE_LOCAL_OFFSET,
    Q1KinematicsNP,
    mat_to_6d_np,
    so3_log_np,
    yaw_mat_np,
)

class ContactGatedFootAnchorNP:
    """Bit-exact pure-NumPy CGFA estimator defaulting to non-contracting `cgfa_clipped_norm` (`g=0.96, R=0.25m`)."""

    def __init__(
        self,
        kin: Q1KinematicsNP,
        dt: float = 0.02,
        *,
        height_temp: float = 50.0,
        angvel_weight: float = 2.5,
        flat_weight: float = 6.0,
        loco_speed_thresh: float = 0.15,
        loco_speed_temp: float = 0.04,
        yaw_rate_equiv_m: float = 0.20,
        gamma_stat: float = 0.998,
        gamma_loco: float = 0.96,
        bound_m: float = 0.25,
    ):
        self.kin = kin
        self.dt = float(dt)
        self.height_temp = float(height_temp)
        self.angvel_weight = float(angvel_weight)
        self.flat_weight = float(flat_weight)
        self.loco_speed_thresh = float(loco_speed_thresh)
        self.loco_speed_temp = float(loco_speed_temp)
        self.yaw_rate_equiv_m = float(yaw_rate_equiv_m)
        self.gamma_stat = float(gamma_stat)
        self.gamma_loco = float(gamma_loco)
        self.bound_m = float(bound_m)

        self.e_world_xy = np.zeros(2, dtype=np.float32)
        self.prev_r_sole = np.zeros((2, 3), dtype=np.float32)
        self.prev_p_ref_xy = np.zeros(2, dtype=np.float32)
        self.prev_R_ref: np.ndarray | None = None
        self.v_ref_ema = 0.0
        self.initialized = False

    def compute_sole_fk(
        self,
        R_imu: np.ndarray,
        w_body: np.ndarray,
        q: np.ndarray,
        qd: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Compute left/right sole positions (2,3), rotations (2,3,3), world angvels (2,3), and lateral foot width (cm).

        IMPORTANT: `w_body` is IMU/pelvis local gyroscope angular velocity (as reported by ROS2 `sensor_msgs/Imu`).
        FK requires world-frame root angular velocity `w_world = R_imu @ w_body`.
        """
        zeros3 = np.zeros(3, dtype=np.float32)
        w_world = (R_imu @ np.asarray(w_body, dtype=np.float32)).astype(np.float32)
        body_p, body_R, _, body_w = self.kin.forward_single(zeros3, R_imu, zeros3, w_world, q, qd)
        la, ra = self.kin.left_ankle_tracked_idx, self.kin.right_ankle_tracked_idx
        r_ankles = body_p[(la, ra), :]
        R_feet = body_R[(la, ra), :, :]
        w_feet = body_w[(la, ra), :]
        r_sole = r_ankles + (R_feet @ SOLE_LOCAL_OFFSET[:, None]).squeeze(-1)

        # Heading-frame lateral foot separation (cm) for real-time narrow-stance monitoring
        heading_t = yaw_mat_np(R_imu).T
        sole_h = (heading_t @ r_sole.T).T
        foot_width_cm = float(abs(float(sole_h[0, 1] - sole_h[1, 1])) * 100.0)
        return r_sole.astype(np.float32), R_feet.astype(np.float32), w_feet.astype(np.float32), foot_width_cm

    def reset(
        self,
        R_imu: np.ndarray,
        w_body: np.ndarray,
        q: np.ndarray,
        qd: np.ndarray,
        p_ref_xy: np.ndarray,
        *,
        init_error_xy: np.ndarray | None = None,
        R_ref: np.ndarray | None = None,
    ) -> None:
        r_sole, _, _, _ = self.compute_sole_fk(R_imu, w_body, q, qd)
        self.prev_r_sole = r_sole.copy()
        self.prev_p_ref_xy = np.asarray(p_ref_xy, dtype=np.float32).copy()
        self.prev_R_ref = None if R_ref is None else np.asarray(R_ref, dtype=np.float32).copy()
        self.v_ref_ema = 0.0
        self.e_world_xy = (
            np.zeros(2, dtype=np.float32)
            if init_error_xy is None
            else np.asarray(init_error_xy, dtype=np.float32).copy()
        )
        self.initialized = True

    def step(
        self,
        R_imu: np.ndarray,
        w_body: np.ndarray,
        q: np.ndarray,
        qd: np.ndarray,
        p_ref_xy: np.ndarray,
        *,
        R_ref: np.ndarray | None = None,
        mode: str = "cgfa_clipped_norm",
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Update CGFA state and return heading-frame `obs_root_xy` (2,) + diagnostic dict."""
        p_ref_xy_f = np.asarray(p_ref_xy, dtype=np.float32)
        if mode == "zeroed":
            _, _, _, fw_cm = self.compute_sole_fk(R_imu, w_body, q, qd)
            return np.zeros(2, dtype=np.float32), {
                "gamma": 0.0,
                "w_left": 0.5,
                "e_world_norm": 0.0,
                "foot_width_cm": fw_cm,
            }

        if not self.initialized:
            self.reset(R_imu, w_body, q, qd, p_ref_xy_f, R_ref=R_ref)

        r_sole, R_feet, w_feet, fw_cm = self.compute_sole_fk(R_imu, w_body, q, qd)
        rz = r_sole[:, 2]
        dz = np.maximum(rz - float(np.min(rz)), 0.0)
        foot_w_mag = np.linalg.norm(w_feet, axis=-1)
        foot_up_z = np.minimum(R_feet[:, 2, 2], 1.0)
        tilt_pen = np.maximum(1.0 - foot_up_z, 0.0)
        logits = -self.height_temp * dz - self.angvel_weight * foot_w_mag - self.flat_weight * tilt_pen
        logits_shift = logits - float(np.max(logits))
        exp_l = np.exp(logits_shift)
        weights = (exp_l / float(np.sum(exp_l))).astype(np.float32)

        dr_xy = r_sole[:, :2] - self.prev_r_sole[:, :2]
        dp_fk_xy = -np.sum(weights[:, None] * dr_xy, axis=0)

        dp_ref_xy = p_ref_xy_f - self.prev_p_ref_xy
        v_inst = float(np.linalg.norm(dp_ref_xy)) / self.dt
        if R_ref is not None:
            R_ref_f = np.asarray(R_ref, dtype=np.float32)
            if self.prev_R_ref is None:
                self.prev_R_ref = R_ref_f.copy()
            d_R = R_ref_f @ self.prev_R_ref.T
            yaw_rate = abs(float(np.arctan2(float(d_R[1, 0]), float(d_R[0, 0])))) / self.dt
            v_inst += self.yaw_rate_equiv_m * yaw_rate
            self.prev_R_ref = R_ref_f.copy()

        self.v_ref_ema = 0.7 * self.v_ref_ema + 0.3 * v_inst
        alpha_loco = float(1.0 / (1.0 + np.exp(-(self.v_ref_ema - self.loco_speed_thresh) / self.loco_speed_temp)))
        gamma = (1.0 - alpha_loco) * self.gamma_stat + alpha_loco * self.gamma_loco

        if mode == "cgfa_clipped_norm":
            raw_e = gamma * self.e_world_xy + dp_ref_xy - dp_fk_xy
            nrm = max(float(np.linalg.norm(raw_e)), 1e-8)
            e_next = raw_e * (self.bound_m / nrm) if nrm > self.bound_m else raw_e
        elif mode == "cgfa_unbounded":
            e_next = gamma * self.e_world_xy + dp_ref_xy - dp_fk_xy
        elif mode == "unfiltered_odom":
            gamma = 1.0
            e_next = self.e_world_xy + dp_ref_xy - dp_fk_xy
        else:
            raise ValueError(f"Unsupported deploy CGFA mode {mode!r}; use 'cgfa_clipped_norm'")

        self.prev_r_sole = r_sole.copy()
        self.prev_p_ref_xy = p_ref_xy_f.copy()
        self.e_world_xy = e_next.astype(np.float32)

        heading_t = yaw_mat_np(R_imu).T
        e3 = np.array([self.e_world_xy[0], self.e_world_xy[1], 0.0], dtype=np.float32)
        obs_root_xy = (heading_t @ e3)[:2].astype(np.float32)
        return obs_root_xy, {
            "gamma": float(gamma),
            "w_left": float(weights[0]),
            "e_world_norm": float(np.linalg.norm(self.e_world_xy)),
            "foot_width_cm": fw_cm,
        }


def build_obs_80_np(
    *,
    q: np.ndarray,
    qd: np.ndarray,
    default_q: np.ndarray,
    R_imu: np.ndarray,
    w_body: np.ndarray,
    a_prev: np.ndarray,
    R_ref: np.ndarray,
    cgfa_exy: np.ndarray,
    xi_joint_offset: np.ndarray | None = None,
) -> np.ndarray:
    """Construct exact 80-D policy observation matching `unisupermimic` `MDP.obs(..., observation_mode='root_xy')`.

    Layout:
      [0:22]  joint_pos - default_q - default_offset
      [22:44] joint_vel (rad/s)
      [44:47] root_angular_velocity_body (w_body in pelvis IMU frame, rad/s)
      [47:50] projected_gravity_body (-R_imu[2, :], upright = [0, 0, -1])
      [50:72] previous_action ((q_tgt_safe - default_q) / action_scale)
      [72:78] mat_to_6d(R_imu^T @ R_ref) (row-major first 2 columns)
      [78:80] cgfa_exy (heading-frame root XY anchor error, m)
    """
    offset = np.zeros(22, dtype=np.float32) if xi_joint_offset is None else np.asarray(xi_joint_offset, dtype=np.float32)
    q_rel = np.asarray(q, dtype=np.float32) - np.asarray(default_q, dtype=np.float32) - offset
    qd_f = np.asarray(qd, dtype=np.float32)
    w_b = np.asarray(w_body, dtype=np.float32)
    grav = -np.asarray(R_imu, dtype=np.float32)[2, :]
    a_p = np.asarray(a_prev, dtype=np.float32)
    rel_rot_6d = mat_to_6d_np(np.asarray(R_imu, dtype=np.float32).T @ np.asarray(R_ref, dtype=np.float32))
    exy = np.asarray(cgfa_exy, dtype=np.float32)
    obs = np.concatenate((q_rel, qd_f, w_b, grav, a_p, rel_rot_6d, exy), axis=0).astype(np.float32)
    if obs.shape != (80,):
        raise ValueError(f"Expected obs_80 shape (80,), got {obs.shape}")
    return obs


# ---------------------------------------------------------------------------
# Pure-NumPy 0ms Causal 4-Modality Feature Builders (bit-exact with PyTorch)
# ---------------------------------------------------------------------------


def _window_indices(num_total: int, f_idx: int, num_frames: int = 10) -> tuple[int, np.ndarray, np.ndarray]:
    f_now = int(np.clip(f_idx, 0, num_total - 1))
    offsets = np.arange(-(num_frames - 1), 1, dtype=np.int64)
    hist_f = np.clip(f_now + offsets, 0, num_total - 1)
    prev_f = np.clip(hist_f - 1, 0, num_total - 1)
    return f_now, hist_f, prev_f


def build_robot_pose_590_np(
    root_p: np.ndarray,
    root_R: np.ndarray,
    q: np.ndarray,
    f_idx: int,
    *,
    dt: float = 0.02,
    num_frames: int = 10,
) -> np.ndarray:
    """Build 590D (10 x 59) causal `robot_pose` input matching `build_causal_history_goal(..., latest_offset=0)`."""
    f_now, hist_f, prev_f = _window_indices(len(root_p), f_idx, num_frames)
    heading_t = yaw_mat_np(root_R[f_now]).T  # (3, 3)

    p_hist, p_prev = root_p[hist_f], root_p[prev_f]
    R_hist, R_prev = root_R[hist_f], root_R[prev_f]
    q_hist, q_prev = q[hist_f], q[prev_f]

    v_world = (p_hist - p_prev) / dt
    w_world = so3_log_np(R_hist @ np.swapaxes(R_prev, -1, -2)) / dt
    qd_causal = (q_hist - q_prev) / dt

    R_hist_t = np.swapaxes(R_hist, -1, -2)
    v_local = (R_hist_t @ v_world[..., None]).squeeze(-1)
    w_local = (R_hist_t @ w_world[..., None]).squeeze(-1)

    pos_delta = (heading_t[None, :, :] @ (p_hist - root_p[f_now][None, :])[..., None]).squeeze(-1)
    rot_6d = mat_to_6d_np(heading_t[None, :, :] @ R_hist)

    feat = np.concatenate((pos_delta, rot_6d, v_local, w_local, q_hist, qd_causal * 0.1), axis=-1)
    return feat.reshape(-1).astype(np.float32)
