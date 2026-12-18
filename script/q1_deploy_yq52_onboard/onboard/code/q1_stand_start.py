"""Pure V2b startup from a measured joint pose to an upright reference."""

from __future__ import annotations

import numpy as np

from q1_cgfa_obs_np import ContactGatedFootAnchorNP, build_obs_80_np, build_robot_pose_590_np
from q1_fgp_smpl import interpolate_rotation
from q1_kinematics_np import mat_to_quat_wxyz, yaw_mat_np


def project_stand_target(controller, desired, q, qd, previous, *, max_step=0.2):
    """Constrain the actual target, including the effects of estimated PD torque."""
    if not all(np.isfinite(values).all() for values in (desired, q, qd, previous)):
        raise ValueError("Nonfinite target or feedback")
    torque_low = q + (controller.kd * qd - controller.eff) / controller.kp
    torque_high = q + (controller.kd * qd + controller.eff) / controller.kp
    lower = np.maximum.reduce([controller.q_lo, torque_low, previous - max_step])
    upper = np.minimum.reduce([controller.q_hi, torque_high, previous + max_step])
    if np.any(lower > upper):
        names = controller.cfg["joint_names"]
        joints = ", ".join(names[i] for i in np.flatnonzero(lower > upper))
        raise ValueError(f"No feasible target for {joints}")
    return np.clip(desired, lower, upper)


class Q1StandStart:
    def __init__(
        self, controller, kin, q, rotation, standing_q, *, transition_s=0.6,
        goal_rotation=None, cgfa_mode="cgfa_clipped_norm", max_step=0.2,
    ):
        if not np.isfinite(transition_s) or transition_s <= 0:
            raise ValueError("Standing transition duration must be positive and finite")
        self.controller = controller
        self.dt = controller.cfg["dt_s"]
        self.cgfa = ContactGatedFootAnchorNP(kin, dt=self.dt)
        self.cgfa_mode = cgfa_mode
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
        self.root_xy = np.zeros(2, dtype=np.float32)
        target_rotation = yaw_mat_np(rotation) if goal_rotation is None else goal_rotation
        q_start = mat_to_quat_wxyz(rotation)
        q_end = mat_to_quat_wxyz(target_rotation)

        ticks = np.arange(self.transition_ticks + controller.hist_len + 1)
        progress = 0.5 * (1.0 - np.cos(np.pi * np.clip(ticks * self.dt / transition_s, 0, 1)))
        self.reference_rotations = np.stack([interpolate_rotation(q_start, q_end, x) for x in progress])
        self.reference_joints = q[None] + progress[:, None] * (self.target_q - q)[None]
        positions = np.zeros((len(ticks), 3), dtype=np.float32)
        self.goals = [
            build_robot_pose_590_np(
                positions, self.reference_rotations, self.reference_joints, frame,
                dt=self.dt, num_frames=controller.hist_len,
            )
            for frame in range(len(ticks))
        ]
        self.controller.reset(q)

    def step(self, rotation, omega, q, qd):
        frame = min(self.step_index, len(self.goals) - 1)
        reference = self.reference_rotations[frame]
        foot_error, _ = self.cgfa.step(
            rotation, omega, q, qd, self.root_xy, R_ref=reference, mode=self.cgfa_mode,
        )
        previous_action = (self.previous - self.controller.default_q) / self.controller.action_scale
        obs = build_obs_80_np(
            q=q, qd=qd, default_q=self.controller.default_q, R_imu=rotation, w_body=omega,
            a_prev=previous_action, R_ref=reference, cgfa_exy=foot_error,
        )
        if not np.isfinite(obs).all():
            raise ValueError("Nonfinite observation")
        desired, _, _ = self.controller.step(obs, self.goals[frame], q, qd, modality="robot_pose")
        target = project_stand_target(
            self.controller, desired, q, qd, self.previous, max_step=self.max_step,
        )

        tilt = float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1.0, 1.0))))
        tracking_error = float(np.max(np.abs(q - self.reference_joints[frame])))
        projection = float(np.max(np.abs(target - desired)))
        # This reports posture readiness only. Actual foot contact and load are external measurements.
        estimated_pd = self.controller.kp * (target - q) - self.controller.kd * qd
        controller_ready = np.isfinite(target).all() and np.isfinite(estimated_pd).all()
        stable_now = (
            self.step_index >= self.transition_ticks and tilt < 8.0
            and np.linalg.norm(omega) < 0.5 and np.max(np.abs(qd)) < 1.0
            and tracking_error < 0.25
        )
        self.stable_ticks = self.stable_ticks + 1 if stable_now else 0
        result = {
            "target_step_rad": float(np.max(np.abs(target - self.previous))),
            "target_projection_rad": projection,
            "target_error_rad": float(np.max(np.abs(target - q))),
            "peak_estimated_pd_nm": float(np.max(np.abs(
                self.controller.kp * (target - q) - self.controller.kd * qd,
            ))),
            "tilt_deg": tilt,
            "stand_reference_error_rad": tracking_error,
            "controller_ready": bool(controller_ready),
            "load_release_ready": self.stable_ticks * self.dt >= 0.2,
            "posture_ready": self.stable_ticks * self.dt >= 0.2,
        }
        self.previous = target
        self.step_index += 1
        return target, result
