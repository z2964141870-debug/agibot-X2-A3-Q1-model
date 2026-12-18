"""ctypes wrapper around strict IEEE-754 libyq52_fast_math.so."""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

import yq52_pure_np_frontend as fe

_LIB_PATH = Path(__file__).resolve().with_name("libyq52_fast_math.so")
_F32_PTR = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
_I32_PTR = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")


class FastMath:
    """In-process singleton wrapping C++17 kinematics/obs/goal/feedback/bridge."""

    def __init__(self, lib_path: Path = _LIB_PATH) -> None:
        if not lib_path.is_file():
            raise FileNotFoundError(
                f"Missing compiled C++ fast-math library {lib_path}; run bash onboard/build_fast_math.sh"
            )
        lib = ctypes.CDLL(str(lib_path))
        self.lib = lib

        lib.yq52_init_kin.argtypes = [
            _I32_PTR, _I32_PTR, _F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR,
            _I32_PTR, _I32_PTR, _I32_PTR, _F32_PTR,
            _F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int32,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ]
        lib.yq52_init_kin.restype = ctypes.c_int

        lib.yq52_fk14_canonical.argtypes = [_F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR]
        lib.yq52_fk14_canonical.restype = ctypes.c_int

        lib.yq52_infer_pre.argtypes = [
            _F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR,
            _F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR,
            _F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR,
        ]
        lib.yq52_infer_pre.restype = ctypes.c_int

        lib.yq52_apply_bridge.argtypes = [
            _F32_PTR, _F32_PTR, _F32_PTR, _F32_PTR, ctypes.c_void_p, ctypes.c_int64,
            _F32_PTR, _F32_PTR, _F32_PTR,
        ]
        lib.yq52_apply_bridge.restype = ctypes.c_int

        fk_parent = np.asarray(fe._FK_PARENT, dtype=np.int32)
        joint_idx = np.asarray(fe._JOINT_IDX, dtype=np.int32)
        assert len(fk_parent) == 26 and len(joint_idx) == 26
        off_p = np.ascontiguousarray(fe._OFF_P, dtype=np.float32)
        off_r = np.ascontiguousarray(fe._OFF_R, dtype=np.float32)
        axes = np.ascontiguousarray(fe._AXES, dtype=np.float32)
        tpose_inv14 = np.ascontiguousarray(fe._TPOSE_INV14, dtype=np.float32)
        r_tpose_ank = np.ascontiguousarray(fe.R_TPOSE14[list(fe.ANKLES_2)], dtype=np.float32)
        tracked14 = np.asarray(fe.TRACKED_14, dtype=np.int32)
        ankles2 = np.asarray(fe.ANKLES_2, dtype=np.int32)
        endpoints4 = np.asarray(fe.ENDPOINTS_4, dtype=np.int32)
        foot_spheres = np.ascontiguousarray(fe.FOOT_SPHERES_NP, dtype=np.float32)

        rc = lib.yq52_init_kin(
            fk_parent, joint_idx, off_p, off_r, axes, tpose_inv14, r_tpose_ank,
            tracked14, ankles2, endpoints4, foot_spheres,
            np.ascontiguousarray(fe.DEFAULT_Q_NP, dtype=np.float32),
            np.ascontiguousarray(fe.STATIC_LO_NP, dtype=np.float32),
            np.ascontiguousarray(fe.STATIC_HI_NP, dtype=np.float32),
            np.ascontiguousarray(fe.KP_NP, dtype=np.float32),
            np.ascontiguousarray(fe.KD_NP, dtype=np.float32),
            np.ascontiguousarray(fe.EFF_NP, dtype=np.float32),
            ctypes.c_float(float(fe.ACTION_SCALE)),
            ctypes.c_float(float(fe.ACTION_CLIP)),
            ctypes.c_float(float(fe.BRIDGE_SLEW_RAD)),
            ctypes.c_int32(int(fe.BRIDGE_ENGAGE_STEPS)),
            ctypes.c_float(float(fe.CTRL_HZ)),
            ctypes.c_float(float(fe.CTRL_DT)),
            ctypes.c_float(float(fe.CGFA_GAMMA_LOCO)),
            ctypes.c_float(float(fe.CGFA_BOUND_M)),
            ctypes.c_float(float(fe.Q1_FOOT_SPHERE_RADIUS_M)),
        )
        if rc != 0:
            raise RuntimeError(f"yq52_init_kin failed rc={rc}")

    def fk14_canonical(self, root_p: np.ndarray, root_R: np.ndarray, q: np.ndarray):
        bp = np.empty((14, 3), dtype=np.float32)
        bR = np.empty((14, 3, 3), dtype=np.float32)
        gaps = np.empty(2, dtype=np.float32)
        rc = self.lib.yq52_fk14_canonical(
            np.ascontiguousarray(root_p, dtype=np.float32),
            np.ascontiguousarray(root_R, dtype=np.float32),
            np.ascontiguousarray(q, dtype=np.float32),
            bp,
            bR,
            gaps,
        )
        if rc != 0:
            raise RuntimeError(f"yq52_fk14_canonical failed rc={rc}")
        return bp, bR, gaps

    def infer_pre(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        omega: np.ndarray,
        robot_R: np.ndarray,
        prev_action: np.ndarray,
        w_q: np.ndarray,
        w_p: np.ndarray,
        w_R: np.ndarray,
        w_c: np.ndarray,
        w_bp: np.ndarray,
        w_bR: np.ndarray,
        w_age: np.ndarray,
        w_trust: np.ndarray,
        e_sess: np.ndarray,
        out_obs72: np.ndarray,
        out_goal610: np.ndarray,
        out_fb166: np.ndarray,
    ) -> None:
        rc = self.lib.yq52_infer_pre(
            q, qd, omega, robot_R, prev_action,
            w_q, w_p, w_R, w_c, w_bp, w_bR, w_age, w_trust,
            e_sess, out_obs72, out_goal610, out_fb166,
        )
        if rc != 0:
            raise RuntimeError(f"yq52_infer_pre failed rc={rc}")

    def apply_bridge(
        self,
        a_raw: np.ndarray,
        q_m: np.ndarray,
        qd_m: np.ndarray,
        u_prev: np.ndarray,
        q_init: np.ndarray | None,
        age_step: int,
        out_u: np.ndarray,
        out_a: np.ndarray,
        out_excess: np.ndarray,
    ) -> None:
        q_init_ptr = np.ascontiguousarray(q_init, dtype=np.float32).ctypes.data if q_init is not None else 0
        rc = self.lib.yq52_apply_bridge(
            np.ascontiguousarray(a_raw, dtype=np.float32),
            np.ascontiguousarray(q_m, dtype=np.float32),
            np.ascontiguousarray(qd_m, dtype=np.float32),
            np.ascontiguousarray(u_prev, dtype=np.float32),
            q_init_ptr,
            ctypes.c_int64(int(age_step)),
            out_u,
            out_a,
            out_excess,
        )
        if rc != 0:
            raise RuntimeError(f"yq52_apply_bridge failed rc={rc}")


_FAST: FastMath | None = None


def get_fast_math() -> FastMath:
    global _FAST
    if _FAST is None:
        _FAST = FastMath()
    return _FAST
