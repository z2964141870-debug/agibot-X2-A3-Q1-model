"""864-byte binary UDP wire protocol between PC PICO frontend and Q1 onboard policy."""
from __future__ import annotations

from dataclasses import replace
import struct
import zlib

import numpy as np

WIRE_MAGIC = b"YQ52"
WIRE_VERSION = 1
HEADER_STRUCT = struct.Struct("<4sBBBBIQQI")  # 32 bytes
PAYLOAD_FLOATS = 208
PAYLOAD_BYTES = PAYLOAD_FLOATS * 4  # 832 bytes
FRAME_BYTES = HEADER_STRUCT.size + PAYLOAD_BYTES  # 864 bytes

FLAG_HAS_POSE = 1 << 0
FLAG_CALIBRATED = 1 << 1
FLAG_RECALIBRATE = 1 << 2
FLAG_POSE_CHANGED = 1 << 3
FLAG_SRC_FGP = 1 << 4

MODE_NONE = 0
MODE_STAND_HOLD = 1
MODE_PICO_TRACKER = 2
MODE_HUMAN_SMPL = 3
MODE_TO_CODE = {
    "": MODE_NONE,
    None: MODE_NONE,
    "stand_hold": MODE_STAND_HOLD,
    "pico_tracker": MODE_PICO_TRACKER,
    "human_smpl": MODE_HUMAN_SMPL,
}
CODE_TO_MODE = {
    MODE_NONE: None,
    MODE_STAND_HOLD: "stand_hold",
    MODE_PICO_TRACKER: "pico_tracker",
    MODE_HUMAN_SMPL: "human_smpl",
}

BTN_X = 1 << 0
BTN_Y = 1 << 1
BTN_A = 1 << 2
BTN_B = 1 << 3

_ZERO_PAYLOAD = np.zeros(PAYLOAD_FLOATS, dtype="<f4").tobytes()
_ZERO_CRC32 = zlib.crc32(_ZERO_PAYLOAD) & 0xFFFFFFFF
_DIAG_TEMPLATE = None


def _diag_template():
    global _DIAG_TEMPLATE
    if _DIAG_TEMPLATE is None:
        from yq52_pure_np_frontend import STAND_POSE_Q1

        _DIAG_TEMPLATE = STAND_POSE_Q1.diag
    return _DIAG_TEMPLATE


def pack_buttons_mask(buttons: dict | None) -> int:
    if not buttons:
        return 0
    return (
        (BTN_X if buttons.get("x") else 0)
        | (BTN_Y if buttons.get("y") else 0)
        | (BTN_A if buttons.get("a") else 0)
        | (BTN_B if buttons.get("b") else 0)
    )


def pack_pose_frame(
    *,
    seq: int,
    pc_tx_ns: int,
    hw_source_ns: int = 0,
    pose=None,
    calibrated: bool = False,
    recalibrate_edge: bool = False,
    pose_changed: bool = False,
    mode_req: str | int | None = None,
    buttons_mask: int = 0,
    source: str = "pico",
) -> bytes:
    """Pack a single 864-byte CRC32-protected YQ52 UDP frame."""
    if isinstance(mode_req, str) or mode_req is None:
        m_code = MODE_TO_CODE.get(mode_req, MODE_NONE)
    else:
        m_code = int(mode_req)

    flags = (
        (FLAG_CALIBRATED if calibrated else 0)
        | (FLAG_RECALIBRATE if recalibrate_edge else 0)
        | (FLAG_POSE_CHANGED if pose_changed else 0)
        | (FLAG_SRC_FGP if source == "fgp" else 0)
    )
    if pose is None:
        payload_bytes = _ZERO_PAYLOAD
        crc = _ZERO_CRC32
    else:
        flags |= FLAG_HAS_POSE
        vec = np.empty(PAYLOAD_FLOATS, dtype="<f4")
        vec[0:3] = np.asarray(pose.p, dtype=np.float32).reshape(3)
        vec[3:12] = np.asarray(pose.R, dtype=np.float32).reshape(9)
        vec[12:34] = np.asarray(pose.q, dtype=np.float32).reshape(22)
        vec[34:76] = np.asarray(pose.body_p14, dtype=np.float32).reshape(42)
        vec[76:202] = np.asarray(pose.body_R14, dtype=np.float32).reshape(126)
        vec[202:204] = np.asarray(pose.contact, dtype=np.float32).reshape(2)
        vec[204] = float(pose.age_s)
        vec[205] = float(pose.trust)
        vec[206:208] = np.asarray(pose.diag.proj_sole_min_gap_m, dtype=np.float32).reshape(2)
        if not np.isfinite(vec).all():
            raise ValueError("Nonfinite float in YQ52 wire payload")
        payload_bytes = vec.tobytes()
        crc = zlib.crc32(payload_bytes) & 0xFFFFFFFF

    header = HEADER_STRUCT.pack(
        WIRE_MAGIC,
        WIRE_VERSION,
        flags & 0xFF,
        m_code & 0xFF,
        buttons_mask & 0xFF,
        int(seq) & 0xFFFFFFFF,
        int(pc_tx_ns) & 0xFFFFFFFFFFFFFFFF,
        int(hw_source_ns) & 0xFFFFFFFFFFFFFFFF,
        crc,
    )
    return header + payload_bytes


def unpack_pose_frame(raw: bytes, *, make_pose: bool = True) -> dict | None:
    """Validate and unpack one 864-byte YQ52 UDP frame. Returns None on malformed/corrupt packet."""
    if len(raw) != FRAME_BYTES:
        return None
    magic, version, flags, m_code, btn_mask, seq, pc_tx_ns, hw_source_ns, crc = HEADER_STRUCT.unpack_from(raw, 0)
    if magic != WIRE_MAGIC or version != WIRE_VERSION:
        return None
    if (zlib.crc32(memoryview(raw)[HEADER_STRUCT.size :]) & 0xFFFFFFFF) != crc:
        return None

    has_pose = bool(flags & FLAG_HAS_POSE)
    pose = None
    if has_pose:
        vec = np.frombuffer(raw, dtype="<f4", count=PAYLOAD_FLOATS, offset=HEADER_STRUCT.size)
        if not np.isfinite(vec).all():
            return None
        if make_pose:
            from yq52_pure_np_frontend import ProjectedPoseQ1

            sole = vec[206:208].astype(np.float32, copy=True)
            age_s = float(vec[204])
            trust = float(vec[205])
            diag = replace(
                _diag_template(),
                sample_id=int(seq),
                packet_stamp_s=float(hw_source_ns) * 1e-9,
                proj_sole_min_gap_m=sole,
                trust=trust,
            )
            pose = ProjectedPoseQ1(
                p=vec[0:3].astype(np.float32, copy=True),
                R=vec[3:12].astype(np.float32, copy=True).reshape(3, 3),
                q=vec[12:34].astype(np.float32, copy=True),
                body_p14=vec[34:76].astype(np.float32, copy=True).reshape(14, 3),
                body_R14=vec[76:202].astype(np.float32, copy=True).reshape(14, 3, 3),
                contact=vec[202:204].astype(np.float32, copy=True),
                age_s=age_s,
                trust=trust,
                diag=diag,
            )

    return {
        "seq": int(seq),
        "source": "fgp" if bool(flags & FLAG_SRC_FGP) else "pico",
        "pc_tx_ns": int(pc_tx_ns),
        "hw_source_ns": int(hw_source_ns),
        "has_pose": has_pose,
        "calibrated": bool(flags & FLAG_CALIBRATED),
        "recalibrate_edge": bool(flags & FLAG_RECALIBRATE),
        "pose_changed": bool(flags & FLAG_POSE_CHANGED),
        "mode_request": CODE_TO_MODE.get(m_code),
        "buttons": {
            "x": bool(btn_mask & BTN_X),
            "y": bool(btn_mask & BTN_Y),
            "a": bool(btn_mask & BTN_A),
            "b": bool(btn_mask & BTN_B),
        },
        "pose": pose,
    }
