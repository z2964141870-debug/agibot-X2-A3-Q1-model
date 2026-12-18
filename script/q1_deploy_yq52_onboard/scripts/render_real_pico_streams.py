#!/usr/bin/env python3
"""Render 3-panel 1080p 50fps studio MP4s of real Q1 PICO sessions:
Panel 0: PICO -> PC Frontend Reference (reference_q)
Panel 1: Onboard Policy Command (desired_target)
Panel 2: Real Q1 Robot Measured (q + R_imu)
Plus optional v5.2 real Q1 hardware comparison clip.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import subprocess as sp
import sys
from functools import lru_cache
from pathlib import Path

os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    HIP_VISIBLE_DEVICES="",
    MUJOCO_GL="disable",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    PYTHONDONTWRITEBYTECODE="1",
)
sys.dont_write_bytecode = True

YUANQI_ROOT = Path("/home/yu/projects/yuanqi")
if sys.version_info[:2] == (3, 10):
    sys.path.insert(0, str(YUANQI_ROOT / "runs/yq36_eval/replay/py310_lib"))
sys.path.insert(0, str(YUANQI_ROOT / "scripts"))

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import yq34_media_raster as raster

Q1_XML = Path(
    "/home/yu/projects/SuperMimicHP/runs/HPMIMIC_BFM_Q1/v4_morphmimic_q1"
    "/primebot_official_ref/primebot_rl_mjlab/src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml"
)
OUT_DIR = Path("/home/yu/projects/Q1_deploy/q1_deploy_yq52_onboard/rendered_pico_streams_20261218")

W, H, SS = 640, 698, 2
GROUND = 610
BG, LINE, FG, DIM = "#091320", "#32475b", "#f3f7ff", "#adc0d1"
COLORS = ("#8dcbff", "#ffc183", "#65e6c1")
RED = "#ff846f"


@lru_cache(None)
def get_font(size: int, style: str):
    if style == "zh":
        p = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        if os.path.exists(p):
            return ImageFont.truetype(p, size, index=2)
    p = f"/usr/share/fonts/truetype/ubuntu/Ubuntu{style}.ttf"
    if os.path.exists(p):
        return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def txt(p, x: float, y: float, s: str, size: int = 20, color: str = FG, style: str = "-M", align: str = "ls") -> None:
    p.text((x, y), s, font=get_font(size, style), fill=color, anchor=align)


def mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    m00, m01, m02 = R[0, 0], R[0, 1], R[0, 2]
    m10, m11, m12 = R[1, 0], R[1, 1], R[1, 2]
    m20, m21, m22 = R[2, 0], R[2, 1], R[2, 2]
    tr = m00 + m11 + m22
    if tr > 0.0:
        S = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * S
        qx = (m21 - m12) / S
        qy = (m02 - m20) / S
        qz = (m10 - m01) / S
    elif (m00 > m11) and (m00 > m22):
        S = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        qw = (m21 - m12) / S
        qx = 0.25 * S
        qy = (m01 + m10) / S
        qz = (m02 + m20) / S
    elif m11 > m22:
        S = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        qw = (m02 - m20) / S
        qx = (m01 + m10) / S
        qy = 0.25 * S
        qz = (m12 + m21) / S
    else:
        S = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        qw = (m10 - m01) / S
        qx = (m02 + m20) / S
        qy = (m12 + m21) / S
        qz = 0.25 * S
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    return q / max(np.linalg.norm(q), 1e-12)


def yaw_only_mat(R: np.ndarray) -> np.ndarray:
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def pitch_roll_deg(R: np.ndarray) -> tuple[float, float]:
    hy = yaw_only_mat(R)
    Rl = hy.T @ R
    pitch = math.degrees(math.asin(float(np.clip(-Rl[2, 0], -1.0, 1.0))))
    roll = math.degrees(math.atan2(float(Rl[2, 1]), float(Rl[2, 2])))
    return pitch, roll


def build_grounded_qpos_seq(m: mj.MjModel, q_seq: np.ndarray, R_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct grounded 29D MuJoCo qpos with lowest-ankle no-slip odometry & fore-aft ankle sep."""
    d = mj.MjData(m)
    ank_l = m.body("left_ankle_roll_link").id
    ank_r = m.body("right_ankle_roll_link").id
    n = len(q_seq)
    qpos_out = np.zeros((n, 29), dtype=np.float64)
    ank_sep_cm = np.zeros(n, dtype=np.float64)
    xy = np.zeros(2, dtype=np.float64)
    prev_feet = None

    for i in range(n):
        quat = mat_to_quat_wxyz(R_seq[i])
        d.qpos[:3] = [0.0, 0.0, 0.42]
        d.qpos[3:7] = quat
        d.qpos[7:] = q_seq[i]
        mj.mj_fwdPosition(m, d)
        fl = d.xpos[ank_l].copy()
        fr = d.xpos[ank_r].copy()
        min_z = min(float(fl[2]), float(fr[2]))
        root_z = 0.42 + (0.0411 - min_z)
        fl[2] += 0.0411 - min_z
        fr[2] += 0.0411 - min_z
        feet_local = np.stack([fl, fr], axis=0)
        if prev_feet is not None:
            # Anchor whichever foot is lower
            c = 0 if feet_local[0, 2] <= feet_local[1, 2] else 1
            xy += prev_feet[c, :2] - feet_local[c, :2]
        prev_feet = feet_local
        qpos_out[i, 0:2] = xy
        qpos_out[i, 2] = root_z
        qpos_out[i, 3:7] = quat
        qpos_out[i, 7:] = q_seq[i]

        H_yaw = yaw_only_mat(R_seq[i])
        ank_sep_cm[i] = float((fl - fr) @ H_yaw[:, 0]) * 100.0
    return qpos_out, ank_sep_cm


def camera_axes(az_deg: float = 44.0, el_deg: float = 14.0) -> np.ndarray:
    az, el = np.deg2rad([az_deg, el_deg])
    x = np.array([np.cos(az), np.sin(az), 0.0])
    z = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
    return np.stack([x, np.cross(x, z), z])


# Worker globals
G_VIEW = None
G_STAGE = None
G_FADE = None
G_DATA = None


def _init_worker(clip_data: dict):
    global G_VIEW, G_STAGE, G_FADE, G_DATA
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raster.OUT = OUT_DIR
    m = mj.MjModel.from_xml_path(str(Q1_XML))
    G_VIEW = raster.Viewer(m)
    y, x = np.mgrid[0 : H * SS, 0 : W * SS] / SS
    glow = np.exp(-(((x - W / 2) / 420) ** 2) - ((y - 382) / 405) ** 2)
    bottom = np.clip((y - GROUND + 260) / 230, 0, 1)
    G_STAGE = Image.fromarray(
        np.stack([12 + 15 * glow + 7 * bottom, 24 + 23 * glow + 10 * bottom, 39 + 31 * glow + 14 * bottom], -1).astype("uint8")
    )
    G_FADE = Image.fromarray((np.clip((GROUND - y - 45) / 185, 0, 1) * 255).astype("uint8"))
    G_DATA = clip_data


def _project_panel(qpos29: np.ndarray, root_hist: np.ndarray, color: str, cam: np.ndarray, ppm: float = 520.0) -> Image.Image:
    view = G_VIEW
    view.d.qpos[:] = qpos29
    mj.mj_fwdPosition(view.m, view.d)
    feet = view.d.xpos[view.ankles]
    root = qpos29[:3]

    cx = (W * 0.5) * SS
    mat = cam * ppm * SS
    xy = mat[:2, :2]
    origin = np.array([cx, GROUND * SS, 0.0]) - mat[:, :2] @ root[:2]

    tile = G_STAGE.copy()
    p = ImageDraw.Draw(tile, "RGBA")
    corners = np.array([[0, (GROUND - 236) * SS], [W * SS, (GROUND - 236) * SS], [W * SS, H * SS], [0, H * SS]])
    grid = np.linalg.solve(xy, (corners - origin[:2]).T) * 4
    low = np.clip(np.floor(grid.min(1)).astype(int), -200, 200)
    high = np.clip(np.ceil(grid.max(1)).astype(int), -200, 200)
    for axis in (0, 1):
        delta = xy[:, axis] / 4
        a = origin[:2] + xy[:, 1 - axis] * low[1 - axis] / 4
        b = origin[:2] + xy[:, 1 - axis] * high[1 - axis] / 4
        for g in range(low[axis], high[axis] + 1):
            off = delta * g
            p.line([tuple(a + off), tuple(b + off)], (103, 149, 180, 143 if g % 4 == 0 else 76), SS)
    tile.paste(G_STAGE, (0, 0), G_FADE)

    for foot in feet:
        u, v = xy @ foot[:2] + origin[:2]
        for q in range(10):
            width = ppm * SS * (0.046 + 0.014 * q)
            height = width * 0.24
            p.ellipse(
                (u - width, v - height, u + width, v + height),
                (3, 8, 15, max(2, int(24 - 80 * max(foot[2] - 0.04, 0.0)))),
            )
    if len(root_hist) > 1:
        trace = list(map(tuple, root_hist[:, :2] @ xy.T + origin[:2]))
        p.line(trace, (4, 14, 27, 220), SS * 5)
        p.line(trace, color, SS * 3)

    p.ellipse((cx - 8, GROUND * SS - 5, cx + 8, GROUND * SS + 5), color)
    crop = view.draw_mesh(tile, mat, origin)
    return crop.reduce(SS)


def _render_frame(i: int) -> bytes:
    D = G_DATA
    img = Image.new("RGB", (1920, 1080), BG)
    p = ImageDraw.Draw(img)

    t_s = D["ts"][i]
    mode_s = D["modes"][i]
    p.rounded_rectangle((24, 18, 156, 55), 6, fill="#dfedfa")
    txt(p, 90, 45, D["badge"], 21, BG, "-B", "ms")
    txt(p, 176, 46, D["title"], 25, FG, "zh")
    mode_col = "#65e6c1" if mode_s == "pico_tracker" else "#ffc183"
    p.rounded_rectangle((1380, 18, 1590, 55), 6, fill=mode_col)
    txt(p, 1485, 45, mode_s.upper(), 20, BG, "-B", "ms")
    txt(p, 1894, 48, f"t = {t_s:06.2f} s", 30, "#c4e6ff", "Mono-B", "rs")
    frac = (i + 1) / max(len(D["ts"]), 1)
    p.rectangle((0, 71, 1919, 75), fill=LINE)
    p.rectangle((0, 71, round(1919 * frac), 75), fill=COLORS[0])

    # Rotate camera smoothly with robot measured yaw so gait profile is always clear (side-3/4 view)!
    R_meas = D["R_panels"][2][i]
    yaw_deg = math.degrees(math.atan2(float(R_meas[1, 0]), float(R_meas[0, 0])))
    cam = camera_axes(yaw_deg + 48.0, 14.0)

    for k in range(3):
        x = W * k
        col = COLORS[k]
        p.rectangle((x + 25, 96, x + 29, 156), fill=col)
        txt(p, x + 44, 122, D["panel_names"][k], 28, col, "-B")
        txt(p, x + 44, 153, D["panel_sub"][k], 19, DIM, "zh")

        qpos_seq = D["qpos_panels"][k]
        j0 = max(0, i - 100)
        tile = _project_panel(qpos_seq[i], qpos_seq[j0 : i + 1], col, cam)
        img.paste(tile, (x, 175))

        q22 = qpos_seq[i, 7:]
        lk = math.degrees(float(q22[3]))
        rk = math.degrees(float(q22[9]))
        lhp = math.degrees(float(q22[0]))
        rhp = math.degrees(float(q22[6]))
        lelb = math.degrees(float(q22[17]))
        relb = math.degrees(float(q22[21]))
        sep = D["sep_panels"][k][i]
        pit, rol = pitch_roll_deg(D["R_panels"][k][i])

        knee_diff = abs(rk - lk)
        k_col = RED if (knee_diff > 15.0 and abs(sep) < 4.0) else FG
        txt(p, x + 25, 208, f"Pitch {pit:+5.1f}°   Roll {rol:+5.1f}°   Elbows {lelb:4.0f}°/{relb:4.0f}°", 18, DIM, "Mono-R")

        txt(p, x + 25, 906, "L / R KNEE (膝角)", 17, DIM, "zh")
        txt(p, x + 245, 906, "L / R HIP PITCH", 17, DIM, "-B")
        txt(p, x + 455, 906, "ANKLE ΔX (步幅)", 17, DIM, "zh")

        txt(p, x + 25, 946, f"{lk:4.1f}° / {rk:4.1f}°", 26, k_col, "Mono-B")
        txt(p, x + 245, 946, f"{lhp:+5.1f}°/{rhp:+5.1f}°", 24, FG, "Mono-B")
        txt(p, x + 455, 946, f"{sep:+5.1f} cm", 26, col, "Mono-B")

        # 4s rolling knee curve (L=#57dffb, R=#fc8776)
        a = max(0, i - 200)
        xs = x + 610 + np.arange(a - i, 1) * (585 / 200)
        for y_line in (985, 1020, 1055):
            p.line((x + 25, y_line, x + 610, y_line), LINE, 1)
        txt(p, x + 25, 978, "4s Knee trace:  Cyan=Left   Coral=Right (0°..70°)", 15, DIM, "-R")
        lk_hist = np.rad2deg(qpos_seq[a : i + 1, 7 + 3])
        rk_hist = np.rad2deg(qpos_seq[a : i + 1, 7 + 9])
        for arr_h, c_h in ((lk_hist, "#57dffb"), (rk_hist, "#fc8776")):
            ys = 1055 - np.clip(arr_h / 70.0, -0.1, 1.1) * 70.0
            if len(xs) > 1:
                p.line(list(zip(xs, ys)), c_h, 2)
            p.ellipse((x + 607, ys[-1] - 3, x + 613, ys[-1] + 3), c_h)

    for x in (W, 2 * W):
        p.rectangle((x - 2, 90, x + 1, 1065), fill=LINE)
    return img.tobytes()


def _encode_chunk(args_tuple):
    a, b, out_part = args_tuple
    cmd = [
        "ffmpeg", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", "50", "-i", "-",
        "-vf", "format=yuv420p",
        "-c:v", "libx264", "-threads", "2", "-crf", "18", "-preset", "veryfast",
        str(out_part),
    ]
    with sp.Popen(cmd, stdin=sp.PIPE) as proc:
        for idx in range(a, b):
            proc.stdin.write(_render_frame(idx))
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed on {out_part}")
    return a, str(out_part)


def render_clip_180330(rows: list[dict], start_idx: int, end_idx: int, out_name: str, title: str, badge: str = "18:03 RUN"):
    m = mj.MjModel.from_xml_path(str(Q1_XML))
    t0 = rows[0]["sample_monotonic_ns"]
    sub = rows[start_idx:end_idx]
    ts = np.array([(r["sample_monotonic_ns"] - t0) * 1e-9 for r in sub], dtype=np.float64)
    modes = [r["mode"] for r in sub]

    q_ref = np.array([r["reference_q"] for r in sub], dtype=np.float64)
    q_tgt = np.array([r["desired_target"] for r in sub], dtype=np.float64)
    q_meas = np.array([r["q"] for r in sub], dtype=np.float64)
    R_meas = np.array([r["R_imu"] for r in sub], dtype=np.float64)
    # Reference uses upright robot-yaw pelvis (matching what ModeReferences projects into heading frame)
    R_ref = np.stack([yaw_only_mat(R) for R in R_meas], axis=0)

    qp0, sep0 = build_grounded_qpos_seq(m, q_ref, R_ref)
    qp1, sep1 = build_grounded_qpos_seq(m, q_tgt, R_meas)
    qp2, sep2 = build_grounded_qpos_seq(m, q_meas, R_meas)

    clip_data = {
        "badge": badge,
        "title": title,
        "ts": ts,
        "modes": modes,
        "qpos_panels": [qp0, qp1, qp2],
        "R_panels": [R_ref, R_meas, R_meas],
        "sep_panels": [sep0, sep1, sep2],
        "panel_names": ("PICO Reference", "Policy Target", "Q1 Real Robot"),
        "panel_sub": ("PC前端输出 reference_q (挂脖PICO)", "板端策略下发 desired_target", "真机实测关节 q + R_imu"),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = OUT_DIR / f".tmp_{out_name}"
    tmp_dir.mkdir(exist_ok=True)
    n = len(sub)
    chunks = [(a, min(a + 125, n), tmp_dir / f"p_{a:05d}.mp4") for a in range(0, n, 125)]

    with mp.get_context("fork").Pool(8, initializer=_init_worker, initargs=(clip_data,)) as pool:
        parts = dict(pool.map(_encode_chunk, chunks))

    list_f = tmp_dir / "list.txt"
    list_f.write_text("".join(f"file '{parts[k]}'\n" for k in sorted(parts)))
    out_mp4 = OUT_DIR / out_name
    sp.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(list_f), "-c", "copy", str(out_mp4)], check=True)

    # Also save 3 key contact-sheet PNG frames for quick inspection
    _init_worker(clip_data)
    sheet = Image.new("RGB", (1920, 1080 * 3), BG)
    for k_idx, fi in enumerate([n // 5, n // 2, (4 * n) // 5]):
        fr = Image.frombytes("RGB", (1920, 1080), _render_frame(fi))
        sheet.paste(fr, (0, 1080 * k_idx))
    sheet_path = out_mp4.with_suffix(".sheet.jpg")
    sheet.resize((1280, 2160)).save(sheet_path, quality=88)

    for p_f in tmp_dir.glob("*"):
        p_f.unlink()
    tmp_dir.rmdir()
    print(f"RENDERED: {out_mp4} ({n/50:.1f}s, {out_mp4.stat().st_size/1e6:.2f} MB) + {sheet_path.name}", flush=True)


def render_v52_vs_180330():
    """Render real v5.2 Q1 hardware PICO run (2026-12-09) vs 180330 real Q1 PICO run side-by-side!"""
    m = mj.MjModel.from_xml_path(str(Q1_XML))
    v52_p = Path(
        "/home/yu/projects/SuperMimicHP/runs/HPMIMIC_BFM_Q1/v4_morphmimic_q1"
        "/q1_deploy_bfm2_v5_2_eng6_jittor/logs/real_bfm2_v5_20261209_205722_run02/policy_50hz.jsonl"
    )
    v52_all = [json.loads(l) for l in open(v52_p) if l.strip()]
    v52_pico = [r for r in v52_all if r["mode"] == "pico_tracker"]

    cur_p = Path(
        "/home/yu/projects/Q1_deploy/q1_deploy_yq52_onboard/real_q1_logs_20261218"
        "/real_yq52_onboard_20261218_180330/policy_50hz.jsonl"
    )
    cur_all = [json.loads(l) for l in open(cur_p) if l.strip()]
    cur_seg = cur_all[2705 : 2705 + len(v52_pico)]

    n = min(len(v52_pico), len(cur_seg))
    v52_pico = v52_pico[:n]
    cur_seg = cur_seg[:n]

    q_v52 = np.array([r["q"] for r in v52_pico], dtype=np.float64)
    R_v52 = np.array([r["R_imu"] for r in v52_pico], dtype=np.float64)

    q_ref = np.array([r["reference_q"] for r in cur_seg], dtype=np.float64)
    q_cur = np.array([r["q"] for r in cur_seg], dtype=np.float64)
    R_cur = np.array([r["R_imu"] for r in cur_seg], dtype=np.float64)
    R_ref = np.stack([yaw_only_mat(R) for R in R_cur], axis=0)

    qp0, sep0 = build_grounded_qpos_seq(m, q_v52, R_v52)
    qp1, sep1 = build_grounded_qpos_seq(m, q_ref, R_ref)
    qp2, sep2 = build_grounded_qpos_seq(m, q_cur, R_cur)

    clip_data = {
        "badge": "V5.2 vs NOW",
        "title": "真机对比：v5.2 实机 PICO (左) vs 180330 前端参考 (中) vs 180330 真机实测 (右)",
        "ts": np.arange(n, dtype=np.float64) * 0.02,
        "modes": ["pico_tracker"] * n,
        "qpos_panels": [qp0, qp1, qp2],
        "R_panels": [R_v52, R_ref, R_cur],
        "sep_panels": [sep0, sep1, sep2],
        "panel_names": ("v5.2 Real Q1", "180330 PICO Ref", "180330 Real Q1"),
        "panel_sub": ("12月9日 v5.2 真机实测 q+IMU", "刚刚 18:03 前端输入 reference_q", "刚刚 18:03 真机实测 q+IMU"),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_name = "compare_v52_real_vs_180330_pico_16s.mp4"
    tmp_dir = OUT_DIR / f".tmp_{out_name}"
    tmp_dir.mkdir(exist_ok=True)
    chunks = [(a, min(a + 125, n), tmp_dir / f"p_{a:05d}.mp4") for a in range(0, n, 125)]
    with mp.get_context("fork").Pool(8, initializer=_init_worker, initargs=(clip_data,)) as pool:
        parts = dict(pool.map(_encode_chunk, chunks))
    list_f = tmp_dir / "list.txt"
    list_f.write_text("".join(f"file '{parts[k]}'\n" for k in sorted(parts)))
    out_mp4 = OUT_DIR / out_name
    sp.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(list_f), "-c", "copy", str(out_mp4)], check=True)

    _init_worker(clip_data)
    sheet = Image.new("RGB", (1920, 1080 * 3), BG)
    for k_idx, fi in enumerate([n // 4, n // 2, (3 * n) // 4]):
        fr = Image.frombytes("RGB", (1920, 1080), _render_frame(fi))
        sheet.paste(fr, (0, 1080 * k_idx))
    sheet_path = out_mp4.with_suffix(".sheet.jpg")
    sheet.resize((1280, 2160)).save(sheet_path, quality=88)

    for p_f in tmp_dir.glob("*"):
        p_f.unlink()
    tmp_dir.rmdir()
    print(f"RENDERED: {out_mp4} ({n/50:.1f}s, {out_mp4.stat().st_size/1e6:.2f} MB) + {sheet_path.name}", flush=True)


def main():
    p1803 = Path(
        "/home/yu/projects/Q1_deploy/q1_deploy_yq52_onboard/real_q1_logs_20261218"
        "/real_yq52_onboard_20261218_180330/policy_50hz.jsonl"
    )
    rows = [json.loads(l) for l in open(p1803) if l.strip()]
    render_clip_180330(rows, 708, 2191, "180330_seg1_t14_44s_squat_walk.mp4", "18:03实测 段1 (14~44s 挂脖PICO 蹲起+迈步)")
    render_clip_180330(rows, 2705, 3986, "180330_seg2_t54_80s_walk.mp4", "18:03实测 段2 (54~80s 挂脖PICO 连续迈步收脚)")
    render_clip_180330(rows, 9198, 9900, "180330_seg6_t184_198s_fast_walk.mp4", "18:03实测 段6 (184~198s 高动态行走+抖动观察)")
    render_clip_180330(rows, 17028, 17777, "180330_seg12_t340_356s_post_recal.mp4", "18:03实测 段12 (340~356s 按Y重标定后行走)")
    render_v52_vs_180330()


if __name__ == "__main__":
    main()
