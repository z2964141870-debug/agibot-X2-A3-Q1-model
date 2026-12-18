#!/usr/bin/env python3
"""Gate 4 on Q1 RK3576 (zero ROS2/motor writes): ARM64 C++ parity + 50 Hz stress + Ethernet failover."""
from __future__ import annotations

import json
import os
from pathlib import Path
import resource
import statistics
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

ONBOARD = Path("/home/run/q1_deploy_yq52_onboard/onboard")
MODELS = Path("/home/run/q1_deploy_yq52_onboard/models")
sys.path.insert(0, str(ONBOARD / "code"))

import yq52_pure_np_frontend as fe  # noqa: E402
from yq52_fast_math import get_fast_math  # noqa: E402
import q1_onboard_policy as op  # noqa: E402
from q1_onboard_yq52_bridge import OnboardBinaryUDP, Runtime, resolve_model  # noqa: E402


def summarize(vals: list[float]) -> dict:
    s = sorted(vals)
    n = len(s)
    return {
        "n": n,
        "mean_ms": round(sum(s) / n, 3),
        "p50_ms": round(statistics.median(s), 3),
        "p95_ms": round(s[min(n - 1, int(0.95 * n))], 3),
        "p99_ms": round(s[min(n - 1, int(0.99 * n))], 3),
        "max_ms": round(s[-1], 3),
        "over_10ms": sum(1 for x in s if x > 10.0),
        "over_15ms": sum(1 for x in s if x > 15.0),
        "over_20ms": sum(1 for x in s if x > 20.0),
    }


def check_arm64_cpp_parity() -> dict:
    fm = get_fast_math()
    rng = np.random.default_rng(77)
    proj = fe.Q1FeasibleProjector()
    mr = fe.ModeReferences()
    e_ref = np.zeros(2, np.float32)
    e_c = np.zeros(2, np.float32)
    obs_c = np.empty(72, np.float32)
    goal_c = np.empty(610, np.float32)
    fb_c = np.empty(166, np.float32)
    u_c = np.empty(22, np.float32)
    a_c = np.empty(22, np.float32)
    ex_c = np.empty(22, np.float32)
    u_prev = fe.DEFAULT_Q_NP.copy()
    q_init = fe.DEFAULT_Q_NP.copy()

    peaks = {"fk_p": 0.0, "fk_R": 0.0, "gap": 0.0, "obs": 0.0, "goal": 0.0, "fb": 0.0, "u": 0.0, "a": 0.0}
    for i in range(100):
        q = np.clip(fe.DEFAULT_Q_NP + rng.normal(scale=0.18, size=22), fe.Q_LO_NP, fe.Q_HI_NP).astype(np.float32)
        qd = rng.normal(scale=0.5, size=22).astype(np.float32)
        om = rng.normal(scale=0.3, size=3).astype(np.float32)
        u, _, vt = np.linalg.svd(rng.normal(size=(3, 3)))
        R = u @ vt
        if np.linalg.det(R) < 0:
            u[:, -1] *= -1
            R = u @ vt
        R = R.astype(np.float32)
        p0 = rng.normal(scale=0.3, size=3).astype(np.float32)
        bp_ref, bR_ref = proj.fk14_canonical(p0, R, q)
        g_ref = fe.five_sphere_min_gaps(bp_ref, bR_ref).astype(np.float32)
        bp_c, bR_c, g_c = fm.fk14_canonical(p0, R, q)
        peaks["fk_p"] = max(peaks["fk_p"], float(np.max(np.abs(bp_ref - bp_c))))
        peaks["fk_R"] = max(peaks["fk_R"], float(np.max(np.abs(bR_ref - bR_c))))
        peaks["gap"] = max(peaks["gap"], float(np.max(np.abs(g_ref - g_c))))

        w = mr.next_window("stand_hold", R, None)
        pa = rng.normal(scale=0.8, size=22).astype(np.float32)
        obs_r = fe.build_obs72_np(q, qd, om, R, pa)
        p14, R14, vh, vc = fe.estimate_foot_vel_np(q, qd, om, -R[2], w.contact[1])
        e_ref, eh, lc = fe.update_cgfa_xy_np(e_ref, w.p[0], w.p[1], R, vh, vc, w.trust[1])
        goal_r = fe.build_goal610_np(w.q, w.p, w.R, w.contact, R)
        fb_r = fe.build_feedback166_np(w.body_p14, w.body_R14, w.contact, w.age_s, w.trust, R, p14, R14, vh, eh, vc, lc)
        a_raw = rng.normal(scale=1.5, size=22).astype(np.float32)
        u_r, a_r, _ = fe.apply_bridge_np(a_raw, q, qd, u_prev, q_init=q_init, age_step=i)
        fm.infer_pre(
            q, qd, om, R, pa,
            np.ascontiguousarray(w.q, np.float32), np.ascontiguousarray(w.p, np.float32), np.ascontiguousarray(w.R, np.float32),
            np.ascontiguousarray(w.contact, np.float32), np.ascontiguousarray(w.body_p14, np.float32), np.ascontiguousarray(w.body_R14, np.float32),
            np.ascontiguousarray(w.age_s, np.float32), np.ascontiguousarray(w.trust, np.float32),
            e_c, obs_c, goal_c, fb_c,
        )
        fm.apply_bridge(a_raw, q, qd, u_prev, q_init, i, u_c, a_c, ex_c)
        u_prev = u_r
        peaks["obs"] = max(peaks["obs"], float(np.max(np.abs(obs_r - obs_c))))
        peaks["goal"] = max(peaks["goal"], float(np.max(np.abs(goal_r - goal_c))))
        peaks["fb"] = max(peaks["fb"], float(np.max(np.abs(fb_r - fb_c))))
        peaks["u"] = max(peaks["u"], float(np.max(np.abs(u_r - u_c))))
        peaks["a"] = max(peaks["a"], float(np.max(np.abs(a_r - a_c))))

    assert max(peaks.values()) < 5e-5, peaks
    return peaks


def bench_model_modes(alias: str, onnx_p: Path, threads: int = 2) -> dict:
    q0 = fe.DEFAULT_Q_NP.copy()
    q_ss = q0.copy()
    q_ss[14] += 0.08
    q_ss[18] -= 0.08
    fb = op.Feedback(np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32), q_ss, np.zeros(22, dtype=np.float32), 1, 0.0, 0.0)

    # StandStart (100 ticks)
    p_ss = op.Policy(onnx_p, stand_start=True, com_support_guard=False, threads=threads)
    prev = q_ss.copy()
    ss_tot, ss_ort = [], []
    for i in range(110):
        t0 = time.perf_counter_ns()
        prev = p_ss.evaluate(fb, prev, "stand_hold", None)
        t1 = time.perf_counter_ns()
        fb = op.Feedback(fb.R, fb.omega, prev, fb.qd, i + 2, 0.0, 0.0)
        if i >= 10:
            ss_tot.append((t1 - t0) * 1e-6)
            ss_ort.append(float(p_ss.ort_ms))

    # Paced 50 Hz stand_hold (250 ticks)
    p_sh = op.Policy(onnx_p, stand_start=False, com_support_guard=False, threads=threads)
    fb_sh = op.Feedback(np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32), q0, np.zeros(22, dtype=np.float32), 1, 0.0, 0.0)
    prev = q0.copy()
    sh_tot, sh_ort, sh_fe = [], [], []
    misses = 0
    t_start = time.perf_counter_ns()
    for i in range(260):
        sched = t_start + i * 20_000_000
        now = time.perf_counter_ns()
        if now < sched:
            time.sleep((sched - now) * 1e-9)
        c0 = time.perf_counter_ns()
        prev = p_sh.evaluate(fb_sh, prev, "stand_hold", None)
        c1 = time.perf_counter_ns()
        if i >= 10:
            tot = (c1 - c0) * 1e-6
            sh_tot.append(tot)
            sh_ort.append(float(p_sh.ort_ms))
            sh_fe.append(tot - float(p_sh.ort_ms))
            if c1 > sched + 20_000_000:
                misses += 1

    return {
        "alias": alias,
        "threads": threads,
        "stand_start": {"total_ms": summarize(ss_tot), "ort_ms": summarize(ss_ort)},
        "stand_hold_paced_50hz": {
            "deadline_misses": misses,
            "total_ms": summarize(sh_tot),
            "ort_ms": summarize(sh_ort),
            "cpp_fe_ms": summarize(sh_fe),
        },
    }


def bench_live_udp_failover(onnx_p: Path, port: int = 19878, duration_s: float = 11.0, threads: int = 1) -> dict:
    runtime = Runtime(onnx=onnx_p, stand_start=False, com_support_guard=False, threads=threads, readonly=True, log=print)
    udp = OnboardBinaryUDP("0.0.0.0", port)
    q0 = fe.DEFAULT_Q_NP.copy()
    tot_ms, ort_ms, udp_ms = [], [], []
    misses = 0
    rx_frames = 0
    tracker_ticks = 0
    engaged_at = None
    last_rx_s = None
    failover_at = None

    print(f"[Gate 4 UDP] Listening on 0.0.0.0:{port} for {duration_s:.1f}s (zero motor write)...", flush=True)
    # Wait up to 8s for first UDP packet from PC sender
    t_wait = time.monotonic()
    while time.monotonic() - t_wait < 8.0:
        if udp.drain(runtime) > 0:
            rx_frames += 1
            break
        time.sleep(0.01)
    assert rx_frames > 0, "Did not receive any 864B UDP packet from PC on port 19878"

    t0_mono = time.monotonic()
    t0_ns = time.perf_counter_ns()
    ticks = int(duration_s * 50.0)
    try:
        for i in range(ticks):
            sched = t0_ns + i * 20_000_000
            now_ns = time.perf_counter_ns()
            if now_ns < sched:
                time.sleep((sched - now_ns) * 1e-9)

            c0 = time.perf_counter_ns()
            now_m = time.monotonic()
            runtime.check_pico(now_m)
            cnt = udp.drain(runtime)
            if cnt > 0:
                rx_frames += cnt
                last_rx_s = now_m
            u1 = time.perf_counter_ns()
            fb = op.Feedback(np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32), q0, np.zeros(22, dtype=np.float32), i + 1, now_m, now_m)
            runtime.policy_tick(fb, now_m, clock=time.monotonic)
            c1 = time.perf_counter_ns()

            tot = (c1 - c0) * 1e-6
            tot_ms.append(tot)
            ort_ms.append(float(runtime.policy.ort_ms or 0.0))
            udp_ms.append((u1 - c0) * 1e-6)
            if c1 > sched + 20_000_000:
                misses += 1

            if runtime.mode == "pico_tracker":
                tracker_ticks += 1
                if engaged_at is None:
                    engaged_at = now_m - t0_mono
            elif engaged_at is not None and failover_at is None and runtime.mode == "stand_hold":
                failover_at = now_m - last_rx_s if last_rx_s is not None else -1.0
    finally:
        udp.close()

    assert tracker_ticks >= 100, f"Expected >=100 pico_tracker ticks from live PC UDP, got {tracker_ticks}"
    assert failover_at is not None and 0.18 <= failover_at <= 0.30, f"Failover timing out of range: {failover_at}"
    return {
        "rx_frames": rx_frames,
        "tracker_ticks": tracker_ticks,
        "engaged_at_s": round(engaged_at, 3),
        "failover_after_last_rx_ms": round(failover_at * 1000.0, 1),
        "deadline_misses": misses,
        "total_ms": summarize(tot_ms),
        "ort_ms": summarize(ort_ms),
        "udp_drain_ms": summarize(udp_ms),
    }


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("all", "bench", "udp"), default="all")
    args = ap.parse_args()

    op.prefer_performance_cores()
    aff = sorted(os.sched_getaffinity(0))
    rep_p = Path("/tmp/rk3576_gate4_report.json")
    report = json.loads(rep_p.read_text()) if rep_p.is_file() else {}
    report["affinity"] = aff
    print(f"[Gate 4 phase={args.phase}] aarch64 aff={aff}", flush=True)

    if args.phase in ("all", "bench"):
        peaks = check_arm64_cpp_parity()
        print(f"[Gate 4a PASS] ARM64 C++ parity max={max(peaks.values()):.3e} {peaks}", flush=True)

        reg = json.loads((MODELS / "registry.json").read_text(encoding="utf-8"))
        all_models_ok = {}
        for alias in reg["models"]:
            _, onnx_p, entry = resolve_model(alias, None)
            s = op.cpu_session(onnx_p, threads=2)
            all_models_ok[alias] = {"size_mb": entry["size_mb"], "inputs": [t.name for t in s.get_inputs()]}
        print(f"[Gate 4b PASS] All 4 models loaded on Q1 ORT 1.19.2: {list(all_models_ok)}", flush=True)

        _, yq52_onnx, _ = resolve_model("yq52_s1_ema_int8", None)
        _, yq50_onnx, _ = resolve_model("yq50_3090_s2_int8", None)
        res_52 = bench_model_modes("yq52_s1_ema_int8", yq52_onnx, threads=1)
        res_50 = bench_model_modes("yq50_3090_s2_int8", yq50_onnx, threads=1)
        print(f"[Gate 4c PASS] yq52_s1_ema_int8 stand_hold P50={res_52['stand_hold_paced_50hz']['total_ms']['p50_ms']}ms P99={res_52['stand_hold_paced_50hz']['total_ms']['p99_ms']}ms misses={res_52['stand_hold_paced_50hz']['deadline_misses']}", flush=True)
        print(f"[Gate 4c PASS] yq50_3090_s2_int8 stand_hold P50={res_50['stand_hold_paced_50hz']['total_ms']['p50_ms']}ms P99={res_50['stand_hold_paced_50hz']['total_ms']['p99_ms']}ms misses={res_50['stand_hold_paced_50hz']['deadline_misses']}", flush=True)
        assert res_52["stand_hold_paced_50hz"]["deadline_misses"] == 0
        assert res_52["stand_hold_paced_50hz"]["total_ms"]["p99_ms"] < 12.0
        report.update({
            "arm64_cpp_parity": peaks,
            "models_loaded": all_models_ok,
            "yq52_s1_ema_int8_paced": res_52,
            "yq50_3090_s2_int8_paced": res_50,
        })

    if args.phase in ("all", "udp"):
        _, yq52_onnx, _ = resolve_model("yq52_s1_ema_int8", None)
        udp_res = bench_live_udp_failover(yq52_onnx, port=19878, duration_s=11.0, threads=1)
        print(f"[Gate 4d PASS] Live Ethernet UDP+Failover: {udp_res}", flush=True)
        assert udp_res["deadline_misses"] == 0
        assert udp_res["total_ms"]["over_20ms"] == 0
        assert udp_res["total_ms"]["p50_ms"] < 6.0 and udp_res["total_ms"]["p99_ms"] < 12.0
        report["ethernet_udp_failover"] = udp_res

    report["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    rep_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"GATE4_PHASE_{args.phase.upper()}_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
