# -*- coding: utf-8 -*-
"""
Physical Jetson Nano 10W Power, Thermal, GPU Utilization, and Energy Efficiency Profiler
for canonical EdgeHawk v3 (v-03.01.00, validation-bracketed optimal thresholds).
Records real INA3221 hardware power rails via tegrastats under live 30.0 FPS streaming.

Zero emojis. Python 3.6+ compatible.
"""

import argparse
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time

os.environ["OPENBLAS_CORETYPE"] = "ARMV8"
_gomp = "/usr/lib/aarch64-linux-gnu/libgomp.so.1"
_cur_ld = os.environ.get("LD_PRELOAD", "").strip(":")
if _gomp not in _cur_ld:
    os.environ["LD_PRELOAD"] = "{}:{}".format(_gomp, _cur_ld) if _cur_ld else _gomp

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cv2
import numpy as np

from thesis.platforms.jetson_nano.tracker import FastTRTModel, HierarchicalEdgeTracker


def parse_tegrastats_log(log_path):
    samples = []
    re_ram = re.compile(r"RAM\s+(\d+)/(\d+)MB")
    re_gr3d = re.compile(r"GR3D_FREQ\s+(\d+)%")
    re_gpu_t = re.compile(r"GPU@([\d.]+)C")
    re_cpu_t = re.compile(r"CPU@([\d.]+)C")
    re_in = re.compile(r"POM_5V_IN\s+(\d+)/(\d+)")
    re_gpu_p = re.compile(r"POM_5V_GPU\s+(\d+)/(\d+)")
    re_cpu_p = re.compile(r"POM_5V_CPU\s+(\d+)/(\d+)")

    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            m_in = re_in.search(line)
            if not m_in:
                continue
            row = {"t_sec": round(idx * 0.5, 1)}
            m_ram = re_ram.search(line)
            m_gr = re_gr3d.search(line)
            m_gt = re_gpu_t.search(line)
            m_ct = re_cpu_t.search(line)
            m_gp = re_gpu_p.search(line)
            m_cp = re_cpu_p.search(line)
            row["ram_mb"] = int(m_ram.group(1)) if m_ram else 0
            row["gr3d_pct"] = int(m_gr.group(1)) if m_gr else 0
            row["gpu_temp_c"] = float(m_gt.group(1)) if m_gt else 0.0
            row["cpu_temp_c"] = float(m_ct.group(1)) if m_ct else 0.0
            row["pom_in_w"] = int(m_in.group(1)) / 1000.0
            row["pom_gpu_w"] = (int(m_gp.group(1)) / 1000.0) if m_gp else 0.0
            row["pom_cpu_w"] = (int(m_cp.group(1)) / 1000.0) if m_cp else 0.0
            samples.append(row)
    return samples


def collect_video_list(test_root):
    vids = []
    for m in sorted(os.listdir(test_root)):
        vd = os.path.join(test_root, m, "video")
        if os.path.isdir(vd):
            for fn in sorted(os.listdir(vd)):
                if fn.endswith(".mp4"):
                    vids.append(os.path.join(vd, fn))
    return vids


def run_continuous_stream(model_name, videos, duration_s, engine_local, engine_global, engine_v4, tegrastats_log, sudo_pass):
    if model_name == "tracknet_v4":
        trt_v4 = FastTRTModel(engine_v4)
        inp_shape = tuple(int(x) for x in trt_v4.inputs[0]["shape"])
        if len(inp_shape) == 3:
            c_in, h_in, w_in = inp_shape
            buf_shape = (1, c_in, h_in, w_in)
        else:
            _, c_in, h_in, w_in = inp_shape
            buf_shape = inp_shape
        n_stack = max(1, c_in // 3)
        buf_v4 = np.zeros(buf_shape, dtype=np.float32)
        for _ in range(5):
            trt_v4.infer(buf_v4)
        tracker = None
        v4_frames = []
    else:
        # Canonical EdgeHawk v3 (v-03.01.00) defaults locked from validation bracketing
        tracker = HierarchicalEdgeTracker(
            engine_128_path=engine_local,
            engine_256_path=engine_global,
        )
        tracker.warmup(15)
        trt_v4 = None

    ts_file = open(tegrastats_log, "w", encoding="utf-8")
    ts_cmd = "echo {} | sudo -S tegrastats --interval 500".format(sudo_pass)
    ts_proc = subprocess.Popen(
        ts_cmd,
        shell=True,
        stdout=ts_file,
        stderr=subprocess.DEVNULL,
        preexec_fn=os.setsid,
    )

    frame_queue = queue.Queue(maxsize=3)
    stop_event = threading.Event()
    stats = {"ingested": 0, "dropped": 0, "processed": 0}
    latencies = []

    def producer():
        t_end = time.perf_counter() + duration_s
        t_next = time.perf_counter()
        v_idx = 0
        f_global = 0
        cap = cv2.VideoCapture(videos[0])
        while time.perf_counter() < t_end and not stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                cap.release()
                v_idx = (v_idx + 1) % len(videos)
                cap = cv2.VideoCapture(videos[v_idx])
                if tracker is not None:
                    tracker.reset()
                ret, frame = cap.read()
                if not ret:
                    break
            stats["ingested"] += 1
            try:
                frame_queue.put((f_global, frame), block=False)
            except queue.Full:
                stats["dropped"] += 1
                try:
                    frame_queue.get_nowait()
                    frame_queue.put((f_global, frame), block=False)
                except Exception:
                    pass
            f_global += 1
            t_next += 1.0 / 30.0
            tsleep = t_next - time.perf_counter()
            if tsleep > 0:
                time.sleep(tsleep)
        cap.release()
        stop_event.set()

    prod = threading.Thread(target=producer)
    t_start = time.perf_counter()
    prod.start()

    norm_scale = np.float32(1.0 / 255.0)
    while not stop_event.is_set() or not frame_queue.empty():
        try:
            fid, frame = frame_queue.get(timeout=0.05)
        except queue.Empty:
            continue
        t0 = time.perf_counter()
        if model_name == "tracknet_v4":
            r_img = cv2.resize(frame, (w_in, h_in), interpolation=cv2.INTER_LINEAR)
            v4_frames.append(np.transpose(r_img, (2, 0, 1)) * norm_scale)
            if len(v4_frames) > n_stack:
                v4_frames.pop(0)
            if len(v4_frames) == n_stack:
                for k in range(n_stack):
                    buf_v4[0, k * 3 : (k + 1) * 3] = v4_frames[k]
                _ = trt_v4.infer(buf_v4)
                latencies.append((time.perf_counter() - t0) * 1000.0)
        else:
            tel = tracker.process_frame(frame, frame_id=fid)
            if tel is not None:
                latencies.append(tel["latency_ms"])
        stats["processed"] += 1

    elapsed_s = time.perf_counter() - t_start
    prod.join()

    try:
        os.killpg(os.getpgid(ts_proc.pid), signal.SIGTERM)
    except Exception:
        pass
    try:
        ts_proc.wait(timeout=3)
    except Exception:
        pass
    subprocess.run(
        "echo {} | sudo -S pkill -x tegrastats || true".format(sudo_pass),
        shell=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    ts_file.close()

    samples = parse_tegrastats_log(tegrastats_log)
    steady = samples[4:] if len(samples) > 10 else samples
    fps = stats["processed"] / elapsed_s if elapsed_s > 0 else 0.0
    drop_rate = (stats["dropped"] / float(stats["ingested"]) * 100.0) if stats["ingested"] > 0 else 0.0

    avg_in_w = float(np.mean([s["pom_in_w"] for s in steady])) if steady else 0.0
    peak_in_w = float(np.max([s["pom_in_w"] for s in steady])) if steady else 0.0
    avg_gpu_w = float(np.mean([s["pom_gpu_w"] for s in steady])) if steady else 0.0
    avg_cpu_w = float(np.mean([s["pom_cpu_w"] for s in steady])) if steady else 0.0
    avg_gr3d = float(np.mean([s["gr3d_pct"] for s in steady])) if steady else 0.0
    avg_gpu_t = float(np.mean([s["gpu_temp_c"] for s in steady])) if steady else 0.0
    peak_gpu_t = float(np.max([s["gpu_temp_c"] for s in steady])) if steady else 0.0
    peak_cpu_t = float(np.max([s["cpu_temp_c"] for s in steady])) if steady else 0.0
    peak_ram = int(np.max([s["ram_mb"] for s in steady])) if steady else 0

    fps_per_w = (fps / avg_in_w) if avg_in_w > 0 else 0.0
    mj_per_frame = (avg_in_w * 1000.0 / fps) if fps > 0 else 0.0

    return {
        "version": "v-03.01.00",
        "model": model_name,
        "engine_local": os.path.basename(engine_local) if model_name != "tracknet_v4" else "",
        "engine_global": os.path.basename(engine_global) if model_name != "tracknet_v4" else "",
        "thresholds": {
            "t_track": tracker.t_track,
            "t_local_strong": tracker.t_local_strong,
            "t_coarse": tracker.t_coarse,
            "t_verify": tracker.t_verify,
            "jump_gate": tracker.jump_gate,
            "stationary_frames": tracker.stationary_frames_thresh,
        } if tracker is not None else {},
        "duration_s": round(elapsed_s, 2),
        "ingested_frames": stats["ingested"],
        "processed_frames": stats["processed"],
        "dropped_frames": stats["dropped"],
        "drop_rate_pct": round(drop_rate, 3),
        "effective_fps": round(fps, 3),
        "avg_latency_ms": round(float(np.mean(latencies)), 3) if latencies else 0.0,
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3) if latencies else 0.0,
        "tegrastats_samples": len(steady),
        "avg_total_power_w": round(avg_in_w, 3),
        "peak_total_power_w": round(peak_in_w, 3),
        "avg_gpu_power_w": round(avg_gpu_w, 3),
        "avg_cpu_power_w": round(avg_cpu_w, 3),
        "avg_gpu_util_pct": round(avg_gr3d, 2),
        "avg_gpu_temp_c": round(avg_gpu_t, 2),
        "peak_gpu_temp_c": round(peak_gpu_t, 2),
        "peak_cpu_temp_c": round(peak_cpu_t, 2),
        "peak_ram_mb": peak_ram,
        "fps_per_watt": round(fps_per_w, 3),
        "mj_per_frame": round(mj_per_frame, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Isolated physical Jetson Nano tegrastats power profiler (EdgeHawk v3)")
    parser.add_argument("--model", required=True, choices=["edgehawk_v3", "tracknet_v4"])
    parser.add_argument("--test_root", default="/home/nano/Desktop/tracknet-series-pytorch/dataset/raw/TrackNetV2/Test")
    parser.add_argument("--duration_s", type=float, default=120.0)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--sudo_pass", default="753654")
    parser.add_argument("--engine_local", default="/home/nano/Desktop/tracknet-series-pytorch/weights/edgehawk_v3_local_128.engine")
    parser.add_argument("--engine_global", default="/home/nano/Desktop/tracknet-series-pytorch/weights/edgehawk_v3_global_320.engine")
    parser.add_argument("--engine_v4", default="/home/nano/Desktop/tracknet-series-pytorch/weights/tracknet_v4.engine")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    videos = collect_video_list(args.test_root)
    ts_log = os.path.join(args.out_dir, "power_{}_tegrastats.log".format(args.model))
    out_json = os.path.join(args.out_dir, "power_{}_summary.json".format(args.model))

    res = run_continuous_stream(
        model_name=args.model,
        videos=videos,
        duration_s=args.duration_s,
        engine_local=args.engine_local,
        engine_global=args.engine_global,
        engine_v4=args.engine_v4,
        tegrastats_log=ts_log,
        sudo_pass=args.sudo_pass,
    )
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("POWER_DONE:" + json.dumps(res))


if __name__ == "__main__":
    main()
