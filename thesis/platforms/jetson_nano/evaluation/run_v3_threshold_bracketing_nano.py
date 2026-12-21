# -*- coding: utf-8 -*-
"""
EdgeHawk v3 Coarse-to-Fine Threshold Bracketing (Pinching) Orchestrator for Physical Jetson Nano.
Python 3.6+ compatible. Strictly adheres to threshold-bracketing-protocol and jetson-nano-realtime:
  - Strict zero-leakage Validation Set only (val_manifest.json, 33 rallies, 14,627 frames)
  - Isolated OS subprocess per candidate point (prevents PyCUDA memory fragmentation)
  - 30.0 FPS real-time streaming ingestion + 15-frame TRT warmup + hardware drop accounting
  - Coordinate-wise 3-round coarse-to-fine bracketing across all 6 active v3 thresholds:
      1. t_coarse          (Global Radar coarse proposal threshold)
      2. t_verify          (Native 128x128 secondary verification threshold)
      3. t_local_strong    (Trajectory Gate Path A strong peak threshold)
      4. t_track           (Trajectory Gate Path B faint on-track threshold, <= t_local_strong)
      5. jump_gate         (Dynamic kinematic jump gate base radius in 512x288 coords)
      6. stationary_frames (Causal Rally Boundary FSM dead-ball hold duration)
  - Append-only resumable ledger (ledger.jsonl + ledger.csv + optimal_thresholds_v3.json)
"""

import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
import tempfile
import time


REPO_ROOT = "/home/nano/Desktop/tracknet-series-pytorch"
EVAL_SCRIPT = os.path.join(REPO_ROOT, "thesis/platforms/jetson_nano/evaluation/eval_edgehawk_v3_nano.py")
DEFAULT_MANIFEST = os.path.join(REPO_ROOT, "report_materials/threshold_bracketing/val_manifest.json")
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "report_materials/edgehawk_v3_bracketing")
DEFAULT_LOCAL_ENG = os.path.join(REPO_ROOT, "weights/edgehawk_v3_local_128.engine")
DEFAULT_GLOBAL_ENG = os.path.join(REPO_ROOT, "weights/edgehawk_v3_global_320.engine")

BASE_CONFIG = {
    "t_coarse": 0.32,
    "t_verify": 0.60,
    "t_local_strong": 0.45,
    "t_track": 0.30,
    "jump_gate": 55.0,
    "stationary_frames": 9,
    "t_instant": 1.01,
    "t_global_instant": 1.01,
    "max_miss": 2,
    "rally_end_absent": 30,
    "confirm_rescue": 1,
    "enable_top2": 0,
    "enable_static_fsm": 1,
}

CSV_FIELDS = [
    "timestamp",
    "param",
    "value",
    "round",
    "val_clips",
    "total_frames",
    "dropped_frames",
    "drop_rate_pct",
    "fps",
    "avg_latency_ms",
    "p50_latency_ms",
    "p95_latency_ms",
    "p99_latency_ms",
    "tp",
    "fp",
    "fn",
    "total_visible",
    "precision",
    "recall",
    "f1",
    "background_purity_pct",
    "low_court_recall_pct",
    "tp_mean_err_px",
    "tp_median_err_px",
    "local_ratio_pct",
    "global_ratio_pct",
    "rescue_ratio_pct",
    "rescue_calls",
    "dead_ball_sleep_frames",
    "t_coarse",
    "t_verify",
    "t_local_strong",
    "t_track",
    "jump_gate",
    "stationary_frames",
]


def log(msg):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print("[{}] {}".format(ts, msg), flush=True)


def config_key(param, val, cfg):
    snap = {}
    for k in ("t_coarse", "t_verify", "t_local_strong", "t_track", "jump_gate", "stationary_frames"):
        snap[k] = round(float(cfg[k]), 4) if k != "stationary_frames" else int(cfg[k])
    snap[param] = round(float(val), 4) if param != "stationary_frames" else int(val)
    return (param, snap[param], json.dumps(snap, sort_keys=True))


def load_ledger(jsonl_path):
    records = []
    index = {}
    if not os.path.exists(jsonl_path):
        return records, index
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            records.append(rec)
            k = config_key(rec["param"], rec["value"], rec["config_snapshot"])
            index[k] = rec
    return records, index


def write_csv_from_records(records, csv_path):
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in records:
            snap = r.get("config_snapshot", {})
            row = {
                "timestamp": r.get("timestamp", ""),
                "param": r.get("param", ""),
                "value": r.get("value", ""),
                "round": r.get("round", ""),
                "val_clips": r.get("val_clips", 0),
                "total_frames": r.get("total_frames", 0),
                "dropped_frames": r.get("dropped_frames", 0),
                "drop_rate_pct": r.get("drop_rate_pct", 0.0),
                "fps": r.get("fps", 0.0),
                "avg_latency_ms": r.get("avg_latency_ms", 0.0),
                "p50_latency_ms": r.get("p50_latency_ms", 0.0),
                "p95_latency_ms": r.get("p95_latency_ms", 0.0),
                "p99_latency_ms": r.get("p99_latency_ms", 0.0),
                "tp": r.get("tp", 0),
                "fp": r.get("fp", 0),
                "fn": r.get("fn", 0),
                "total_visible": r.get("total_visible", 0),
                "precision": r.get("precision", 0.0),
                "recall": r.get("recall", 0.0),
                "f1": r.get("f1", 0.0),
                "background_purity_pct": r.get("background_purity_pct", 0.0),
                "low_court_recall_pct": r.get("low_court_recall_pct", 0.0),
                "tp_mean_err_px": r.get("tp_mean_err_px", 0.0),
                "tp_median_err_px": r.get("tp_median_err_px", 0.0),
                "local_ratio_pct": r.get("local_ratio_pct", 0.0),
                "global_ratio_pct": r.get("global_ratio_pct", 0.0),
                "rescue_ratio_pct": r.get("rescue_ratio_pct", 0.0),
                "rescue_calls": r.get("rescue_calls", 0),
                "dead_ball_sleep_frames": r.get("dead_ball_sleep_frames", 0),
                "t_coarse": snap.get("t_coarse", ""),
                "t_verify": snap.get("t_verify", ""),
                "t_local_strong": snap.get("t_local_strong", ""),
                "t_track": snap.get("t_track", ""),
                "jump_gate": snap.get("jump_gate", ""),
                "stationary_frames": snap.get("stationary_frames", ""),
            }
            writer.writerow(row)


def run_candidate(param, val, round_idx, cfg, args, records, index, jsonl_path, csv_path):
    run_cfg = dict(cfg)
    run_cfg[param] = int(val) if param == "stationary_frames" else float(val)
    # Enforce invariant t_track <= t_local_strong whenever sweeping t_local_strong
    if param == "t_local_strong" and run_cfg["t_track"] > run_cfg["t_local_strong"]:
        run_cfg["t_track"] = round(max(0.05, run_cfg["t_local_strong"] - 0.05), 2)

    key = config_key(param, run_cfg[param], run_cfg)
    if key in index:
        rec = index[key]
        log(
            "CACHE HIT  param={} val={} (R{}) -> P={:.2f}% R={:.2f}% F1={:.2f}% drops={} avg={:.2f}ms".format(
                param, run_cfg[param], round_idx, rec["precision"], rec["recall"], rec["f1"],
                rec["dropped_frames"], rec["avg_latency_ms"]
            )
        )
        return rec

    tmp_fd, tmp_json = tempfile.mkstemp(prefix="ev3_br_", suffix=".json")
    os.close(tmp_fd)
    env = os.environ.copy()
    env["OPENBLAS_CORETYPE"] = "ARMV8"
    gomp = "/usr/lib/aarch64-linux-gnu/libgomp.so.1"
    cur_ld = env.get("LD_PRELOAD", "").strip(":")
    if gomp not in cur_ld:
        env["LD_PRELOAD"] = "{}:{}".format(gomp, cur_ld) if cur_ld else gomp

    cmd = [
        sys.executable,
        EVAL_SCRIPT,
        "--mode", "val",
        "--manifest", args.manifest,
        "--engine_local", args.engine_local,
        "--engine_global", args.engine_global,
        "--t_track", str(run_cfg["t_track"]),
        "--t_local_strong", str(run_cfg["t_local_strong"]),
        "--t_coarse", str(run_cfg["t_coarse"]),
        "--t_verify", str(run_cfg["t_verify"]),
        "--t_instant", str(run_cfg["t_instant"]),
        "--t_global_instant", str(run_cfg["t_global_instant"]),
        "--max_miss", str(run_cfg["max_miss"]),
        "--jump_gate", str(run_cfg["jump_gate"]),
        "--stationary_frames", str(run_cfg["stationary_frames"]),
        "--rally_end_absent", str(run_cfg["rally_end_absent"]),
        "--confirm_rescue", str(run_cfg["confirm_rescue"]),
        "--enable_top2", str(run_cfg["enable_top2"]),
        "--enable_static_fsm", str(run_cfg["enable_static_fsm"]),
        "--out_json", tmp_json,
    ]

    log("LAUNCHING  param={} val={} (R{}) | cfg={}".format(
        param, run_cfg[param], round_idx,
        {k: run_cfg[k] for k in ("t_coarse", "t_verify", "t_local_strong", "t_track", "jump_gate", "stationary_frames")}
    ))
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    dt_s = time.time() - t0
    if proc.returncode != 0 or not os.path.exists(tmp_json) or os.path.getsize(tmp_json) == 0:
        log("ERROR subprocess failed rc={} ({:.1f}s):\n{}".format(proc.returncode, dt_s, proc.stdout[-1500:]))
        if os.path.exists(tmp_json):
            os.remove(tmp_json)
        raise RuntimeError("Subprocess failed for {}={}".format(param, run_cfg[param]))

    with open(tmp_json, "r", encoding="utf-8") as f:
        res = json.load(f)
    os.remove(tmp_json)

    pm = res.get("per_mode_latency", {})
    rb = res.get("rally_boundary", {})
    rec = {
        "timestamp": datetime.datetime.now().isoformat(),
        "param": param,
        "value": run_cfg[param],
        "round": int(round_idx),
        "config_snapshot": {k: run_cfg[k] for k in ("t_coarse", "t_verify", "t_local_strong", "t_track", "jump_gate", "stationary_frames")},
        "val_clips": res.get("clips", 0),
        "total_frames": res.get("total_frames", 0),
        "dropped_frames": res.get("dropped_frames", 0),
        "drop_rate_pct": res.get("drop_rate_pct", 0.0),
        "fps": res.get("fps", 0.0),
        "avg_latency_ms": res.get("avg_latency_ms", 0.0),
        "p50_latency_ms": res.get("p50_latency_ms", 0.0),
        "p95_latency_ms": res.get("p95_latency_ms", 0.0),
        "p99_latency_ms": res.get("p99_latency_ms", 0.0),
        "tp": res.get("tp", 0),
        "fp": res.get("fp", 0),
        "fn": res.get("fn", 0),
        "total_visible": res.get("total_visible", 0),
        "precision": res.get("precision", 0.0),
        "recall": res.get("recall", 0.0),
        "f1": res.get("f1", 0.0),
        "background_purity_pct": res.get("background_purity_pct", 0.0),
        "low_court_recall_pct": res.get("low_court_recall_pct", 0.0),
        "tp_mean_err_px": res.get("tp_mean_err_px", 0.0),
        "tp_median_err_px": res.get("tp_median_err_px", 0.0),
        "local_ratio_pct": pm.get("LOCAL_CRUISE", {}).get("share_pct", 0.0),
        "global_ratio_pct": pm.get("GLOBAL_SEARCH", {}).get("share_pct", 0.0),
        "rescue_ratio_pct": pm.get("SAME_FRAME_RESCUE", {}).get("share_pct", 0.0),
        "rescue_calls": pm.get("SAME_FRAME_RESCUE", {}).get("count", 0),
        "dead_ball_sleep_frames": rb.get("dead_ball_sleep_frames", 0),
    }

    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    records.append(rec)
    index[key] = rec
    write_csv_from_records(records, csv_path)

    log(
        "COMPLETED  param={} val={} (R{}, {:.1f}s) -> P={:.2f}% R={:.2f}% F1={:.2f}% drops={} ({:.3f}%) avg={:.2f}ms P95={:.2f}ms".format(
            param, run_cfg[param], round_idx, dt_s,
            rec["precision"], rec["recall"], rec["f1"],
            rec["dropped_frames"], rec["drop_rate_pct"], rec["avg_latency_ms"], rec["p95_latency_ms"]
        )
    )
    return rec


def select_best(evaluated, min_precision=96.0):
    """
    Primary selection: feasible real-time (drop_rate <= 0.5%, avg_latency < 33.3 ms) AND precision >= min_precision,
    maximizing F1 (tie-breakers: fewer drops, lower latency, higher precision).
    Fallback if no point achieves precision >= min_precision: feasible real-time maximizing balanced (0.6*P + 0.4*F1).
    """
    rt_ok = [r for r in evaluated if r["drop_rate_pct"] <= 0.5 and r["avg_latency_ms"] < 33.3]
    if not rt_ok:
        rt_ok = evaluated
    p_ok = [r for r in rt_ok if r["precision"] >= min_precision]
    if p_ok:
        return max(p_ok, key=lambda r: (round(r["f1"], 4), -r["dropped_frames"], -r["avg_latency_ms"], r["precision"]))
    return max(rt_ok, key=lambda r: (0.6 * r["precision"] + 0.4 * r["f1"], -r["dropped_frames"], -r["avg_latency_ms"]))


def round_val(v, decimals, is_int):
    if is_int:
        return int(round(v))
    return round(float(v), decimals)


def bracket_parameter(spec, cfg, args, records, index, jsonl_path, csv_path):
    param = spec["param"]
    d_min = spec["d_min"]
    d_max = spec["d_max"]
    eps = spec["eps"]
    decimals = spec["decimals"]
    is_int = spec["is_int"]
    anchors = spec["anchors"]

    log("============================================================")
    log("BRACKETING PARAM: {} | domain=[{}, {}] eps={} anchors={}".format(param, d_min, d_max, eps, anchors))
    log("============================================================")

    evaluated_by_val = {}

    # Round 1: Full-domain coarse probes
    for v in anchors:
        rv = round_val(v, decimals, is_int)
        rec = run_candidate(param, rv, 1, cfg, args, records, index, jsonl_path, csv_path)
        evaluated_by_val[rv] = rec

    # Rounds 2..4: Coarse-to-fine pinching until bracket half-width <= eps
    for rnd in (2, 3, 4):
        sorted_vals = sorted(evaluated_by_val.keys())
        best_rec = select_best(list(evaluated_by_val.values()), min_precision=args.min_precision)
        best_v = best_rec["value"]
        idx_b = sorted_vals.index(best_v)
        left_v = sorted_vals[idx_b - 1] if idx_b > 0 else d_min
        right_v = sorted_vals[idx_b + 1] if idx_b < len(sorted_vals) - 1 else d_max

        half_w = max(best_v - left_v, right_v - best_v)
        log("Round {} check for {}: best={} (P={:.2f}%, R={:.2f}%, F1={:.2f}%), bracket=[{}, {}], half_w={:.4f}".format(
            rnd, param, best_v, best_rec["precision"], best_rec["recall"], best_rec["f1"], left_v, right_v, half_w
        ))

        if is_int:
            probes = []
            for cand in (best_v - 1, best_v + 1):
                if d_min <= cand <= d_max and cand not in evaluated_by_val:
                    probes.append(cand)
            if not probes:
                log("Discrete convergence reached for {}: neighbors of {} already evaluated.".format(param, best_v))
                break
        else:
            if half_w <= eps + 1e-9:
                log("Continuous convergence reached for {}: half_w={:.4f} <= eps={:.4f}.".format(param, half_w, eps))
                break
            probes = []
            if (best_v - left_v) > eps + 1e-9:
                ml = round_val((left_v + best_v) * 0.5, decimals, False)
                if ml not in evaluated_by_val and d_min <= ml <= d_max:
                    probes.append(ml)
            if (right_v - best_v) > eps + 1e-9:
                mr = round_val((best_v + right_v) * 0.5, decimals, False)
                if mr not in evaluated_by_val and d_min <= mr <= d_max:
                    probes.append(mr)
            if not probes:
                log("No new distinct probes within precision for {}; stopping.".format(param))
                break

        for pv in probes:
            rec = run_candidate(param, pv, rnd, cfg, args, records, index, jsonl_path, csv_path)
            evaluated_by_val[pv] = rec

    all_recs = [evaluated_by_val[k] for k in sorted(evaluated_by_val.keys())]
    best_constrained = select_best(all_recs, min_precision=args.min_precision)
    best_unconstrained = max(
        [r for r in all_recs if r["drop_rate_pct"] <= 0.5 and r["avg_latency_ms"] < 33.3] or all_recs,
        key=lambda r: (r["f1"], -r["dropped_frames"], -r["avg_latency_ms"])
    )
    log(
        "LOCKED {}* = {} (P={:.2f}%, R={:.2f}%, F1={:.2f}%, drops={}) | Unconstrained Max-F1 val={} (P={:.2f}%, R={:.2f}%, F1={:.2f}%)".format(
            param, best_constrained["value"], best_constrained["precision"], best_constrained["recall"],
            best_constrained["f1"], best_constrained["dropped_frames"],
            best_unconstrained["value"], best_unconstrained["precision"], best_unconstrained["recall"],
            best_unconstrained["f1"]
        )
    )
    return best_constrained, best_unconstrained, all_recs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--engine_local", default=DEFAULT_LOCAL_ENG)
    parser.add_argument("--engine_global", default=DEFAULT_GLOBAL_ENG)
    parser.add_argument("--min_precision", type=float, default=96.0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    jsonl_path = os.path.join(args.out_dir, "ledger.jsonl")
    csv_path = os.path.join(args.out_dir, "ledger.csv")
    opt_path = os.path.join(args.out_dir, "optimal_thresholds_v3.json")

    records, index = load_ledger(jsonl_path)
    log("Loaded {} existing ledger records from {}".format(len(records), jsonl_path))

    cfg = dict(BASE_CONFIG)
    summary = {
        "protocol": "threshold-bracketing-protocol (EdgeHawk v3, 6 active parameters)",
        "engine_local": os.path.basename(args.engine_local),
        "engine_global": os.path.basename(args.engine_global),
        "val_manifest": args.manifest,
        "min_precision_constraint": args.min_precision,
        "started_at": datetime.datetime.now().isoformat(),
        "parameters": {},
    }

    # Sequential coordinate-wise bracketing in pipeline execution order
    specs_1_to_3 = [
        {"param": "t_coarse", "d_min": 0.05, "d_max": 0.85, "eps": 0.025, "decimals": 2, "is_int": False,
         "anchors": [0.05, 0.25, 0.45, 0.65, 0.85]},
        {"param": "t_verify", "d_min": 0.20, "d_max": 0.90, "eps": 0.025, "decimals": 2, "is_int": False,
         "anchors": [0.20, 0.38, 0.56, 0.74, 0.90]},
        {"param": "t_local_strong", "d_min": 0.20, "d_max": 0.85, "eps": 0.025, "decimals": 2, "is_int": False,
         "anchors": [0.20, 0.36, 0.52, 0.68, 0.85]},
    ]

    for sp in specs_1_to_3:
        best_c, best_u, recs = bracket_parameter(sp, cfg, args, records, index, jsonl_path, csv_path)
        cfg[sp["param"]] = best_c["value"]
        summary["parameters"][sp["param"]] = {
            "optimal_constrained": best_c["value"],
            "constrained_metrics": {"precision": best_c["precision"], "recall": best_c["recall"], "f1": best_c["f1"], "dropped_frames": best_c["dropped_frames"]},
            "optimal_unconstrained_f1": best_u["value"],
            "unconstrained_metrics": {"precision": best_u["precision"], "recall": best_u["recall"], "f1": best_u["f1"], "dropped_frames": best_u["dropped_frames"]},
            "num_evaluated": len(recs),
        }
        with open(opt_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    # Parameter 4: t_track bounded strictly by [0.05, t_local_strong*]
    t_hi = round(min(0.80, float(cfg["t_local_strong"])), 2)
    t_anchors = sorted(set([
        round(0.05 + (t_hi - 0.05) * frac, 2) for frac in (0.0, 0.25, 0.50, 0.75, 1.0)
    ]))
    spec_4_to_6 = [
        {"param": "t_track", "d_min": 0.05, "d_max": t_hi, "eps": 0.025, "decimals": 2, "is_int": False,
         "anchors": t_anchors},
        {"param": "jump_gate", "d_min": 25.0, "d_max": 95.0, "eps": 5.0, "decimals": 1, "is_int": False,
         "anchors": [25.0, 42.5, 60.0, 77.5, 95.0]},
        {"param": "stationary_frames", "d_min": 3, "d_max": 15, "eps": 1, "decimals": 0, "is_int": True,
         "anchors": [3, 6, 9, 12, 15]},
    ]

    for sp in spec_4_to_6:
        best_c, best_u, recs = bracket_parameter(sp, cfg, args, records, index, jsonl_path, csv_path)
        cfg[sp["param"]] = best_c["value"]
        summary["parameters"][sp["param"]] = {
            "optimal_constrained": best_c["value"],
            "constrained_metrics": {"precision": best_c["precision"], "recall": best_c["recall"], "f1": best_c["f1"], "dropped_frames": best_c["dropped_frames"]},
            "optimal_unconstrained_f1": best_u["value"],
            "unconstrained_metrics": {"precision": best_u["precision"], "recall": best_u["recall"], "f1": best_u["f1"], "dropped_frames": best_u["dropped_frames"]},
            "num_evaluated": len(recs),
        }
        with open(opt_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    summary["completed_at"] = datetime.datetime.now().isoformat()
    summary["final_optimal_config"] = {
        k: cfg[k] for k in ("t_coarse", "t_verify", "t_local_strong", "t_track", "jump_gate", "stationary_frames")
    }
    with open(opt_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    log("ALL 6 EDGEHAWK V3 THRESHOLDS BRACKETED SUCCESSFULLY! Saved: " + opt_path)


if __name__ == "__main__":
    main()
