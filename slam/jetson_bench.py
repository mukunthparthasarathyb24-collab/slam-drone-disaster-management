"""
jetson_bench.py - time every part of our pipeline on THIS computer (made for the
Jetson, works anywhere), and say whether it keeps up at the rates the drone needs.

Copy the AirSim folder's .py files (and optionally one run folder, a YOLO .pt and a
dataset) to the Jetson, then:
    python3 jetson_bench.py                                  # everything that can run
    python3 jetson_bench.py --run runs/2026-11-30_07-57-16   # SLAM on a real AirSim map
    python3 jetson_bench.py --yolo yolov8n.pt --trt          # + TensorRT FP16 engine (slow export)
    python3 jetson_bench.py --peer 192.168.1.10 --distance 20  # + radio link test at 20 m
Each part is skipped (with the reason) if its packages are missing, so start with
plain numpy + scipy and add opencv / ultralytics later.

What is measured (median and 95th percentile of many repetitions):
  SLAM   IMU step (attitude filter + Kalman predict)        needed: 200 per s
         LiDAR sweep: downsample + scan match (ICP) + map insert, submap rebuild
                                                            needed: 5 per s (0.2 s sweeps)
  CAMERA depth -> 3D points + dense map insert; self-labelling per frame
  YOLO   inference at 256 and 640 px (PyTorch; TensorRT FP16 with --trt)
  FL     IoT-node local training (MLP), YOLO weight aggregation, model sizes,
         and optionally one local YOLO training epoch (--yolo-train DATASET)
  LINK   ping round-trip and iperf3 throughput to --peer, -> time to upload a model
Plus the "distance" view: how far the drone moves during each latency at 1-5 m/s.

Results: bench_<host>_<time>/report.txt and results.json. Run with the drone's
real power mode (sudo nvpmodel -q shows it); `sudo jetson_clocks` gives max clocks.
Timings are of OUR Python code on this board - not of any final optimised version.
Python 3.6+ (JetPack 4) compatible.
"""
import argparse
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


class _CompatRNG(object):
    """np.random.default_rng for old numpy (JetPack 4 ships numpy 1.13)."""
    def __init__(self, seed=0):
        self.r = np.random.RandomState(seed)

    def integers(self, lo, hi=None, size=None):
        return self.r.randint(lo, hi, size)

    def normal(self, loc=0.0, scale=1.0, size=None):
        return self.r.normal(loc, scale, size)

    def uniform(self, lo=0.0, hi=1.0, size=None):
        return self.r.uniform(lo, hi, size)

    def random(self, size=None):
        return self.r.random_sample(size)

    def choice(self, a, size=None, replace=True):
        return self.r.choice(a, size, replace)

    def permutation(self, x):
        return self.r.permutation(x)


def make_rng(seed=0):
    return np.random.default_rng(seed) if hasattr(np.random, "default_rng") else _CompatRNG(seed)


def timeit(fn, n, warmup=2):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts = np.array(ts)
    return {"median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)),
            "max_ms": float(ts.max()), "n": n}


def sh(cmd, timeout=30):
    try:
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out, _ = p.communicate(timeout=timeout)
        return out.decode("utf-8", "replace").strip()
    except Exception as e:
        return "n/a (%s)" % e


def sysinfo():
    info = {"host": socket.gethostname(), "python": platform.python_version(),
            "machine": platform.machine(), "numpy": np.__version__}
    for path, key in (("/proc/device-tree/model", "board"), ("/etc/nv_tegra_release", "l4t")):
        try:
            info[key] = open(path).read().replace("\x00", "").strip().split("\n")[0]
        except Exception:
            pass
    info["power_mode"] = sh("nvpmodel -q 2>/dev/null | head -n 2 | tr '\\n' ' '") or "n/a"
    info["cpu_count"] = os.cpu_count()
    try:
        info["mem_total_GB"] = round(int(open("/proc/meminfo").readline().split()[1]) / 1e6, 2)
    except Exception:
        pass
    for mod in ("scipy", "cv2", "torch", "ultralytics"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "yes")
        except Exception:
            info[mod] = "missing"
    try:
        import torch
        info["cuda"] = bool(torch.cuda.is_available())
        if info["cuda"]:
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        info["cuda"] = False
    return info


# ---------------------------------------------------------------------------
# scene for the SLAM benchmark
# ---------------------------------------------------------------------------
def load_scene(run_dir):
    """Real AirSim geometry: map.ply + the drone's own trajectory (NED frame)."""
    from merge_runs import read_ply_with_t
    P, _ = read_ply_with_t(os.path.join(run_dir, "map.ply"))
    P = P[:, :3].copy()
    P[:, 1] *= -1.0                      # PLY y-left/z-up -> NED y-right/z-down
    P[:, 2] *= -1.0
    import csv
    rows = list(csv.DictReader(open(os.path.join(run_dir, "trajectory.csv"))))
    T = np.array([[float(r["est_x_fwd"]), float(r["est_y_right"]), -float(r["est_alt"]),
                   math.radians(float(r["est_yaw_deg"]))] for r in rows])
    T = T[T[:, 2] < -3.0]                # in flight
    return P, T, "real map from %s (%d points)" % (os.path.basename(os.path.normpath(run_dir)), len(P))


def synthetic_scene(rng):
    g = np.mgrid[-60:60:0.3, -60:60:0.3].reshape(2, -1).T
    pts = [np.column_stack([g, np.zeros(len(g))])]
    for _ in range(40):
        cx, cy = rng.uniform(-50, 50, 2)
        w, d, h = rng.uniform(3, 15), rng.uniform(3, 15), rng.uniform(3, 12)
        for x0 in (cx, cx + w):
            yy, zz = np.mgrid[cy:cy + d:0.25, 0:h:0.25]
            pts.append(np.column_stack([np.full(yy.size, x0), yy.ravel(), -zz.ravel()]))
        for y0 in (cy, cy + d):
            xx, zz = np.mgrid[cx:cx + w:0.25, 0:h:0.25]
            pts.append(np.column_stack([xx.ravel(), np.full(xx.size, y0), -zz.ravel()]))
    P = np.vstack(pts)
    P[:, 2] = -np.abs(P[:, 2])
    T = np.column_stack([np.linspace(-20, 20, 50), np.linspace(-10, 10, 50), np.full(50, -12.0), np.zeros(50)])
    return P, T, "synthetic boxes + ground (%d points)" % len(P)


def st(v):
    v = np.array(v)
    return {"median_ms": float(np.median(v)), "p95_ms": float(np.percentile(v, 95)),
            "max_ms": float(v.max()), "n": int(len(v))}


def bench_slam(args, rng, out):
    import slam_core as S
    P, T, desc = load_scene(args.run) if args.run else synthetic_scene(rng)
    out["scene"] = desc
    prm = S.SlamParams()
    n_raw = int(args.lidar_pts * prm.sweep_period)
    out["lidar_points_per_sweep"] = n_raw
    out["rebuild_every_m"] = prm.submap_rebuild_dist
    out["rebuild_every_s"] = prm.submap_rebuild_time
    # IMU step: attitude filter + Kalman predict, as the estimator does per sample
    att = S.AttitudeFilter(np.eye(3))
    kf = S.PosVelKF(np.zeros(3), np.zeros(3))
    g = np.array([0.01, -0.02, 0.005])
    a = np.array([0.1, 0.0, -9.81])

    def imu():
        att.step(g, a, 0.005)
        kf.predict(att.R @ a + np.array([0, 0, 9.81]), 0.005)
    out["imu_step"] = timeit(imu, 2000)
    out["imu_step"]["needed_per_s"] = 200

    from scipy.spatial import cKDTree
    tree = cKDTree(P[:, :2])
    poses = T[np.linspace(0, len(T) - 1, min(args.n_slam, len(T))).astype(int)]
    t_ds, t_icp, t_ins, t_sub, n_used = [], [], [], [], []
    scans_for_planning = []
    vm = S.VoxelMap(prm.map_voxel if hasattr(prm, "map_voxel") else 0.2)
    for x, y, z, yaw in poses:
        idx = tree.query_ball_point([x, y], 50.0)
        if len(idx) < 500:
            continue
        local = P[idx]
        sel = rng.choice(len(local), min(n_raw, len(local)), replace=len(local) < n_raw)
        scan = local[sel] + rng.normal(0, 0.02, (len(sel), 3))
        # predicted pose slightly off, so ICP has something to correct
        off = np.array([0.3, -0.2, 0.05])
        c, s = math.cos(math.radians(1.0)), math.sin(math.radians(1.0))
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        centre = np.array([x, y, z])
        scan_w = (scan - centre) @ Rz.T + centre + off
        t0 = time.perf_counter()
        sds = S.voxel_downsample(scan_w, prm.scan_voxel)
        t1 = time.perf_counter()
        subpts = local[np.hypot(local[:, 0] - x, local[:, 1] - y) < prm.submap_radius]
        sub = S.Submap(S.voxel_downsample(subpts, prm.submap_voxel))
        t2 = time.perf_counter()
        S.icp_4dof(sds, centre, sub)
        t3 = time.perf_counter()
        vm.insert(scan_w)
        t4 = time.perf_counter()
        scans_for_planning.append((centre.copy(), yaw, scan_w))
        t_ds.append((t1 - t0) * 1000)
        t_sub.append((t2 - t1) * 1000)
        t_icp.append((t3 - t2) * 1000)
        t_ins.append((t4 - t3) * 1000)
        n_used.append(len(sds))

    if t_icp:
        out["sweep_downsample"] = st(t_ds)
        out["scan_match_icp"] = st(t_icp)
        out["map_insert"] = st(t_ins)
        out["submap_rebuild"] = st(t_sub)
        per_sweep = np.array(t_ds) + np.array(t_icp) + np.array(t_ins)
        out["sweep_total_without_rebuild"] = st(per_sweep)
        out["sweep_total_without_rebuild"]["budget_ms"] = prm.sweep_period * 1000
        out["points_after_downsample"] = int(np.median(n_used))
    # --- exploration / trajectory planning on the same scans ---
    try:
        import explore as E
        alt = float(-np.median([c[2] for c, _, _ in scans_for_planning]))
        grid = E.OccupancyGrid2D()
        t_grid = []
        for c, _, sw in scans_for_planning:
            t0 = time.perf_counter()
            grid.update(c, sw, alt)
            t_grid.append((time.perf_counter() - t0) * 1000)
        out["occupancy_grid_update"] = st(t_grid)
        ex = E.Explorer(grid, E.ExploreParams())
        t_plan, n_paths = [], 0
        for c, yw, _ in scans_for_planning[:: max(1, len(scans_for_planning) // 8)]:
            t0 = time.perf_counter()
            wps = ex.plan_frontier(np.asarray(c), yw, alt)
            t_plan.append((time.perf_counter() - t0) * 1000)
            n_paths += int(wps is not None)
        out["frontier_path_plan"] = st(t_plan)
        out["frontier_paths_found"] = "%d of %d" % (n_paths, len(t_plan))
        nav = S.NavParams()
        t_head = []
        for c, yw, sw in scans_for_planning:
            cy, sy = math.cos(yw), math.sin(yw)
            rel = sw - c
            body = np.column_stack([cy * rel[:, 0] + sy * rel[:, 1], -sy * rel[:, 0] + cy * rel[:, 1], rel[:, 2]])
            lvl = body[np.abs(body[:, 2]) < nav.z_band]
            t0 = time.perf_counter()
            S.choose_heading(lvl, 0.3, nav)
            t_head.append((time.perf_counter() - t0) * 1000)
        out["obstacle_avoid_heading"] = st(t_head)
    except Exception as e:
        out["planning"] = "skipped: %s: %s" % (type(e).__name__, e)


def bench_camera(args, rng, out):
    import camera as C
    depth = rng.uniform(3, 40, (256, 256)).astype(np.float32)
    depth[:100] = 1e4                                     # sky
    R, p = np.eye(3), np.array([0.0, 0.0, -12.0])
    dm = C.DenseMapper()
    out["depth_to_points"] = timeit(lambda: C.depth_to_body(depth), 50)
    body = C.depth_to_body(depth)
    out["dense_map_insert"] = timeit(lambda: dm.add(body, R, p), 50)
    try:
        import autolabel as A

        def lab():
            m, _ = A.obstacle_mask(depth, R, p)
            A.split_objects(m, depth, 0.003 * 256 * 256)
        out["self_label_frame"] = timeit(lab, 30)
    except Exception as e:
        out["self_label_frame"] = "skipped: %s" % e


def bench_yolo(args, out):
    import torch
    from ultralytics import YOLO
    dev = 0 if torch.cuda.is_available() else "cpu"
    img = (make_rng(0).random((256, 256, 3)) * 255).astype(np.uint8)
    if args.image:
        import cv2
        img = cv2.imread(args.image)
    m = YOLO(args.yolo)
    for sz in (256, 640):
        def run():
            m.predict(img, imgsz=sz, device=dev, verbose=False, half=bool(dev == 0))
        r = timeit(run, args.n_yolo, warmup=5)
        sp = m.predict(img, imgsz=sz, device=dev, verbose=False, half=bool(dev == 0))[0].speed
        r.update({"device": str(dev), "split_ms": {k: round(v, 2) for k, v in sp.items()}})
        out["yolo_pytorch_%d" % sz] = r
    if args.trt:
        try:
            eng = m.export(format="engine", half=True, imgsz=256, device=dev)
            me = YOLO(eng, task="detect")
            out["yolo_tensorrt_fp16_256"] = timeit(
                lambda: me.predict(img, imgsz=256, device=dev, verbose=False), args.n_yolo, warmup=5)
        except Exception as e:
            out["yolo_tensorrt_fp16_256"] = "failed: %s" % e
    out["yolo_weights_MB_fp32"] = round(sum(v.numel() * 4 for v in m.model.state_dict().values()) / 1e6, 2)
    out["yolo_weights_MB_fp16"] = round(out["yolo_weights_MB_fp32"] / 2, 2)


def bench_fl(args, rng, out):
    import uav_fl as U
    m = U.init_model(rng)
    X = rng.normal(0, 1, (300, 6))
    y = rng.integers(0, 4, 300)
    out["iot_mlp_local_training_2_epochs"] = timeit(lambda: U.train_local(m, X, y, 2, 0.05, rng), 10)
    out["iot_mlp_bytes"] = 4 * U.n_params(m)
    try:
        import torch
        from ultralytics import YOLO
        import fl_yolo as F
        sd = YOLO(args.yolo).model.state_dict()
        sds = [{k: v.clone() for k, v in sd.items()} for _ in range(3)]
        out["yolo_aggregate_3_clients"] = timeit(lambda: F.average_state_dicts(sds, [1, 1, 1]), 5)
    except Exception as e:
        out["yolo_aggregate_3_clients"] = "skipped: %s" % e
    if args.yolo_train:
        try:
            from ultralytics import YOLO
            import torch
            dev = 0 if torch.cuda.is_available() else "cpu"
            mm = YOLO(args.yolo)
            t0 = time.perf_counter()
            mm.train(data=os.path.join(args.yolo_train, "det", "data.yaml"), epochs=1, imgsz=256,
                     batch=8, workers=0, plots=False, verbose=False, device=dev, val=False,
                     project=os.path.join(HERE, "bench_yolo_train"), name="e1", exist_ok=True)
            out["yolo_one_local_epoch_s"] = round(time.perf_counter() - t0, 1)
        except Exception as e:
            out["yolo_one_local_epoch_s"] = "failed: %s" % e


def bench_link(args, out):
    r = {"distance_m": args.distance, "peer": args.peer}
    ping = sh("ping -c 20 -i 0.2 %s" % args.peer, timeout=40)
    for line in ping.splitlines():
        if "min/avg/max" in line or "rtt" in line:
            r["ping_rtt"] = line.split("=")[-1].strip()
        if "packet loss" in line:
            r["packet_loss"] = line.split(",")[2].strip()
    ip = sh("iperf3 -c %s -t 5 -J" % args.peer, timeout=30)
    try:
        j = json.loads(ip)
        bps = j["end"]["sum_received"]["bits_per_second"]
        r["throughput_Mbps"] = round(bps / 1e6, 2)
        for name, mb in (("iot_mlp", out.get("fl", {}).get("iot_mlp_bytes", 720) / 1e6),
                         ("yolo_fp16", out.get("yolo", {}).get("yolo_weights_MB_fp16", 6.0))):
            r["upload_s_%s" % name] = round(mb * 8e6 / bps, 3)
    except Exception:
        r["throughput_Mbps"] = "n/a - start 'iperf3 -s' on the peer (and install iperf3 on both)"
    log = os.path.join(HERE, "link_log.csv")
    new = not os.path.exists(log)
    with open(log, "a") as f:
        if new:
            f.write("time,peer,distance_m,ping_rtt,packet_loss,throughput_Mbps\n")
        f.write("%s,%s,%s,%s,%s,%s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), args.peer, args.distance,
                                        r.get("ping_rtt", ""), r.get("packet_loss", ""), r.get("throughput_Mbps", "")))
    out.update(r)


def verdicts(res):
    lines = []

    def rate_line(name, d, needed_per_s=None, budget_ms=None):
        if not isinstance(d, dict):
            lines.append("  %-34s %s" % (name, d))
            return
        med, p95 = d["median_ms"], d["p95_ms"]
        extra = ""
        if needed_per_s:
            load = p95 * needed_per_s / 10.0
            extra = "needs %d/s -> %.0f%% of one CPU core%s" % (needed_per_s, load, "  TOO SLOW" if load > 100 else "")
        if budget_ms:
            extra = "budget %.0f ms -> %s" % (budget_ms, "OK" if p95 < budget_ms else "TOO SLOW (p95)")
        lines.append("  %-34s median %8.2f ms  p95 %8.2f ms   %s" % (name, med, p95, extra))

    s = res.get("slam", {})
    if s:
        lines.append("SLAM (%s, %s LiDAR points per 0.2 s sweep):" % (s.get("scene"), s.get("lidar_points_per_sweep")))
        rate_line("IMU step", s.get("imu_step"), needed_per_s=200)
        for k in ("sweep_downsample", "scan_match_icp", "map_insert", "submap_rebuild"):
            if k in s:
                rate_line(k, s[k])
        if "sweep_total_without_rebuild" in s:
            rate_line("per sweep (downsample+ICP+insert)", s["sweep_total_without_rebuild"], budget_ms=200)
        if "submap_rebuild" in s:
            lines.append("  submap rebuild runs every %s m flown or %s s; while it runs, LiDAR sweeps queue up"
                         % (s.get("rebuild_every_m"), s.get("rebuild_every_s")))
    if s and ("occupancy_grid_update" in s or "planning" in s):
        lines.append("EXPLORATION / TRAJECTORY PLANNING:")
        if "planning" in s:
            lines.append("  %s" % s["planning"])
        for k, note in (("occupancy_grid_update", "every sweep (5/s)"),
                        ("obstacle_avoid_heading", "every control step (10/s)"),
                        ("frontier_path_plan", "every ~8 s or when a target is reached")):
            if k in s:
                rate_line(k, s[k])
                lines[-1] += "   runs " + note
        if "frontier_paths_found" in s:
            lines.append("  frontier paths found: %s" % s["frontier_paths_found"])
    c = res.get("camera", {})
    if c:
        lines.append("CAMERA (256x256 depth):")
        for k in ("depth_to_points", "dense_map_insert", "self_label_frame"):
            if k in c:
                rate_line(k, c[k])
    y = res.get("yolo", {})
    if isinstance(y, dict) and y:
        lines.append("YOLO (%s):" % y.get("model", ""))
        for k in sorted(k for k in y if k.startswith("yolo_pytorch") or k.startswith("yolo_tensorrt")):
            rate_line(k, y[k])
            if isinstance(y[k], dict):
                lines.append("      -> %.1f frames/s" % (1000.0 / y[k]["median_ms"]))
        lines.append("  weights: %s MB fp32 / %s MB fp16" % (y.get("yolo_weights_MB_fp32"), y.get("yolo_weights_MB_fp16")))
    elif y:
        lines.append("YOLO: %s" % y)
    f = res.get("fl", {})
    if f:
        lines.append("FEDERATED LEARNING:")
        rate_line("IoT MLP local training (2 epochs)", f.get("iot_mlp_local_training_2_epochs"))
        lines.append("  IoT model upload size: %d bytes" % f.get("iot_mlp_bytes", 0))
        rate_line("YOLO aggregation (3 clients)", f.get("yolo_aggregate_3_clients"))
        if "yolo_one_local_epoch_s" in f:
            lines.append("  one local YOLO epoch on the dataset: %s s" % f["yolo_one_local_epoch_s"])
    L = res.get("link", {})
    if L:
        lines.append("LINK to %s at %s m: ping %s, loss %s, throughput %s Mbps"
                     % (L.get("peer"), L.get("distance_m"), L.get("ping_rtt"), L.get("packet_loss"), L.get("throughput_Mbps")))
        for k in L:
            if k.startswith("upload_s_"):
                lines.append("  time to upload %s: %s s" % (k[9:], L[k]))
    # end-to-end: CPU time the whole flight loop needs per second of flight (one Python process)
    if s.get("sweep_total_without_rebuild") and isinstance(c, dict) and c.get("depth_to_points"):
        p95 = lambda d: d["p95_ms"] if isinstance(d, dict) else 0.0
        speed = 2.0
        parts = [("IMU 200/s", 200 * p95(s.get("imu_step"))),
                 ("LiDAR sweep processing 5/s", 5 * p95(s["sweep_total_without_rebuild"])),
                 ("occupancy grid 5/s", 5 * p95(s.get("occupancy_grid_update"))),
                 ("obstacle-avoidance heading 10/s", 10 * p95(s.get("obstacle_avoid_heading"))),
                 ("camera depth -> map 5/s", 5 * (p95(c.get("depth_to_points")) + p95(c.get("dense_map_insert")))),
                 ("submap rebuild (every %.1f s at %.0f m/s)" % (min(s.get("rebuild_every_s", 4.0), s.get("rebuild_every_m", 3.0) / speed), speed),
                  p95(s.get("submap_rebuild")) / min(s.get("rebuild_every_s", 4.0), s.get("rebuild_every_m", 3.0) / speed)),
                 ("frontier re-plan (every ~8 s)", p95(s.get("frontier_path_plan")) / 8.0)]
        per_s = sum(v for _, v in parts)
        verdict = ("fits in real time" if per_s < 700 else
                   "BORDERLINE - little headroom" if per_s <= 1000 else "TOO SLOW for real time")
        lines.append("WHOLE FLIGHT LOOP (SLAM + mapping + planning + camera, p95 times, at %.0f m/s):" % speed)
        lines.append("  %.0f ms of CPU work per 1000 ms of flight -> %.0f%% of one CPU core   %s"
                     % (per_s, per_s / 10.0, verdict))
        for name, v in sorted(parts, key=lambda x: -x[1]):
            lines.append("    %-44s %6.0f ms per s (%2.0f%%)" % (name, v, 100.0 * v / max(per_s, 1e-9)))
        lines.append("  (our code runs as one Python process, so one core is the limit; YOLO on the GPU is extra)")
    # distance moved while waiting for each result
    lat = []
    if s.get("sweep_total_without_rebuild"):
        lat.append(("SLAM update (sweep 200 ms + processing p95)", 200 + s["sweep_total_without_rebuild"]["p95_ms"]))
    for k in sorted(y) if isinstance(y, dict) else []:
        if (k.startswith("yolo_pytorch") or k.startswith("yolo_tensorrt")) and isinstance(y[k], dict):
            lat.append(("%s (camera frame -> boxes, p95)" % k, y[k]["p95_ms"]))
    if lat:
        lines.append("DISTANCE flown during each latency:")
        lines.append("  %-50s %s" % ("", "  ".join("%4d m/s" % v for v in (1, 2, 3, 5))))
        for name, ms in lat:
            lines.append("  %-50s %s" % (name[:50], "  ".join("%5.2f m" % (v * ms / 1000.0) for v in (1, 2, 3, 5))))
        lines.append("  (our explorer flies ~2 m/s and keeps >= 1-3 m from obstacles)")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=None, help="an AirSim run folder (map.ply + trajectory.csv)")
    ap.add_argument("--lidar-pts", type=float, default=37000, help="LiDAR points/s (AirSim delivered ~37k)")
    ap.add_argument("--n-slam", type=int, default=40)
    ap.add_argument("--yolo", default="yolov8n.pt", help=".pt model (e.g. your trained best.pt)")
    ap.add_argument("--image", default=None, help="a real camera frame for YOLO timing")
    ap.add_argument("--n-yolo", type=int, default=100)
    ap.add_argument("--trt", action="store_true", help="also export + time a TensorRT FP16 engine")
    ap.add_argument("--yolo-train", default=None, help="dataset folder (autolabel output) for one local epoch")
    ap.add_argument("--peer", default=None, help="IP of the ground PC for the link test")
    ap.add_argument("--distance", default="", help="distance to the peer for this link test, m")
    ap.add_argument("--skip", default="", help="comma list: slam,camera,yolo,fl")
    args = ap.parse_args()
    skip = set(s.strip() for s in args.skip.split(",") if s.strip())
    rng = make_rng(0)

    res = {"system": sysinfo()}
    print("[*] system:", json.dumps(res["system"]))
    for name, fn in (("slam", lambda o: bench_slam(args, rng, o)), ("camera", lambda o: bench_camera(args, rng, o)),
                     ("yolo", lambda o: bench_yolo(args, o)), ("fl", lambda o: bench_fl(args, rng, o))):
        if name in skip:
            continue
        print("[*] benchmarking %s ..." % name)
        o = {}
        try:
            fn(o)
            if name == "yolo":
                o["model"] = args.yolo
        except Exception as e:
            o = "skipped: %s: %s" % (type(e).__name__, e)
        res[name] = o
    if args.peer:
        print("[*] link test to %s ..." % args.peer)
        o_res = {"fl": res.get("fl", {}) if isinstance(res.get("fl"), dict) else {},
                 "yolo": res.get("yolo", {}) if isinstance(res.get("yolo"), dict) else {}}
        bench_link(args, o_res)
        res["link"] = {k: v for k, v in o_res.items() if k not in ("fl", "yolo")}

    out = os.path.join(HERE, "bench_%s_%s" % (socket.gethostname(), time.strftime("%Y-%m-%d_%H-%M-%S")))
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1, default=str)
    si = res["system"]
    head = ["Pipeline benchmark on %s (%s)" % (si.get("board", si["host"]), time.strftime("%Y-%m-%d %H:%M")),
            "python %s, numpy %s, scipy %s, opencv %s, torch %s (cuda %s), ultralytics %s"
            % (si["python"], si["numpy"], si.get("scipy"), si.get("cv2"), si.get("torch"), si.get("cuda"), si.get("ultralytics")),
            "L4T: %s | power mode: %s | %s CPUs, %s GB RAM"
            % (si.get("l4t", "n/a"), si.get("power_mode"), si.get("cpu_count"), si.get("mem_total_GB")), ""]
    lines = head + verdicts(res)
    for k in ("slam", "camera", "yolo", "fl"):
        if isinstance(res.get(k), str):
            lines.append("%s: %s" % (k.upper(), res[k]))
    lines += ["", "Our Python code, timed on this board. Not a flight test; AirSim scenes / random data as input."]
    open(os.path.join(out, "report.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("[+] saved to", out)


if __name__ == "__main__":
    main()
