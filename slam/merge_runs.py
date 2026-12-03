"""
merge_runs.py - join the maps of several flights into one bigger map.

Every flight takes off from the same spawn point facing the same way, so each
run's map is already in the same frame (x forward at take-off, y left, z up).
What goes wrong is the END of each flight: once the drone loses track, anything
it records is misplaced. So for every run this script

  1. finds how long the drone stayed well localised, using ONLY the drone's
     own estimate (trajectory.csv column `fix_age_s` - never ground truth),
     see trusted_until() for the rule,
  2. keeps only map points recorded in that part
       - runs from v8 on store a time per point (t_s) -> exact cut
       - older runs have no times -> fallback: keep points within --near m of the
         part of the path flown before getting lost (cruder)
  3. fine-aligns each run to the merged map so far with ICP (x, y, z, yaw only;
     refused if it wants to move a run more than --max-shift m or --max-yaw deg)
  4. merges, downsamples, removes outliers, and writes binary PLY files.

Output folder runs/merged_<time>/ :
    merged_map.ply        one cloud, coloured by height (+ height_m field)
    merged_by_run.ply     same points coloured per run (to check overlaps)
    merged_paths.ply      each run's trusted path
    merged_top.png        top-down height image
    merge_report.txt      what was kept from each run and how it was aligned

Usage (WSL, in the AirSim folder):
    python3 merge_runs.py runs/2026-11-29_13-03-19 runs/2026-11-29_13-08-22
    python3 merge_runs.py --all                    # every run folder in runs/
    python3 merge_runs.py --all --since 2026-11-29 # only runs from that day on
Options: --no-camera, --voxel 0.1, --near 30, --max-fix-age 1.0, --margin 2.0, --max-jump 1.0
"""
import argparse
import csv
import glob
import math
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

import clean_maps


# ---------------------------------------------------------------------------
# reading a run
# ---------------------------------------------------------------------------
def read_ply_with_t(path):
    """Returns (pts Nx3 in the PLY frame: x fwd, y left, z up, t or None)."""
    with open(path, "rb") as f:
        n, binary, props = 0, False, []
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            if line.startswith("format"):
                binary = "binary" in line
            elif line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                props.append((line.split()[1], line.split()[2]))
            elif line == "end_header":
                break
        names = [p[1] for p in props]
        if binary:
            dt = np.dtype([(nm, "<f4" if tp == "float" else "u1") for (tp, nm) in props])
            a = np.frombuffer(f.read(n * dt.itemsize), dtype=dt, count=n)
            P = np.column_stack([a["x"], a["y"], a["z"]]).astype(np.float64)
            t = a["t_s"].astype(np.float64) if "t_s" in names else None
            return P, t
        cols = [names.index("x"), names.index("y"), names.index("z")]
        if "t_s" in names:
            cols.append(names.index("t_s"))
        data = np.loadtxt(f, max_rows=n, usecols=cols, ndmin=2)
        return data[:, :3], (data[:, 3] if data.shape[1] > 3 else None)


def read_trajectory(run_dir):
    rows = list(csv.DictReader(open(os.path.join(run_dir, "trajectory.csv"))))
    t = np.array([float(r["t_s"]) for r in rows])
    lost = np.array([float(r["lost"]) > 0.5 for r in rows])
    fix_age = np.array([min(float(r["fix_age_s"]), 1e3) for r in rows])
    # own estimate, converted to the PLY frame (y left, z up)
    est = np.array([[float(r["est_x_fwd"]), -float(r["est_y_right"]), float(r["est_alt"])] for r in rows])
    # truth is read ONLY for the report's scoring line
    gt = np.array([[float(r["gt_x_fwd"]), -float(r["gt_y_right"]), float(r["gt_alt"])] for r in rows])
    return t, lost, est, gt, fix_age


def trusted_until(t, fix_age, est, max_fix_age=1.0, max_jump=1.0, margin=2.0):
    """Time up to which the drone's OWN estimate says it was well localised.

    - take-off/climb is ignored (until ~90% of cruise height)
    - cut at the first stretch with no accepted LiDAR scan match for more than
      max_fix_age s - unless, when matches came back, the estimate jumped by less
      than max_jump m (then it was not really off and the run continues)
    - then drop `margin` s before the cut (the error grows during the seconds
      before matching visibly fails)
    Chosen on the AirSim runs of 25-29 Nov: cutting at the 'lost' flag (3 s
    without a match) kept parts up to 15 m off; this rule kept <= 1.4 m on all
    runs except one whose estimate was broken anyway. Only 11 runs - re-check.
    Returns (t_start, t_end, i_start, i_end)."""
    flying = np.where(est[:, 2] > 1.0)[0]
    if len(flying) == 0:
        return t[0], t[0], 0, 0
    cruise = np.median(est[flying, 2])
    up = np.where(est[:, 2] >= 0.9 * cruise)[0]
    i0 = up[0] if len(up) else flying[0]
    bad = fix_age > max_fix_age
    n, i, i_cut = len(t), i0, len(t) - 1
    while i < n:
        if bad[i]:
            j = i
            while j < n and bad[j]:
                j += 1
            if j >= n:
                i_cut = i
                break
            k = min(j + 5, n - 1)
            jump = float(np.linalg.norm(est[k, :2] - est[j - 1, :2]))
            expected = float(np.linalg.norm(est[j - 1, :2] - est[max(i0, j - 6), :2]))
            if jump - expected > max_jump:
                i_cut = i
                break
            i = j
        else:
            i += 1
    i_end = max(0, int(np.searchsorted(t, t[i_cut] - margin)))
    i_end = min(i_end, i_cut)
    return t[0], t[i_end], 0, i_end


# ---------------------------------------------------------------------------
# 4-DOF ICP (x, y, z, yaw) - point-to-point, robust
# ---------------------------------------------------------------------------
def icp_4dof(src, dst, iters=30, max_corr=2.0):
    """Align src to dst. Returns (R 3x3 yaw-only, t 3, rms_before, rms_after, n_pairs)."""
    tree = cKDTree(dst)
    R, tr = np.eye(3), np.zeros(3)
    d0, _ = tree.query(src, distance_upper_bound=max_corr)
    ok0 = np.isfinite(d0)
    rms0 = float(np.sqrt(np.mean(d0[ok0] ** 2))) if ok0.sum() > 50 else float("nan")
    for _ in range(iters):
        S = src @ R.T + tr
        d, j = tree.query(S, distance_upper_bound=max_corr)
        ok = np.isfinite(d)
        if ok.sum() < 200:
            break
        a, b = S[ok], dst[j[ok]]
        w = 1.0 / np.maximum(d[ok], 0.05)                       # down-weight far pairs
        ca, cb = np.average(a, 0, w), np.average(b, 0, w)
        A, B = a - ca, b - cb
        # yaw-only rotation: closed form in the xy plane
        sxx = np.sum(w * (A[:, 0] * B[:, 0] + A[:, 1] * B[:, 1]))
        sxy = np.sum(w * (A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]))
        dyaw = math.atan2(sxy, sxx)
        c, s = math.cos(dyaw), math.sin(dyaw)
        dR = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        dt = cb - dR @ ca
        R, tr = dR @ R, dR @ tr + dt
        if abs(dyaw) < 1e-5 and np.linalg.norm(dt) < 1e-4:
            break
        max_corr = max(0.5, max_corr * 0.85)
    S = src @ R.T + tr
    d, _ = tree.query(S, distance_upper_bound=1.0)
    ok = np.isfinite(d)
    rms1 = float(np.sqrt(np.mean(d[ok] ** 2))) if ok.sum() > 50 else float("nan")
    return R, tr, rms0, rms1, int(ok.sum())


# ---------------------------------------------------------------------------
def load_run(run_dir, args):
    t, lost, est, gt, fix_age = read_trajectory(run_dir)
    t_start, t_end, _, i_end = trusted_until(t, fix_age, est, args.max_fix_age, args.max_jump, args.margin)
    # sanity: the drone cruises at ~2 m/s; an estimate "moving" much faster is broken
    seg_t = np.maximum(np.diff(t[: i_end + 1]), 1e-3)
    seg_d = np.linalg.norm(np.diff(est[: i_end + 1, :2], axis=0), axis=1)
    vmax = float((seg_d / seg_t).max()) if len(seg_d) else 0.0
    files = ["map.ply"] + (["map_dense.ply"] if args.camera else [])
    clouds, method = [], None
    for fn in files:
        p = os.path.join(run_dir, fn)
        if not os.path.exists(p):
            continue
        P, tp = read_ply_with_t(p)
        if tp is not None:
            keep = tp <= t_end
            method = "per-point time"
        else:
            path = est[: max(i_end, 1) + 1]
            d, _ = cKDTree(path[:, :2]).query(P[:, :2])
            keep = d < args.near
            method = "near trusted path (no point times in this run)"
        clouds.append(P[keep])
    P = np.vstack(clouds) if clouds else np.empty((0, 3))
    traj = est[: i_end + 1]
    err = np.linalg.norm(est[: i_end + 1, :2] - gt[: i_end + 1, :2], axis=1)
    seg = float(seg_d.sum())
    return dict(name=os.path.basename(os.path.normpath(run_dir)), pts=P, traj=traj,
                trusted_s=t_end - t_start, trusted_m=seg, method=method, vmax=vmax,
                score_err_max=float(err.max()) if len(err) else float("nan"),
                score_err_end=float(err[-1]) if len(err) else float("nan"))


def run_colors(k):
    pal = np.array([[230, 25, 75], [60, 180, 75], [0, 130, 200], [245, 130, 48], [145, 30, 180],
                    [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212], [0, 128, 128]])
    return pal[k % len(pal)]


def write_ply_rgb(path, P, C):
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    a = np.empty(len(P), dtype=dt)
    a["x"], a["y"], a["z"] = P[:, 0], P[:, 1], P[:, 2]
    a["red"], a["green"], a["blue"] = C[:, 0], C[:, 1], C[:, 2]
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
                 % len(P)).encode("ascii"))
        f.write(a.tobytes())


def top_image(P, path, res=0.5):
    import cv2
    if len(P) == 0:
        return
    lo, hi = P[:, :2].min(0), P[:, :2].max(0)
    nx, ny = (np.floor((hi - lo) / res).astype(int) + 1)
    # image rows = forward (x, top = far ahead), columns = left (y, left side = +y)
    r = (nx - 1) - np.floor((P[:, 0] - lo[0]) / res).astype(int)
    c = (ny - 1) - np.floor((P[:, 1] - lo[1]) / res).astype(int)
    img = np.full((nx, ny), -1e9)
    np.maximum.at(img, (r, c), P[:, 2])
    has = img > -1e8
    z = np.where(has, img, 0)
    zlo, zhi = np.percentile(z[has], 1), np.percentile(z[has], 99)
    v = np.clip((z - zlo) / max(zhi - zlo, 1e-6), 0, 1)
    rgb = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    rgb[~has] = 30
    # take-off point
    r0, c0 = int((nx - 1) - (0 - lo[0]) / res), int((ny - 1) - (0 - lo[1]) / res)
    if 0 <= r0 < nx and 0 <= c0 < ny:
        cv2.circle(rgb, (c0, r0), 3, (255, 255, 255), -1)
    scale = max(1, int(900 / max(rgb.shape[:2])))
    rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    cv2.putText(rgb, "top view (up = forward at take-off, white dot = take-off), height %.1f..%.1f m" % (zlo, zhi),
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imwrite(path, rgb)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--all", action="store_true", help="every folder in runs/ with a trajectory.csv")
    ap.add_argument("--since", default=None, help="with --all: only runs whose name >= this (e.g. 2026-11-29)")
    ap.add_argument("--no-camera", dest="camera", action="store_false", help="LiDAR map only")
    ap.add_argument("--voxel", type=float, default=0.10)
    ap.add_argument("--near", type=float, default=30.0, help="fallback trim distance (old runs), m")
    ap.add_argument("--min-trusted", type=float, default=10.0, help="skip runs localised for less than this, s")
    ap.add_argument("--max-shift", type=float, default=3.0, help="refuse ICP moving a run more than this, m")
    ap.add_argument("--max-yaw", type=float, default=5.0, help="refuse ICP rotating a run more than this, deg")
    ap.add_argument("--max-fix-age", type=float, default=1.0,
                    help="cut where no LiDAR scan match was accepted for longer than this, s")
    ap.add_argument("--max-jump", type=float, default=1.0,
                    help="...unless the estimate jumped less than this when matching resumed, m")
    ap.add_argument("--margin", type=float, default=2.0, help="also drop this many s before the cut")
    ap.add_argument("--max-speed", type=float, default=15.0,
                    help="skip runs whose kept estimate moves faster than this (broken), m/s")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    runs = list(args.runs)
    if args.all:
        runs += sorted(os.path.dirname(p) for p in glob.glob(os.path.join("runs", "*", "trajectory.csv"))
                       if not os.path.basename(os.path.dirname(p)).startswith("merged"))
        if args.since:
            runs = [r for r in runs if os.path.basename(r) >= args.since]
    runs = [r for r in dict.fromkeys(runs) if os.path.exists(os.path.join(r, "trajectory.csv"))]
    if not runs:
        sys.exit("no runs given (folders with trajectory.csv). Try --all")

    out = args.out or os.path.join("runs", "merged_" + time.strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(out, exist_ok=True)
    print("[*] loading %d runs ..." % len(runs))
    loaded = []
    for r in runs:
        try:
            L = load_run(r, args)
        except Exception as e:
            print("  [!] %s skipped: %s" % (r, e))
            continue
        if L["vmax"] > args.max_speed:
            tag = "SKIP (estimate jumps at %.0f m/s - broken)" % L["vmax"]
        elif L["trusted_s"] < args.min_trusted or len(L["pts"]) < 1000:
            tag = "SKIP (too short)"
        else:
            tag = "ok"
        print("  %-22s localised %5.1f s / %5.1f m, %7d points kept  [%s]  %s"
              % (L["name"], L["trusted_s"], L["trusted_m"], len(L["pts"]), L["method"], tag))
        if tag == "ok":
            loaded.append(L)
    if not loaded:
        sys.exit("no usable runs")

    # best-localised run first: it becomes the reference
    loaded.sort(key=lambda L: -L["trusted_m"])
    ref = loaded[0]
    merged = clean_maps.voxel_down(ref["pts"], args.voxel)
    by_run = [(merged, 0)]
    ref["align"] = "reference"
    for k, L in enumerate(loaded[1:], start=1):
        src = clean_maps.voxel_down(L["pts"], args.voxel)
        R, tr, rms0, rms1, n = icp_4dof(clean_maps.voxel_down(src, 0.5), clean_maps.voxel_down(merged, 0.3))
        yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        if n < 500:
            L["align"] = "no overlap with the map so far (%d pairs) - kept as recorded" % n
        elif np.linalg.norm(tr) > args.max_shift or abs(yaw) > args.max_yaw:
            L["align"] = ("ICP wanted %.2f m / %.1f deg - refused, kept as recorded" % (np.linalg.norm(tr), yaw))
        elif not (rms1 < rms0):
            L["align"] = "ICP did not improve overlap (%.2f -> %.2f m) - kept as recorded" % (rms0, rms1)
        else:
            src = src @ R.T + tr
            L["traj"] = L["traj"] @ R.T + tr
            L["align"] = ("shifted %.2f m, rotated %.2f deg; overlap residual %.2f -> %.2f m (%d pairs)"
                          % (np.linalg.norm(tr), yaw, rms0, rms1, n))
        merged = np.vstack([merged, src])
        by_run.append((src, k))
        print("  align %-22s %s" % (L["name"], L["align"]))

    print("[*] downsampling + outlier removal ...")
    final = clean_maps.sor(clean_maps.voxel_down(merged, args.voxel), 8, 1.5)
    clean_maps.write_ply_binary(os.path.join(out, "merged_map.ply"), final)
    Pr = np.vstack([clean_maps.voxel_down(p, 0.2) for p, _ in by_run])
    Cr = np.vstack([np.tile(run_colors(k), (len(clean_maps.voxel_down(p, 0.2)), 1)) for p, k in by_run])
    write_ply_rgb(os.path.join(out, "merged_by_run.ply"), Pr, Cr.astype(np.uint8))
    paths, pcols = [], []
    for k, L in enumerate(loaded):
        T = L["traj"]
        if len(T) > 1:
            n = np.maximum(1, (np.linalg.norm(np.diff(T, axis=0), axis=1) / 0.1).astype(int))
            seg = [T[i] + (T[i + 1] - T[i]) * (np.arange(1, n[i] + 1)[:, None] / n[i]) for i in range(len(T) - 1)]
            D = np.vstack([T[:1]] + seg)
            paths.append(D)
            pcols.append(np.tile(run_colors(k), (len(D), 1)))
    if paths:
        write_ply_rgb(os.path.join(out, "merged_paths.ply"), np.vstack(paths), np.vstack(pcols).astype(np.uint8))
    try:
        top_image(final, os.path.join(out, "merged_top.png"))
    except Exception as e:
        print("  [!] top image skipped:", e)

    ext = final.max(0) - final.min(0) if len(final) else np.zeros(3)
    area = len(np.unique(np.floor(final[:, :2]).astype(int), axis=0)) if len(final) else 0
    lines = ["Merged map from %d runs (%s)" % (len(loaded), time.strftime("%Y-%m-%d %H:%M")),
             "frame: x forward at take-off, y left, z up (all runs share the spawn point)",
             "points: %d after %.2f m voxel + outlier removal" % (len(final), args.voxel),
             "extent: %.0f x %.0f m, height span %.1f m; ground cells with points (1 m): %d m^2"
             % (ext[0], ext[1], ext[2], area), "",
             "Per run (kept = recorded while the drone's OWN estimate says it was well localised):"]
    for k, L in enumerate(loaded):
        lines.append("  [%d] %s: localised %.1f s / %.1f m, %d pts, cut by %s" %
                     (k, L["name"], L["trusted_s"], L["trusted_m"], len(L["pts"]), L["method"]))
        lines.append("      alignment: %s" % L["align"])
        lines.append("      (scoring only, sim truth) xy error over kept part: max %.2f m, at cut %.2f m"
                     % (L["score_err_max"], L["score_err_end"]))
    lines += ["", "Simulation only. Ground truth was used for the scoring lines, never for the merge."]
    open(os.path.join(out, "merge_report.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("[+] saved to", out)


if __name__ == "__main__":
    main()
