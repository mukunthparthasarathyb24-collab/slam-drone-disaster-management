"""
test_synthetic.py - closed-loop test of slam_core WITHOUT AirSim.

A toy world (ground + box "buildings"), a simple drone model, a simulated 16-channel
LiDAR (+-10 deg vertical, -90..90 deg horizontal, 10 rotations/s, ~100k pts/s, like
settings.json), a noisy biased IMU and a barometer. The navigator flies the waypoints
using ONLY the estimator's pose; the true pose is used only for scoring.

This checks that the code is logically correct. It is NOT evidence of how well it will
work in AirSim or on a real drone.

    python3 test_synthetic.py            # with LiDAR scan matching
    python3 test_synthetic.py --no-icp   # IMU + barometer only (drift baseline)
"""
import argparse
import math
import time

import numpy as np

from slam_core import (CommandVelocityPrior, SlamEstimator, SlamParams, WaypointNavigator, NavParams,
                       Rz, rot_from_rpy, wrap, yaw_of)

# (xmin, xmax, ymin, ymax, height) in NED metres; ground at z = 0
BOXES = [
    (12, 20, 8, 30, 12),       # building east of the first leg
    (-15, -5, -10, 25, 10),    # building on the west side
    (25, 32, -5, 5, 8),        # obstacle sitting on the first leg's path
    (5, 30, 38, 46, 9),        # long block to the north-east
    (-12, -4, 35, 44, 14),
]


def _add_trees(n=60, seed=7):
    """Scattered 'trees' (thin tall boxes), like the trees and lamp posts on campus.
    Kept clear of the take-off point and the buildings."""
    r = np.random.default_rng(seed)
    trees = []
    while len(trees) < n:
        x, y = r.uniform(-25, 60), r.uniform(-25, 60)
        if x * x + y * y < 36:
            continue
        if any(b[0] - 2 < x < b[1] + 2 and b[2] - 2 < y < b[3] + 2 for b in BOXES):
            continue
        s = r.uniform(0.4, 0.9)
        trees.append((x - s, x + s, y - s, y + s, r.uniform(5, 9)))
    return trees


TREES_ON = True


def raycast(origin, dirs, max_range=60.0):
    """Distance to the first hit for each ray (inf if nothing). Boxes + ground plane."""
    o = origin[None, :]
    best = np.full(len(dirs), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / dirs
        for (x0, x1, y0, y1, h) in BOXES:
            lo = np.array([x0, y0, -h])
            hi = np.array([x1, y1, 0.0])
            t1 = (lo - o) * inv
            t2 = (hi - o) * inv
            tmin = np.nanmax(np.minimum(t1, t2), axis=1)
            tmax = np.nanmin(np.maximum(t1, t2), axis=1)
            hit = (tmax >= np.maximum(tmin, 0)) & (tmin > 0)
            best = np.where(hit & (tmin < best), tmin, best)
        tg = (0.0 - origin[2]) / dirs[:, 2]
        g = (dirs[:, 2] > 1e-6) & (tg > 0)
        best = np.where(g & (tg < best), tg, best)
    best[best > max_range] = np.inf
    return best


def inside_box(p, margin=0.3):
    for (x0, x1, y0, y1, h) in BOXES:
        if x0 - margin < p[0] < x1 + margin and y0 - margin < p[1] < y1 + margin and p[2] > -h - margin:
            return True
    return False


class ToyDrone:
    """Velocity-controlled drone like AirSim's moveByVelocityBodyFrameAsync."""

    def __init__(self, p0):
        self.p = np.array(p0, dtype=float)
        self.v = np.zeros(3)
        self.yaw = 0.0
        self.R = np.eye(3)
        self.a = np.zeros(3)

    wind_std = 0.0          # m/s, slowly varying gusts (the autopilot does not cancel them)

    def step(self, cmd, dt, tau=0.5, amax=3.0):
        vx, vy, vz, yr_deg = cmd
        if not hasattr(self, "_wind"):
            self._wind = np.zeros(3); self._wrng = np.random.default_rng(7)
        if self.wind_std > 0:
            k = dt / 5.0      # ~5 s correlation time
            self._wind[:2] += -k * self._wind[:2] + self.wind_std * math.sqrt(2 * k) * self._wrng.normal(0, 1, 2)
        v_des = Rz(self.yaw) @ np.array([vx, vy, 0.0]) + np.array([0.0, 0.0, vz]) + self._wind
        a = (v_des - self.v) / tau
        n = np.linalg.norm(a)
        if n > amax:
            a *= amax / n
        R_prev = self.R
        self.a = a
        self.v = self.v + a * dt
        self.p = self.p + self.v * dt
        self.yaw = wrap(self.yaw + math.radians(yr_deg) * dt)
        ab = Rz(-self.yaw) @ a
        pitch, roll = -ab[0] / 9.81, ab[1] / 9.81
        self.R = rot_from_rpy(roll, pitch, self.yaw)
        dR = R_prev.T @ self.R
        ang = math.acos(float(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
        if ang < 1e-9:
            w = np.zeros(3)
        else:
            w = ang / (2 * math.sin(ang)) * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
        return w / dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-icp", action="store_true")
    ap.add_argument("--no-trees", action="store_true", help="buildings only (much less structure)")
    ap.add_argument("--explore", action="store_true", help="frontier exploration instead of fixed waypoints")
    ap.add_argument("--radius", type=float, default=45.0)
    ap.add_argument("--budget", type=float, default=400.0, help="exploration time budget (s)")
    ap.add_argument("--alt", type=float, default=3.0)
    ap.add_argument("--gyro-bias", type=float, default=0.005, help="rad/s, std of the gyro bias")
    ap.add_argument("--kidnap", type=float, default=None,
                    help="at this time, shift the ESTIMATE by (15, -15) m to test whole-map relocalisation")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--roof", type=str, default=None,
                    help="x0,x1,y0,y1,h: add a big flat-roofed building (fly above it with --alt)")
    ap.add_argument("--hfov", type=float, default=180.0, help="LiDAR horizontal FOV (180 or 360)")
    ap.add_argument("--vfov", type=str, default="-10,10", help="LiDAR vertical FOV lower,upper (deg)")
    ap.add_argument("--channels", type=int, default=16)
    ap.add_argument("--az-step", type=float, default=0.576, help="deg between LiDAR shots per channel")
    ap.add_argument("--wind", type=float, default=0.0, help="gust std (m/s); makes the command prior imperfect")
    ap.add_argument("--no-cmd-prior", action="store_true")
    ap.add_argument("--blind", type=str, default=None,
                    help="x,y,r: inside this circle the LiDAR sees only flat ground (like over a big flat roof)")
    ap.add_argument("--tmax", type=float, default=240.0)
    args = ap.parse_args()
    blind = [float(v) for v in args.blind.split(",")] if args.blind else None
    rng = np.random.default_rng(args.seed)
    if args.roof:
        BOXES.append(tuple(float(v) for v in args.roof.split(",")))
    if not args.no_trees:
        BOXES.extend(_add_trees())

    dt = 0.02                                  # 50 Hz loop (like polling AirSim over RPC)
    sp = SlamParams()
    sp.use_icp = not args.no_icp
    est = SlamEstimator(sp)
    alt = args.alt
    wps = [(40, 0, -alt), (40, 30, -alt), (0, 30, -alt), (0, 0, -alt)]
    nav = WaypointNavigator(wps, NavParams())
    mission = None
    if args.explore:
        from explore import ExplorationMission
        mission = ExplorationMission(est, NavParams(), alt=alt, radius=args.radius, time_budget=args.budget)

    drone = ToyDrone([0, 0, -0.3])
    drone.wind_std = args.wind
    cmd_prior = None if args.no_cmd_prior else CommandVelocityPrior()
    prior_tick = 0.0
    gyro_bias = rng.normal(0, args.gyro_bias, 3)
    acc_bias = rng.normal(0, 0.05, 3)
    baro_drift = 0.0
    G = np.array([0, 0, 9.81])

    # lidar pattern: 16 channels, 0.576 deg azimuth step, 10 rot/s
    vlo, vhi = [float(v) for v in args.vfov.split(",")]
    elev = np.radians(np.linspace(vlo, vhi, args.channels))
    az_step = math.radians(args.az_step)
    az = 0.0

    # init on the ground
    f_rest = drone.R.T @ (np.zeros(3) - G)
    # map frame = start pose, so give the estimator the start position for fair scoring
    est.initialise([f_rest + acc_bias + rng.normal(0, 0.05, 3) for _ in range(30)], baro_alt=0.3,
                   p0=drone.p.copy())

    t = 0.0
    phase = "climb"
    log_est, log_gt = [], []
    collisions = 0
    statuses = {}
    t_wall = time.time()
    while t < args.tmax:
        # --- sensors (truth -> noisy measurements) ---
        if phase == "climb":
            cmd = (0, 0, -1.0, 0) if -drone.p[2] < alt - 0.2 else (0, 0, 0, 0)
            if t > 0.5:
                est.set_flying()
            if -est.p[2] > alt - 0.3 and t > 3:
                phase = "mission"
        else:
            # baseline mode flies blind on purpose to show the drift
            fa = est.fix_age(t) if sp.use_icp else 0.0
            if mission is not None:
                cmd, status = mission.step(t, fa)
                status = status.split("| ")[-1]
            else:
                cmd, status = nav.command(est.p, est.yaw, est.obstacle_pts, fa)
            if status.startswith("lost") and mission is not None and mission.v_cmd_world is not None:
                est.assume_velocity(mission.v_cmd_world)
            elif status.startswith("lost") and fa > nav.prm.lost_after + 1.0:
                est.assume_hover()
            k_ = status.split(" (")[0].split(":")[0]; statuses[k_] = statuses.get(k_, 0) + 1
            if (mission is None and nav.done) or (mission is not None and mission.finished):
                break
        if cmd_prior is not None and phase != "climb" and t - prior_tick >= 0.1 and not (
                mission is not None and mission.v_cmd_world is not None):
            prior_tick = t
            cmd_prior.step(est, cmd, 0.1, est.fix_age(t))
        w_true = drone.step(cmd, dt)
        if inside_box(drone.p):
            collisions += 1
        f = drone.R.T @ (drone.a - G)
        gyro = w_true + gyro_bias + rng.normal(0, 0.003, 3)
        acc = f + acc_bias + rng.normal(0, 0.05, 3)
        est.on_imu(gyro, acc, t)

        if int(t / dt) % 5 == 0:                          # 10 Hz barometer
            baro_drift += rng.normal(0, 0.002)
            est.on_baro(-drone.p[2] + baro_drift + rng.normal(0, 0.1))

        # lidar: azimuths swept during this step
        n_az = int(round(2 * math.pi * 10 * dt / az_step))
        azs = (az + az_step * np.arange(n_az) + math.pi) % (2 * math.pi) - math.pi
        az = (az + n_az * az_step) % (2 * math.pi)
        azs = azs[np.abs(azs) <= math.radians(args.hfov / 2.0)]
        if len(azs):
            A, E = np.meshgrid(azs, elev)
            d_s = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), -np.sin(E)], -1).reshape(-1, 3)
            origin = drone.p + drone.R @ sp.lidar_offset
            d_w = d_s @ drone.R.T
            rr = raycast(origin, d_w)
            ok = np.isfinite(rr)
            if blind is not None and np.hypot(drone.p[0] - blind[0], drone.p[1] - blind[1]) < blind[2]:
                hz = origin[2] + d_w[:, 2] * np.where(ok, rr, 0.0)
                ok &= np.abs(hz) < 0.3          # keep only flat-ground returns
            pts_s = d_s[ok] * (rr[ok] + rng.normal(0, 0.02, ok.sum()))[:, None]
            est.on_lidar(pts_s, t)
        est.maybe_scan_match(t)
        if args.kidnap is not None and abs(t - args.kidnap) < dt / 2:
            est.kf.x[0:2] += np.array([15.0, -15.0])
            print("[test] estimate shifted by (15, -15) m at t=%.1f" % t)
        if est.try_global_relocalise(t):
            print("[test] whole-map relocalisation at t=%.1f, error now %.2f m" % (t, np.linalg.norm(est.p[:2] - drone.p[:2])))

        if int(t / dt) % 5 == 0:
            log_est.append(est.p)
            log_gt.append(drone.p.copy())
        t += dt

    wall = time.time() - t_wall
    E, Gt = np.array(log_est), np.array(log_gt)
    err = np.linalg.norm(E - Gt, axis=1)
    err_xy = np.linalg.norm(E[:, :2] - Gt[:, :2], axis=1)
    path_len = np.sum(np.linalg.norm(np.diff(Gt, axis=0), axis=1))
    s = est.stats
    print("mode              :", "LiDAR ICP + IMU + baro" if sp.use_icp else "IMU + baro only",
          "| world:", "buildings only" if args.no_trees else "buildings + 60 trees")
    if mission is None:
        print("mission complete  :", nav.done, "(waypoints reached %d/%d)" % (nav.i, len(wps)))
    else:
        print("exploration done  :", mission.finished, "| final mode:", mission.mode,
              "| plans: %d | known area: %.0f m^2 | backtracks: %d" % (mission.n_plans, mission.grid.known_area_m2(), mission.n_backtracks))
        print("loop closures     : %d %s" % (len(est.loop_events),
              ["%.2f m" % e[3] for e in est.loop_events]))
        print("pose-graph kfs    : %d" % len(est.pg))
    print("sim time / wall   : %.1f s / %.1f s" % (t, wall))
    print("path length       : %.1f m" % path_len)
    print("ATE RMSE (3D)     : %.3f m" % np.sqrt(np.mean(err ** 2)))
    print("ATE RMSE (xy)     : %.3f m" % np.sqrt(np.mean(err_xy ** 2)))
    print("final error       : %.3f m" % err[-1])
    print("max error         : %.3f m" % err.max())
    print("collisions (steps): %d" % collisions)
    print("map points        : %d" % len(est.map))
    if s["icp_calls"]:
        ms = np.array(s["icp_ms"])
        print("ICP accepted      : %d / %d" % (s["icp_ok"], s["icp_calls"]))
        print("ICP time          : median %.1f ms, p95 %.1f ms (this PC)" % (np.median(ms), np.percentile(ms, 95)))
        print("weak z / weak xy  : %d / %d" % (s["weak_z"], s["weak_xy"]))
        print("gated / relocks   : %d / %d (global: %d)" % (s["gated"], s["relocks"], s.get("global_relocks", 0)))
    print("nav states        :", statuses)
    extra = {}
    if mission is not None:
        extra = {"grid": mission.grid.to_image(), "grid_res": mission.grid.res,
                 "coverage": np.array(mission.coverage)}
    np.savez("synthetic_run_%s%s.npz" % ("icp" if sp.use_icp else "noicp", "_explore" if mission else ""),
             est=E, gt=Gt, map=est.map.pts, boxes=np.array(BOXES), **extra)


if __name__ == "__main__":
    main()
