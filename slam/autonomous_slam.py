"""
autonomous_slam.py - GPS-free autonomous flight + LiDAR SLAM in AirSim.

The drone takes off, flies a list of waypoints, avoids obstacles with the LiDAR,
builds a 3D map and lands. Where it is comes ONLY from its own sensors:
    IMU (gyro + accelerometer) + LiDAR scan matching + barometer.
The simulator's true position is read ONLY to score the run afterwards
(trajectory.csv / summary.txt). It is never fed to the estimator or the navigator.

The low-level "hold this velocity" loop is AirSim's built-in flight controller,
like PX4 would be on the real drone.

Run (WSL, venv active, simulator in Play mode):
    pip install scipy                       # once
    python3 autonomous_slam.py              # default square, 20 m, 4 m altitude
    python3 autonomous_slam.py --wp "15,0;15,15;0,15;0,0" --alt 5
    python3 autonomous_slam.py --no-gui     # no live window

    # Autonomous exploration + mapping (no waypoints needed):
    python3 autonomous_slam.py --explore --alt 6 --radius 80 --budget 600
    # ... preferring frontiers toward a point (e.g. into campus), metres from take-off:
    python3 autonomous_slam.py --explore --focus 120,0 --radius 150 --budget 900

The live window shows the FPV camera, the depth image and the map; it is also
recorded to flight.mp4. The depth camera fills in full wall/tree heights in
map_dense.ply and height_map.png.

Waypoints are metres from the take-off point: x = forward (north at spawn),
y = right (east). Altitude is metres above take-off.

Keys in the live window: q = stop the mission, land and save.
"""
import argparse
import collections
import math
import os
import subprocess
import sys
import threading
import time

import numpy as np

try:
    import airsim
except ImportError:
    print("airsim is not installed in this Python. Activate your venv (source ~/airsim_env/bin/activate).")
    sys.exit(1)
try:
    import cv2
except ImportError:
    cv2 = None

from slam_core import SlamEstimator, SlamParams, WaypointNavigator, NavParams, Rz, CommandVelocityPrior
from explore import ExplorationMission
import camera as cam_mod

VEHICLE = "Drone1"
LIDAR = "LidarSensor1"
IMU = "Imu1"
BARO = "Barometer1"


def get_windows_host_ip():
    """From WSL the simulator is on the Windows host (the default gateway)."""
    try:
        out = subprocess.check_output("ip route show default | awk '{print $3}'", shell=True)
        ip = out.decode().strip()
        if ip:
            return ip
    except Exception:
        pass
    return "127.0.0.1"


class SensorReader(threading.Thread):
    """Polls one sensor as fast as possible on its OWN connection and queues every
    new sample. AirSim only returns the latest IMU sample / the latest slice of the
    LiDAR sweep, so a slow main loop would otherwise miss most of the data."""

    def __init__(self, ip, kind):
        threading.Thread.__init__(self)
        self.daemon = True
        self.kind = kind
        self.c = airsim.MultirotorClient(ip=ip)
        self.q = collections.deque(maxlen=20000)
        self.stop_flag = False
        self.last_ts = None
        self.n_new = 0
        self.n_pts = 0
        self.err = None

    def run(self):
        while not self.stop_flag:
            try:
                if self.kind == "imu":
                    d = self.c.getImuData(imu_name=IMU, vehicle_name=VEHICLE)
                    if d.time_stamp != self.last_ts:
                        self.last_ts = d.time_stamp
                        g = np.array([d.angular_velocity.x_val, d.angular_velocity.y_val, d.angular_velocity.z_val])
                        a = np.array([d.linear_acceleration.x_val, d.linear_acceleration.y_val,
                                      d.linear_acceleration.z_val])
                        self.q.append((d.time_stamp * 1e-9, g, a))
                        self.n_new += 1
                    time.sleep(0.001)
                else:
                    d = self.c.getLidarData(lidar_name=LIDAR, vehicle_name=VEHICLE)
                    if d.time_stamp != self.last_ts and len(d.point_cloud) >= 3:
                        self.last_ts = d.time_stamp
                        # NOTE: d.pose is the simulator's true pose -> deliberately NOT used
                        pts = np.array(d.point_cloud, dtype=np.float32).reshape(-1, 3)
                        self.q.append((d.time_stamp * 1e-9, pts))
                        self.n_new += 1
                        self.n_pts += len(pts)
                    else:
                        time.sleep(0.002)
            except Exception as e:
                self.err = str(e)
                time.sleep(0.05)

    def pop_all(self):
        out = []
        while self.q:
            out.append(self.q.popleft())
        return out


class AirSimIO:
    """Everything that talks to AirSim. Ground truth is kept in its own methods."""

    def __init__(self, ip, threads=True):
        print("[*] Connecting to AirSim at %s:41451 ..." % ip)
        self.c = airsim.MultirotorClient(ip=ip)
        self.c.confirmConnection()
        try:
            self.c.simFlushPersistentMarkers()        # remove path lines left from earlier runs
        except Exception:
            pass
        self.c.enableApiControl(True, vehicle_name=VEHICLE)
        self.c.armDisarm(True, vehicle_name=VEHICLE)
        self.accel_sign = 1.0
        self.has_baro = True
        self.readers = None
        self.last_imu_ts = None
        self.last_lidar_ts = None
        if threads:
            try:
                self.readers = {"imu": SensorReader(ip, "imu"), "lidar": SensorReader(ip, "lidar")}
                for r in self.readers.values():
                    r.start()
                print("[*] Sensor reader threads started (separate connections for IMU and LiDAR).")
            except Exception as e:
                print("[!] Could not start sensor threads (%s); polling from the main loop instead." % e)
                self.readers = None

    def stop(self):
        if self.readers:
            for r in self.readers.values():
                r.stop_flag = True

    # --- onboard sensors -------------------------------------------------
    def imu_samples(self):
        """All new IMU samples since the last call: [(t, gyro, accel), ...]"""
        if self.readers:
            raw = self.readers["imu"].pop_all()
        else:
            d = self.c.getImuData(imu_name=IMU, vehicle_name=VEHICLE)
            raw = []
            if d.time_stamp != self.last_imu_ts:
                self.last_imu_ts = d.time_stamp
                raw = [(d.time_stamp * 1e-9,
                        np.array([d.angular_velocity.x_val, d.angular_velocity.y_val, d.angular_velocity.z_val]),
                        np.array([d.linear_acceleration.x_val, d.linear_acceleration.y_val,
                                  d.linear_acceleration.z_val]))]
        return [(t, g, a * self.accel_sign) for (t, g, a) in raw]

    def lidar_chunks(self):
        """All new LiDAR slices since the last call: [(t, Nx3 sensor-frame points), ...]"""
        if self.readers:
            return self.readers["lidar"].pop_all()
        d = self.c.getLidarData(lidar_name=LIDAR, vehicle_name=VEHICLE)
        if d.time_stamp == self.last_lidar_ts or len(d.point_cloud) < 3:
            return []
        self.last_lidar_ts = d.time_stamp
        return [(d.time_stamp * 1e-9, np.array(d.point_cloud, dtype=np.float32).reshape(-1, 3))]

    def baro(self):
        if not self.has_baro:
            return None
        try:
            return float(self.c.getBarometerData(barometer_name=BARO, vehicle_name=VEHICLE).altitude)
        except Exception as e:
            self.has_baro = False
            print("[!] Barometer not available (%s). Height will come from LiDAR only." % e)
            print("    Add  \"Barometer1\": {\"SensorType\": 1, \"Enabled\": true}  to Sensors in settings.json")
            return None

    # --- commands --------------------------------------------------------
    def velocity_body(self, vx, vy, vz, yaw_rate_deg, duration=0.5):
        self.c.moveByVelocityBodyFrameAsync(
            float(vx), float(vy), float(vz), duration,
            drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=airsim.YawMode(is_rate=True, yaw_or_rate=float(yaw_rate_deg)),
            vehicle_name=VEHICLE)

    def takeoff_nowait(self):
        self.c.takeoffAsync(vehicle_name=VEHICLE)      # not joined: we keep estimating

    def land(self):
        try:
            self.c.landAsync(vehicle_name=VEHICLE).join()
            self.c.armDisarm(False, vehicle_name=VEHICLE)
            self.c.enableApiControl(False, vehicle_name=VEHICLE)
        except Exception as e:
            print("[!] land error: %s" % e)

    def plot_trail(self, a, b, rgba=(0.0, 1.0, 0.0, 1.0)):
        """a, b in the SIMULATOR frame."""
        try:
            self.c.simPlotLineStrip([airsim.Vector3r(*map(float, a)), airsim.Vector3r(*map(float, b))],
                                    color_rgba=list(rgba), thickness=6.0, duration=0.0, is_persistent=True)
        except Exception:
            pass

    # --- scoring / display only -----------------------------------------
    def ground_truth_for_scoring_only(self):
        """Simulator truth (position, yaw). Used ONLY for logging/scoring and for
        drawing in the sim, never for flying."""
        try:
            pose = self.c.simGetVehiclePose(vehicle_name=VEHICLE)
            p = pose.position
            _, _, yaw = airsim.to_eularian_angles(pose.orientation)
            return np.array([p.x_val, p.y_val, p.z_val]), yaw
        except Exception:
            return np.full(3, np.nan), float("nan")


# ----------------------------------------------------------------------------
def draw_view(est, nav, gt_path, est_path, status, fix_age, size=700):
    img = np.full((size, size, 3), 25, np.uint8)
    p = est.p
    scale = 6.0                                   # px per metre, view centred on the drone

    def px(xy):
        # map x (north) up, y (east) right
        u = (size / 2 + (xy[..., 1] - p[1]) * scale).astype(int)
        v = (size / 2 - (xy[..., 0] - p[0]) * scale).astype(int)
        return u, v

    m = est.map.pts
    if len(m):
        sel = m[::max(1, len(m) // 40000)]
        u, v = px(sel[:, :2])
        ok = (u >= 0) & (u < size) & (v >= 0) & (v < size)
        img[v[ok], u[ok]] = (150, 150, 150)
    if len(gt_path) > 1:
        g = np.array(gt_path)[:, :2]
        u, v = px(g)
        cv2.polylines(img, [np.stack([u, v], 1).reshape(-1, 1, 2)], False, (60, 60, 220), 1)
    if len(est_path) > 1:
        e = np.array(est_path)[:, :2]
        u, v = px(e)
        cv2.polylines(img, [np.stack([u, v], 1).reshape(-1, 1, 2)], False, (60, 220, 60), 2)
    for i, w in enumerate(nav.wps):
        u, v = px(np.array(w[:2]))
        cv2.circle(img, (int(u), int(v)), 5, (0, 200, 255) if i == nav.i else (0, 120, 160), -1)
    ob = est.obstacle_pts
    if len(ob):
        c, s = math.cos(est.yaw), math.sin(est.yaw)
        wx = p[0] + ob[:, 0] * c - ob[:, 1] * s
        wy = p[1] + ob[:, 0] * s + ob[:, 1] * c
        u, v = px(np.stack([wx, wy], 1))
        ok = (u >= 0) & (u < size) & (v >= 0) & (v < size) & (np.abs(ob[:, 2]) < 1.0)
        img[v[ok], u[ok]] = (0, 255, 255)
    cx, cy = size // 2, size // 2
    hx = int(cx + 15 * math.sin(est.yaw))
    hy = int(cy - 15 * math.cos(est.yaw))
    cv2.arrowedLine(img, (cx, cy), (hx, hy), (255, 255, 255), 2, tipLength=0.4)
    lines = [
        "status: %s" % status,
        "est  N %.1f  E %.1f  alt %.1f m  yaw %.0f deg" % (p[0], p[1], -p[2], math.degrees(est.yaw)),
        "LiDAR fix age %.1f s   map %d pts" % (fix_age, len(est.map)),
        "green = own estimate (flies on this)   red = sim truth (scoring only)",
        "q = land & save",
    ]
    for i, t in enumerate(lines):
        cv2.putText(img, t, (10, 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 255) if (i == 0 and status.startswith("lost")) else (230, 230, 230), 1)
    return img


def compose_view(map_img, cam_view, side=350, cam_msg=""):
    """Live window: FPV camera and depth image on the left, map on the right."""
    H = map_img.shape[0]
    left = np.full((H, side, 3), 25, np.uint8)
    if cam_view is not None:
        rgb, depth = cam_view
        if rgb is not None:
            left[0:side, :] = cv2.resize(rgb, (side, side))
            cv2.putText(left, "FPV camera", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if depth is not None and H >= 2 * side:
            left[side:2 * side, :] = cam_mod.colorize_depth(depth, size=side)
            cv2.putText(left, "depth (near = red)", (8, side + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1)
    else:
        cv2.putText(left, "no camera image yet", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        for i in range(0, min(len(cam_msg), 240), 40):         # show the camera error, if any
            cv2.putText(left, cam_msg[i:i + 40], (8, 40 + 16 * (i // 40)), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (80, 80, 255), 1)
    return np.hstack([left, map_img])


def export_occupancy(out_dir, grid):
    """occupancy.png (quick look) + map.pgm / map.yaml in the ROS map_server format.
    ROS frame: x = forward at take-off, y = LEFT (our grid uses y = right)."""
    occ, fre = grid.occupied(), grid.free()
    known = occ | fre
    if not known.any():
        return
    ii = np.where(known.any(axis=1))[0]
    jj = np.where(known.any(axis=0))[0]
    i0, i1, j0, j1 = ii.min(), ii.max() + 1, jj.min(), jj.max() + 1
    img = np.full((i1 - i0, j1 - j0), 205, np.uint8)       # unknown
    img[fre[i0:i1, j0:j1]] = 254
    img[occ[i0:i1, j0:j1]] = 0
    ros = img.T                                             # cols = x forward, rows = y_right (top = left)
    with open(os.path.join(out_dir, "map.pgm"), "wb") as f:
        f.write(("P5\n%d %d\n255\n" % (ros.shape[1], ros.shape[0])).encode())
        f.write(ros.tobytes())
    ox = (i0 - grid.half) * grid.res
    oy_left = -((j1 - 1) - grid.half) * grid.res
    with open(os.path.join(out_dir, "map.yaml"), "w") as f:
        f.write("image: map.pgm\nresolution: %.3f\norigin: [%.3f, %.3f, 0.0]\n"
                "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n" % (grid.res, ox, oy_left))
    if cv2 is not None:
        quick = np.flipud(img)                              # forward up, right to the right
        quick = cv2.cvtColor(quick, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(os.path.join(out_dir, "occupancy.png"), quick)


def export(out_dir, rows, est, icp_rows, diag, mission=None, dense=None):
    os.makedirs(out_dir, exist_ok=True)
    if len(est.pg):
        np.savetxt(os.path.join(out_dir, "keyframes.csv"),
                   np.column_stack([np.arange(len(est.pg)), np.array(est.pg.poses)]),
                   delimiter=",", header="kf,x_fwd,y_right,z_down,yaw_rad", comments="", fmt="%.4f")
    if mission is not None:
        export_occupancy(out_dir, mission.grid)
    num = np.array(rows, dtype=float)   # t, est xyz, gt xyz, fix_age, lost, est_yaw, gt_yaw
    hdr = ("t_s,est_x_fwd,est_y_right,est_alt,gt_x_fwd,gt_y_right,gt_alt,fix_age_s,lost,"
           "est_yaw_deg,gt_yaw_deg")
    out = num.copy()
    out[:, 3] = -out[:, 3]
    out[:, 6] = -out[:, 6]
    np.savetxt(os.path.join(out_dir, "trajectory.csv"), out, delimiter=",", header=hdr, comments="", fmt="%.4f")
    if icp_rows:
        np.savetxt(os.path.join(out_dir, "icp_log.csv"), np.array(icp_rows, dtype=float), delimiter=",",
                   header="t_s,accepted,n_inliers,inlier_frac,rmse,weak_x,weak_y,weak_z,weak_yaw,"
                          "corr_x,corr_y,corr_z,corr_yaw_deg,ms,fix_age_s",
                   comments="", fmt="%.4f")

    # LiDAR map and depth-camera map, coloured by height (altitude up)
    cam_mod.write_ply_colored(os.path.join(out_dir, "map.ply"), est.map.pts, t=est.map.t)
    # flight paths as dense point lines (green = own estimate, red = sim truth)
    def _densify(P, step=0.1):
        out = [P[:1]]
        for p0, p1 in zip(P[:-1], P[1:]):
            n = max(1, int(np.linalg.norm(p1 - p0) / step))
            out.append(p0 + (p1 - p0) * (np.arange(1, n + 1)[:, None] / n))
        return np.vstack(out)
    if len(num) > 1:
        cam_mod.write_ply_colored(os.path.join(out_dir, "path_estimate.ply"), _densify(num[:, 1:4]), (0, 200, 0))
        cam_mod.write_ply_colored(os.path.join(out_dir, "path_truth.ply"), _densify(num[:, 4:7]), (230, 0, 0))
    allpts = est.map.pts
    if dense is not None and len(dense.map):
        cam_mod.write_ply_colored(os.path.join(out_dir, "map_dense.ply"), dense.map.pts, t=dense.map.t)
        allpts = np.vstack([allpts, dense.map.pts])
    if len(allpts):
        cam_mod.height_map_image(allpts, res=0.5, path=os.path.join(out_dir, "height_map.png"))
    # CloudCompare-ready clouds: downsampled + outlier-filtered, binary PLY
    try:
        import clean_maps
        print("[*] Writing cleaned clouds for CloudCompare ...")
        clean_maps.clean_run(out_dir)
    except Exception as e:
        print("[!] cleaned clouds skipped:", e)

    E, G = num[:, 1:4], num[:, 4:7]
    ok = np.isfinite(G).all(axis=1)
    lines = []
    if ok.sum() > 1:
        err = np.linalg.norm(E[ok] - G[ok], axis=1)
        err_xy = np.linalg.norm(E[ok, :2] - G[ok, :2], axis=1)
        plen = np.sum(np.linalg.norm(np.diff(G[ok], axis=0), axis=1))
        lines += [
            "path length (truth)        : %.1f m" % plen,
            "ATE RMSE xy / 3D           : %.3f / %.3f m" % (np.sqrt(np.mean(err_xy ** 2)), np.sqrt(np.mean(err ** 2))),
            "max error 3D               : %.3f m" % err.max(),
            "final error 3D             : %.3f m" % err[-1],
            "final drift / path length  : %.2f %%" % (100 * err[-1] / max(plen, 1e-6)),
        ]
    s = est.stats
    ms = np.array(s["icp_ms"]) if s["icp_ms"] else np.array([np.nan])
    lost_frac = float(np.mean(num[:, 8])) if len(num) else float("nan")
    lines = ["(truth is expressed in the drone's own map frame: x = forward at take-off)"] + lines
    if mission is not None:
        lines += [
            "exploration                : %s (mode at end: %s), %d plans" % (
                "finished" if mission.finished else "not finished", mission.mode, mission.n_plans),
            "mapped area (2D grid)      : %.0f m^2 known" % mission.grid.known_area_m2(),
            "lost-recovery backtracks   : %d" % mission.n_backtracks,
        ]
    lines += [
        "loop closures              : %d %s" % (len(est.loop_events),
                                                  ", ".join("%.2f m" % e[3] for e in est.loop_events)),
        "pose-graph keyframes       : %d" % len(est.pg),
        "camera frames / depth      : %s / %s" % (diag.get("cam_frames", "-"), diag.get("depth_ok", "-")),
        "dense (camera) map points  : %d" % (len(dense.map) if dense is not None else 0),
        "IMU samples received       : %.0f /s" % diag.get("imu_hz", float("nan")),
        "LiDAR slices received      : %.1f /s, %.0f points/s (settings: 100000)" % (
            diag.get("lidar_hz", float("nan")), diag.get("lidar_pps", float("nan"))),
        "main loop                  : median %.1f ms, p95 %.1f ms" % (diag.get("loop_med", float("nan")),
                                                                     diag.get("loop_p95", float("nan"))),
        "scan matches accepted      : %d / %d" % (s["icp_ok"], s["icp_calls"]),
        "scan match time            : median %.1f ms, p95 %.1f ms (this PC)" % (np.nanmedian(ms), np.nanpercentile(ms, 95)),
        "rejected by gate / relocks : %d / %d" % (s["gated"], s["relocks"]),
        "time spent 'lost'          : %.0f %%" % (100 * lost_frac),
        "map points                 : %d (voxel %.2f m)" % (len(est.map), est.map.voxel),
        "",
        "Simulation only. Ground truth was used for these numbers, never for flying.",
    ]
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ncol = 3 if (mission is not None and mission.coverage) else 2
        fig, ax = plt.subplots(1, ncol, figsize=(7.5 * ncol, 7))
        sel = est.map.pts[::max(1, len(est.map.pts) // 60000)]
        a = ax[0]
        a.scatter(sel[:, 1], sel[:, 0], s=0.3, c="0.6")
        a.plot(G[ok, 1], G[ok, 0], "r--", lw=1, label="sim truth (scoring only)")
        a.plot(E[:, 1], E[:, 0], "g-", lw=1.5, label="own estimate (IMU + LiDAR + baro)")
        a.set_xlabel("right of take-off heading (m)")
        a.set_ylabel("forward of take-off heading (m)")
        a.set_aspect("equal")
        a.legend(loc="best")
        a.set_title("Map and trajectory (top view)")
        if ok.sum() > 1:
            err = np.linalg.norm(E[ok] - G[ok], axis=1)
            ax[1].plot(num[ok, 0] - num[0, 0], err, "k-")
            ax[1].set_xlabel("time (s)")
            ax[1].set_ylabel("position error (m)")
            ax[1].set_title("Localisation error vs simulator truth")
            ax[1].grid(True)
        if ncol == 3:
            cv_ = np.array(mission.coverage)
            ax[2].plot(cv_[:, 0], cv_[:, 1], "b-")
            ax[2].set_xlabel("time (s)")
            ax[2].set_ylabel("known area (m^2)")
            ax[2].set_title("Exploration coverage")
            ax[2].grid(True)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "map_and_error.png"), dpi=130)
        plt.close(fig)
    except Exception as e:
        print("[!] plot failed: %s" % e)
    print("[+] Saved to %s" % out_dir)


def parse_wps(s, alt):
    wps = []
    for part in s.split(";"):
        part = part.strip()
        if not part:
            continue
        xy = [float(v) for v in part.split(",")]
        z = -(xy[2] if len(xy) > 2 else alt)
        wps.append((xy[0], xy[1], z))
    return wps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", default=None, help="simulator IP (default: Windows host from WSL)")
    ap.add_argument("--alt", type=float, default=4.0, help="flight altitude above take-off, m")
    ap.add_argument("--wp", default="20,0;20,20;0,20;0,0",
                    help='waypoints "x,y[,alt];x,y[,alt];..." in m from take-off (x forward, y right)')
    ap.add_argument("--speed", type=float, default=2.0, help="cruise speed, m/s")
    ap.add_argument("--max-time", type=float, default=600.0, help="land after this many seconds")
    ap.add_argument("--wp-timeout", type=float, default=90.0,
                    help="skip a waypoint not reached within this many seconds (e.g. it is inside a building)")
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--no-threads", action="store_true", help="poll sensors from the main loop (old behaviour)")
    ap.add_argument("--explore", action="store_true",
                    help="explore and map autonomously instead of flying --wp waypoints")
    ap.add_argument("--radius", type=float, default=80.0, help="explore: boundary radius from take-off, m")
    ap.add_argument("--budget", type=float, default=600.0,
                    help="explore: seconds of exploring before flying home")
    ap.add_argument("--no-loops", action="store_true", help="disable loop closure")
    ap.add_argument("--focus", default=None,
                    help='explore: "x,y" point (m from take-off, x fwd, y right) to explore toward first')
    ap.add_argument("--no-camera", action="store_true", help="don't read the FPV camera")
    ap.add_argument("--no-video", action="store_true", help="don't record flight.mp4")
    ap.add_argument("--save-frames", type=float, default=0.5,
                    help="save an RGB+depth frame every this many seconds for self-labelling (0 = off)")
    ap.add_argument("--no-cmd-prior", action="store_true",
                    help="don't use the commanded velocity as a weak prior when LiDAR has no fix")
    ap.add_argument("--lost-timeout", type=float, default=60.0,
                    help="land and save if localisation stays lost this many seconds")
    ap.add_argument("--no-trail", action="store_true", help="don't draw the green path in the sim")
    ap.add_argument("--out", default=None, help="output folder (default: runs/<time> next to this script)")
    args = ap.parse_args()
    if args.save_frames > 0 and not args.no_camera and not args.no_trail:
        # the green path is drawn INSIDE the simulator, so the camera would record it
        # and it would end up in the self-labelled training images
        print("[*] Saving camera frames -> not drawing the path in the simulator (it would appear in the images)")
        args.no_trail = True
    if args.explore and args.max_time < args.budget + 300:
        # leave time to fly home after the exploring budget
        print("[*] --max-time raised from %.0f to %.0f s (budget %.0f s + 600 s to come home)"
              % (args.max_time, args.budget + 600, args.budget))
        args.max_time = args.budget + 600

    out_dir = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs",
                                       time.strftime("%Y-%m-%d_%H-%M-%S"))
    gui = (not args.no_gui) and cv2 is not None
    wps = [(0.0, 0.0, -args.alt)] + parse_wps(args.wp, args.alt)
    print("[*] Mission (x fwd, y right, alt):", [(w[0], w[1], -w[2]) for w in wps])

    ip = args.ip or get_windows_host_ip()
    io = AirSimIO(ip, threads=not args.no_threads)
    cam = None
    dense = cam_mod.DenseMapper(voxel=0.2)
    if not args.no_camera and cv2 is not None:
        try:
            cam = cam_mod.CameraReader(airsim, ip, camera="0", vehicle=VEHICLE, hz=5.0)
            cam.start()
            print("[*] Camera reader started (camera \"0\": RGB + depth).")
        except Exception as e:
            print("[!] Camera not available: %s" % e)
            cam = None
    sp = SlamParams()
    sp.loop_closure = not args.no_loops
    est = SlamEstimator(sp)
    npar = NavParams()
    npar.cruise_speed = args.speed
    nav = WaypointNavigator(wps, npar)
    mission = None
    if args.explore:
        focus = tuple(float(v) for v in args.focus.split(",")) if args.focus else None
        mission = ExplorationMission(est, npar, alt=args.alt, radius=args.radius, time_budget=args.budget,
                                     focus=focus)
        if focus:
            print("[*] Exploring toward (%.0f, %.0f) m first" % focus)
        print("[*] EXPLORE mode: boundary %.0f m, altitude %.1f m, %.0f s before returning home"
              % (args.radius, args.alt, args.budget))
        args.max_time = max(args.max_time, args.budget + 300.0)

    # ---- 1. on the ground: calibrate IMU, set the map frame, first scans ----
    print("[*] Calibrating on the ground (keep the sim running) ...")
    acc = []
    t_end = time.time() + 1.5
    while time.time() < t_end:
        acc += [a for (_, _, a) in io.imu_samples()]
        io.lidar_chunks()                          # discard: drone frame not set up yet
        time.sleep(0.01)
    if len(acc) < 5:
        print("[!] No IMU data. Check that Imu1 exists in settings.json.")
        io.land()
        return
    m = np.mean(acc, axis=0)
    print("[*] IMU accel at rest: (%.2f, %.2f, %.2f) m/s^2" % tuple(m))
    if m[2] > 0:                                   # this build reports +g: flip to FRD specific force
        io.accel_sign = -1.0
        acc = [-a for a in acc]
        print("[*] Accelerometer sign flipped.")
    if not 7.0 < np.linalg.norm(m) < 12.5:
        print("[!] Accelerometer magnitude far from 9.81 - check the IMU.")
    est.initialise(acc, baro_alt=io.baro())

    # Simulator pose at take-off: ONLY to express truth in the drone's own map frame
    # for scoring, and to draw the estimated path in the sim. Not given to the estimator.
    gt0, gt_yaw0 = io.ground_truth_for_scoring_only()
    R_sim_from_map = Rz(gt_yaw0) if np.isfinite(gt_yaw0) else np.eye(3)
    print("[*] (scoring only) drone faces %.0f deg in the simulator's frame at take-off" %
          math.degrees(gt_yaw0 if np.isfinite(gt_yaw0) else 0.0))

    def truth_in_map_frame():
        g, y = io.ground_truth_for_scoring_only()
        return R_sim_from_map.T @ (g - gt0), y - gt_yaw0

    def map_to_sim(p):
        return R_sim_from_map @ p + gt0

    # ---- 2. take off (autopilot), keep estimating --------------------------
    print("[*] Taking off ...")
    io.takeoff_nowait()
    t0 = time.time()
    rows, est_path, gt_path = [], [], []
    status, last_cmd, last_log, last_baro, last_draw, last_trail = "takeoff", 0.0, 0.0, 0.0, 0.0, 0.0
    trail_prev = None
    lost_since = None
    wp_idx, wp_start = -1, time.time()
    sim_t = None
    aborted = False
    n_loops_printed = 0
    last_cam_ts = None
    cam_view = None
    video = None
    lost_total_since = None
    cmd_prior = None if args.no_cmd_prior else CommandVelocityPrior()
    frames_dir, frames_log, n_frames_saved, last_frame_save = None, [], 0, -1e9
    last_cmd_sent = (0.0, 0.0, 0.0, 0.0)
    os.makedirs(out_dir, exist_ok=True)
    if args.save_frames > 0 and not args.no_camera:
        frames_dir = os.path.join(out_dir, "frames")
        os.makedirs(frames_dir, exist_ok=True)
    icp_rows = []
    loop_ms = []
    n_imu0 = n_lid0 = pts0 = 0
    if io.readers:
        n_imu0, n_lid0, pts0 = io.readers["imu"].n_new, io.readers["lidar"].n_new, io.readers["lidar"].n_pts
    t_diag0 = time.time()

    try:
        while True:
            now = time.time()
            for (ti, g, a) in io.imu_samples():
                est.on_imu(g, a, ti)
                sim_t = ti
            if sim_t is None:
                time.sleep(0.002)
                continue
            for (tl, pts) in io.lidar_chunks():
                est.on_lidar(pts, tl)
            if now - last_baro > 0.1:
                last_baro = now
                b = io.baro()
                if b is not None:
                    est.on_baro(b)
            res = est.maybe_scan_match(sim_t)
            fix_age = est.fix_age(sim_t)
            if res is not None:
                icp_rows.append([sim_t, 1.0 if res.ok else 0.0, res.n_inliers, res.inlier_frac, res.rmse,
                                 *res.weak.astype(float), *res.t, math.degrees(res.dyaw), res.ms, fix_age])

            if est.try_global_relocalise(sim_t):
                print("[+] Relocalised against the whole map (%.1f, %.1f)" % (est.p[0], est.p[1]))
                lost_since = None

            # camera: dense map + extra obstacle points (only with a fresh LiDAR fix)
            if cam is not None:
                fr = cam.get()
                if fr is not None and fr[0] != last_cam_ts:
                    last_cam_ts = fr[0]
                    rgb, depth = fr[1], fr[2]
                    if depth is not None and status != "takeoff":
                        body = cam_mod.depth_to_body(depth, fov_deg=90.0, step=4)
                        if fix_age < 0.5:
                            dense.add(body, est.R, est.p, sim_t)
                        near = body[np.linalg.norm(body, axis=1) < 15.0]
                        est.add_obstacle_points(near[::2], sim_t)
                    cam_view = (rgb, depth)
                    # self-labelling data: RGB + depth + own attitude/height (no GPS, no labels)
                    if (frames_dir is not None and depth is not None and status != "takeoff"
                            and sim_t - last_frame_save >= args.save_frames):
                        last_frame_save = sim_t
                        k = n_frames_saved
                        cv2.imwrite(os.path.join(frames_dir, "frame_%06d.png" % k), rgb)
                        np.save(os.path.join(frames_dir, "frame_%06d_depth.npy" % k), depth.astype(np.float16))
                        frames_log.append([k, sim_t, *est.p, *est.R.reshape(-1), fix_age])
                        n_frames_saved += 1

            # give up if localisation stays lost (instead of hovering forever)
            if "lost" in status:
                lost_total_since = lost_total_since or now
                if now - lost_total_since > args.lost_timeout:
                    print("[!] Localisation lost for %.0f s - landing and saving." % args.lost_timeout)
                    break
            else:
                lost_total_since = None

            # control at 10 Hz
            if now - last_cmd > 0.1:
                last_cmd = now
                if status == "takeoff":
                    if now - t0 > 0.5:
                        est.set_flying()
                    # let the autopilot finish its take-off
                    if now - t0 > 6.0 or (now - t0 > 3.0 and -est.p[2] > 1.0 and abs(est.v[2]) < 0.2):
                        status = "mission"
                elif mission is not None:
                    cmd, status = mission.step(sim_t, fix_age)
                    if "lost" in status:
                        lost_since = lost_since or now
                        if mission.v_cmd_world is not None:
                            est.assume_velocity(mission.v_cmd_world)
                        elif now - lost_since > 1.0:
                            est.assume_hover()
                    else:
                        lost_since = None
                    io.velocity_body(*cmd)
                    last_cmd_sent = cmd
                    nav = mission.nav                   # for the live view
                    if len(est.loop_events) > n_loops_printed:
                        n_loops_printed = len(est.loop_events)
                        print("[+] loop closure #%d: map corrected by up to %.2f m" %
                              (n_loops_printed, est.loop_events[-1][3]))
                    if mission.finished:
                        print("[+] Exploration finished, back over the take-off point.")
                        break
                else:
                    if nav.i != wp_idx:
                        wp_idx, wp_start = nav.i, now
                    elif now - wp_start > args.wp_timeout:
                        print("[!] waypoint %d not reached in %.0f s - skipping it" % (nav.i + 1, args.wp_timeout))
                        nav.i += 1
                        nav.climb_target = None
                        if nav.done:
                            print("[+] Mission finished (with skipped waypoints).")
                            break
                    cmd, status = nav.command(est.p, est.yaw, est.obstacle_pts, fix_age)
                    if status.startswith("lost"):
                        lost_since = lost_since or now
                        if now - lost_since > 1.0:     # we have stopped: hold the estimate still
                            est.assume_hover()
                    else:
                        lost_since = None
                    if status.startswith("reached"):
                        print("[+] %s at est (%.1f, %.1f, alt %.1f)" % (status, est.p[0], est.p[1], -est.p[2]))
                    io.velocity_body(*cmd)
                    last_cmd_sent = cmd
                    if nav.done:
                        print("[+] Mission complete.")
                        break
                if cmd_prior is not None and status != "takeoff" and not (
                        mission is not None and mission.v_cmd_world is not None):
                    cmd_prior.step(est, last_cmd_sent, 0.1, fix_age)
                if now - t0 > args.max_time:
                    print("[!] max-time reached.")
                    break

            # log at 10 Hz (truth for scoring only)
            if now - last_log > 0.1:
                last_log = now
                gt, gyaw = truth_in_map_frame()
                p = est.p
                rows.append([sim_t, p[0], p[1], p[2], gt[0], gt[1], gt[2], fix_age,
                             1.0 if "lost" in status else 0.0,
                             math.degrees(est.yaw), math.degrees(math.atan2(math.sin(gyaw), math.cos(gyaw)))])
                est_path.append(p)
                gt_path.append(gt)

            if not args.no_trail and now - last_trail > 0.5:
                last_trail = now
                if trail_prev is not None:
                    io.plot_trail(map_to_sim(trail_prev), map_to_sim(est.p))
                trail_prev = est.p

            if (gui or not args.no_video) and cv2 is not None and now - last_draw > 0.2:
                last_draw = now
                cam_msg = ("camera off" if cam is None else ("camera error: " + cam.err if cam.err else ""))
                frame = compose_view(draw_view(est, nav, gt_path, est_path, status, fix_age), cam_view,
                                     cam_msg=cam_msg)
                if not args.no_video:
                    if video is None:
                        video = cv2.VideoWriter(os.path.join(out_dir, "flight.mp4"),
                                                cv2.VideoWriter_fourcc(*"mp4v"), 5.0,
                                                (frame.shape[1], frame.shape[0]))
                    video.write(frame)
                if gui:
                    cv2.imshow("GPS-free LiDAR SLAM", frame)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        print("[*] Stopped by user.")
                        aborted = True
                        break
            loop_ms.append((time.time() - now) * 1000.0)
            time.sleep(0.001)                      # let the sensor threads run
    except KeyboardInterrupt:
        print("\n[*] Ctrl+C - landing.")
        aborted = True
    finally:
        try:
            io.velocity_body(0, 0, 0, 0, 1.0)
        except Exception:
            pass
        print("[*] Landing ...")
        io.land()
        if gui:
            cv2.destroyAllWindows()
        diag = {}
        dt_d = max(time.time() - t_diag0, 1e-6)
        if io.readers:
            diag["imu_hz"] = (io.readers["imu"].n_new - n_imu0) / dt_d
            diag["lidar_hz"] = (io.readers["lidar"].n_new - n_lid0) / dt_d
            diag["lidar_pps"] = (io.readers["lidar"].n_pts - pts0) / dt_d
            for k, r in io.readers.items():
                if r.err:
                    print("[!] %s reader last error: %s" % (k, r.err))
        if loop_ms:
            diag["loop_med"] = float(np.median(loop_ms))
            diag["loop_p95"] = float(np.percentile(loop_ms, 95))
        io.stop()
        if cam is not None:
            cam.stop_flag = True
            diag["cam_frames"] = cam.n_frames
            print("[*] camera: %d frames, call style: %s, depth: %s" % (cam.n_frames, cam.call_style, cam.depth_ok))
            diag["depth_ok"] = cam.depth_ok
            if cam.err:
                print("[!] camera last error: %s" % cam.err)
        if video is not None:
            video.release()
        if frames_log:
            hdr = "frame,t_s,p_x,p_y,p_z," + ",".join("R%d%d" % (i, j) for i in range(3) for j in range(3)) + ",fix_age_s"
            np.savetxt(os.path.join(frames_dir, "frames.csv"), np.array(frames_log), delimiter=",",
                       header=hdr, comments="", fmt="%.6f")
            print("[*] %d RGB+depth frames saved for self-labelling: python3 autolabel.py %s"
                  % (len(frames_log), out_dir))
        if rows:
            export(out_dir, rows, est, icp_rows, diag, mission, dense)
        if aborted:
            print("[*] Mission was stopped before the end.")


if __name__ == "__main__":
    main()
