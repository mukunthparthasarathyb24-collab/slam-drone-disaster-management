"""
slam_core.py - GPS-free localisation, mapping and obstacle avoidance for the drone.

Pure numpy + scipy so the same code can run on a laptop (WSL) and later on the
Jetson Nano (Python 3.6). Nothing in here talks to AirSim.

What it does
------------
1. Attitude:  gyro integration, roll/pitch corrected by gravity (accelerometer),
              yaw corrected by LiDAR scan matching (no compass, no GPS).
2. Position:  Kalman filter on [position, velocity] driven by IMU acceleration,
              corrected by
                - LiDAR scan-to-map matching (4-DOF point-to-plane ICP: x, y, z, yaw)
                - barometer altitude.
3. Mapping:   corrected LiDAR scans are inserted into a voxel map in the "map"
              frame (the frame is defined by where and how the drone started).
4. Avoidance: VFH-style check of the latest LiDAR points: pick the free heading
              closest to the goal; if nothing is free, stop and climb.

Frames: NED (x north, y east, z down), body FRD. Map frame = drone pose at start
with yaw 0. Angles in radians unless the name says deg.
"""
import math
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree

import os
DEBUG = bool(os.environ.get("SLAM_DEBUG"))
G = 9.81
GRAV_W = np.array([0.0, 0.0, G])


# ----------------------------------------------------------------------------
# Small math helpers
# ----------------------------------------------------------------------------
def skew(v):
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]], dtype=np.float64)


def exp_so3(w):
    th = np.linalg.norm(w)
    if th < 1e-9:
        return np.eye(3) + skew(w)
    K = skew(w / th)
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def yaw_of(R):
    return math.atan2(R[1, 0], R[0, 0])


def rot_from_rpy(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return Rz(yaw) @ Ry @ Rx


def level_rotation(R):
    """Rotation that removes yaw: body vectors -> gravity-aligned frame with yaw 0."""
    return Rz(-yaw_of(R)) @ R


def voxel_downsample(pts, vs):
    if len(pts) == 0:
        return pts
    keys = np.floor(pts / vs).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[idx]


# ----------------------------------------------------------------------------
# IMU attitude + position/velocity Kalman filter
# ----------------------------------------------------------------------------
class AttitudeFilter:
    """Mahony-style filter: gyro integration, roll/pitch pulled slowly toward the
    measured gravity direction, gyro bias estimated online (roll/pitch axes).

    A multirotor's accelerometer mostly sees thrust, so during sustained acceleration
    the 'gravity' direction is wrong; the gain is therefore kept low and the
    estimator relies on LiDAR position corrections to absorb the resulting error."""

    def __init__(self, R0, kp=0.05, ki=0.005):
        self.R = R0.copy()          # body -> map
        self.kp = kp
        self.ki = ki
        self.bias = np.zeros(3)

    @staticmethod
    def from_accel(accel_mean, yaw=0.0):
        """accel_mean = specific force in body FRD at rest (about (0, 0, -9.81))."""
        d = -np.asarray(accel_mean, dtype=np.float64)
        d = d / np.linalg.norm(d)                      # gravity direction in body
        pitch = math.asin(float(np.clip(-d[0], -1.0, 1.0)))
        roll = math.atan2(d[1], d[2])
        return AttitudeFilter(rot_from_rpy(roll, pitch, yaw))

    def step(self, gyro, accel, dt, a_motion_w=None, correct=True):
        """a_motion_w: current estimate of the drone's own acceleration (map frame).
        It is removed from the accelerometer reading so only gravity is left.
        correct=False -> gyro only (used when there is no recent position fix, because
        the acceleration estimate is then unreliable and would feed back into tilt)."""
        w = np.asarray(gyro, dtype=np.float64) - self.bias
        f = np.asarray(accel, dtype=np.float64)
        if a_motion_w is not None:
            f = f - self.R.T @ a_motion_w
        n = np.linalg.norm(f)
        if correct and n > 1e-3 and abs(n - G) < 1.0:
            d_meas = -f / n
            v_est = self.R.T @ np.array([0.0, 0.0, 1.0])
            e = np.cross(d_meas, v_est)
            self.bias -= self.ki * e * dt
            w = w + self.kp * e
        self.R = self.R @ exp_so3(w * dt)
        U, _, Vt = np.linalg.svd(self.R)
        self.R = U @ Vt

    def correct_yaw(self, dyaw):
        self.R = Rz(dyaw) @ self.R


class PosVelKF:
    """x = [p (3), v (3), b (3)] in the map frame. IMU acceleration is the input.

    b is a slowly varying acceleration error in the map frame. On a multirotor the
    biggest IMU error is a small tilt error (gravity leaking into the horizontal
    acceleration); LiDAR position fixes make b observable, so the filter learns and
    removes it instead of the velocity running away (e.g. when the drone brakes)."""

    N = 9

    def __init__(self, p0, v0, sig_a=2.0, sig_b=0.3):
        self.x = np.concatenate([p0, v0, np.zeros(3)]).astype(np.float64)
        self.P = np.diag([0.01] * 3 + [0.01] * 3 + [0.25] * 3)
        self.sig_a = sig_a
        self.sig_b = sig_b          # random walk of b, m/s^2 per sqrt(s)

    def predict(self, a_w, dt):
        F = np.eye(9)
        F[0:3, 3:6] = np.eye(3) * dt
        F[0:3, 6:9] = -0.5 * dt * dt * np.eye(3)
        F[3:6, 6:9] = -dt * np.eye(3)
        B = np.zeros((9, 3))
        B[0:3] = 0.5 * dt * dt * np.eye(3)
        B[3:6] = dt * np.eye(3)
        self.x = F @ self.x + B @ a_w
        Q = (B @ B.T) * self.sig_a ** 2
        Q[6:9, 6:9] += np.eye(3) * self.sig_b ** 2 * dt
        self.P = F @ self.P @ F.T + Q + np.eye(9) * 1e-8

    def _update(self, H, z, Rm):
        y = z - H @ self.x
        S = H @ self.P @ H.T + Rm
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(9) - K @ H) @ self.P
        self.P = 0.5 * (self.P + self.P.T)
        # keep the learned acceleration error physically sensible (< ~10 deg of tilt)
        self.x[6:9] = np.clip(self.x[6:9], -1.7, 1.7)

    def position_mahalanobis(self, p, cov3, axes):
        """Squared Mahalanobis distance of a position measurement on the given axes."""
        idx = np.where(axes)[0]
        if len(idx) == 0:
            return 0.0
        y = (np.asarray(p) - self.x[0:3])[idx]
        S = self.P[np.ix_(idx, idx)] + cov3[np.ix_(idx, idx)]
        return float(y @ np.linalg.solve(S, y))

    def pos_sigma(self):
        return float(math.sqrt(max(self.P[0, 0], self.P[1, 1])))

    def update_position(self, p, cov3):
        H = np.zeros((3, 9))
        H[:, 0:3] = np.eye(3)
        self._update(H, np.asarray(p, dtype=np.float64), cov3)

    def update_z(self, z, sigma):
        H = np.zeros((1, 9))
        H[0, 2] = 1.0
        self._update(H, np.array([z]), np.array([[sigma ** 2]]))

    def update_zero_velocity(self, sigma=0.05):
        H = np.zeros((3, 9))
        H[:, 3:6] = np.eye(3)
        self._update(H, np.zeros(3), np.eye(3) * sigma ** 2)

    def update_velocity_xy(self, v_xy, sigma=0.5):
        H = np.zeros((2, 9))
        H[0, 3] = H[1, 4] = 1.0
        self._update(H, np.asarray(v_xy, dtype=float), np.eye(2) * sigma ** 2)

    def update_velocity(self, v, sigma=0.3):
        """Velocity pseudo-measurement (world frame): used while the autopilot is
        flying a commanded velocity and LiDAR has no fix."""
        H = np.zeros((3, 9))
        H[:, 3:6] = np.eye(3)
        self._update(H, np.asarray(v, dtype=float), np.eye(3) * sigma ** 2)


class CommandVelocityPrior:
    """What the autopilot was told to do, used as a sanity limit on velocity.

    The drone is flown with body-frame velocity commands, and the autopilot follows
    them with a lag. While LiDAR gives no fix, IMU-only integration can run away
    (in AirSim run 2026-11-28 the estimate moved backwards at ~2.5 m/s while the
    drone flew forward). If the estimated horizontal velocity is more than
    `max_dev` m/s away from the (lag-filtered) command, it is clamped back to that
    distance. The filter covariance is NOT reduced: an earlier version fused the
    command as a measurement, became overconfident, and then rejected correct
    LiDAR corrections (synthetic explore seed 2: 0.23 m -> 2.0 m).
    Not ground truth: wind or a blocked path make the real velocity differ, hence
    the generous limit. On a real drone an optical-flow sensor would do this better.
    """

    def __init__(self, tau=0.6, max_dev=1.0, after_fix_age=0.5):
        self.tau, self.max_dev, self.after = tau, max_dev, after_fix_age
        self.v = np.zeros(2)
        self.n_clamped = 0

    def step(self, est, cmd, dt, fix_age):
        c, s = math.cos(est.yaw), math.sin(est.yaw)
        v_des = np.array([c * cmd[0] - s * cmd[1], s * cmd[0] + c * cmd[1]])
        self.v += (v_des - self.v) * min(1.0, dt / self.tau)
        if fix_age < self.after:
            return
        d = est.kf.x[3:5] - self.v
        n = float(np.hypot(*d))
        if n > self.max_dev:
            est.kf.x[3:5] = self.v + d * (self.max_dev / n)
            self.n_clamped += 1


# ----------------------------------------------------------------------------
# Voxel map (one point per voxel, first one kept)
# ----------------------------------------------------------------------------
class VoxelMap:
    _OFF = 1 << 20          # 21 bits per axis -> about +-200 km at 0.2 m voxels

    def __init__(self, voxel=0.2):
        self.voxel = voxel
        self.keys = np.empty(0, dtype=np.int64)
        self.pts = np.empty((0, 3), dtype=np.float32)
        self.t = np.empty(0, dtype=np.float64)    # time each point was first inserted

    def _keys(self, pts):
        ijk = np.floor(pts / self.voxel).astype(np.int64) + self._OFF
        return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]

    def insert(self, pts, t=0.0):
        if len(pts) == 0:
            return 0
        k = self._keys(pts)
        k, ui = np.unique(k, return_index=True)
        p = pts[ui].astype(np.float32)
        tt = np.full(len(k), float(t))
        if self.keys.size:
            pos = np.searchsorted(self.keys, k)
            pos_c = np.minimum(pos, self.keys.size - 1)
            new = self.keys[pos_c] != k
            k, p, tt = k[new], p[new], tt[new]
            if k.size == 0:
                return 0
            allk = np.concatenate([self.keys, k])
            allp = np.vstack([self.pts, p])
            allt = np.concatenate([self.t, tt])
            order = np.argsort(allk, kind="mergesort")
            self.keys, self.pts, self.t = allk[order], allp[order], allt[order]
        else:
            self.keys, self.pts, self.t = k, p, tt
        return int(k.size)

    def near(self, centre, radius):
        d = self.pts[:, :2] - np.asarray(centre[:2], dtype=np.float32)
        m = (d[:, 0] ** 2 + d[:, 1] ** 2) < radius * radius
        return self.pts[m]

    def __len__(self):
        return len(self.pts)


# ----------------------------------------------------------------------------
# Local submap with surface normals + 4-DOF point-to-plane ICP
# ----------------------------------------------------------------------------
class Submap:
    """Map points with surface normals for point-to-plane ICP.

    Normals come from a neighbourhood of up to `k` points within `radius`. A
    neighbourhood is kept only if it is a real SURFACE: spread in two directions
    (planarity) and not a thin line. A 16-channel LiDAR draws isolated rings on
    open ground; a line has no defined normal, and earlier versions gave such
    rings random sideways normals that acted like fake walls centred on the
    take-off point and dragged the pose estimate back toward it."""

    def __init__(self, pts, k=16, radius=1.5, min_nb=8, min_planarity=0.3, max_curvature=0.08):
        pts = np.asarray(pts, dtype=np.float64)
        self.ok = len(pts) >= 50
        if not self.ok:
            return
        tree = cKDTree(pts)
        d, nn = tree.query(pts, k=min(k, len(pts)), distance_upper_bound=radius)
        valid = np.isfinite(d)
        cnt = valid.sum(axis=1)
        nn = np.where(valid, nn, nn[:, :1])           # pad with the point itself
        nb = pts[nn]                                   # (N, k, 3)
        w = valid[..., None].astype(np.float64)
        mu = (nb * w).sum(axis=1, keepdims=True) / np.maximum(cnt, 1)[:, None, None]
        dn = (nb - mu) * w
        cov = np.einsum("nki,nkj->nij", dn, dn) / np.maximum(cnt, 1)[:, None, None]
        evals, evecs = np.linalg.eigh(cov)             # ascending
        l0, l1, l2 = evals[:, 0], evals[:, 1], np.maximum(evals[:, 2], 1e-12)
        planarity = (l1 - l0) / l2
        curv = l0 / np.maximum(evals.sum(axis=1), 1e-12)
        keep = (cnt >= min_nb) & (planarity > min_planarity) & (curv < max_curvature)
        self.pts = pts[keep]
        self.normals = evecs[keep, :, 0]
        self.ok = len(self.pts) >= 50
        if self.ok:
            self.tree = cKDTree(self.pts)


class ICPResult:
    def __init__(self):
        self.ok = False
        self.t = np.zeros(3)
        self.dyaw = 0.0
        self.n_inliers = 0
        self.inlier_frac = 0.0
        self.rmse = float("nan")
        self.weak = np.zeros(4, dtype=bool)    # poorly constrained directions (x, y, z, yaw)
        self.eig = np.zeros(4)
        self.ms = 0.0


def icp_4dof(scan_w, centre, submap, iters=12, max_dist=(1.5, 1.0, 0.6),
             huber=0.2, yaw_lever=10.0, eig_thresh=12.0,
             min_inliers=150, min_frac=0.1):
    """Align scan_w (points already in the map frame using the predicted pose) to the
    submap. Correction: p' = Rz(dyaw) (p - centre) + centre + t.
    Directions the scene does not constrain (e.g. along a corridor, or height with no
    floor/roof) are detected from the Hessian and left uncorrected."""
    t0 = time.time()
    res = ICPResult()
    if not submap.ok or len(scan_w) < min_inliers:
        return res
    c = np.asarray(centre, dtype=np.float64)
    P0 = np.asarray(scan_w, dtype=np.float64) - c
    x = np.zeros(4)                   # tx, ty, tz, yaw*lever
    weak = np.zeros(4, dtype=bool)
    for it in range(iters):
        md = max_dist[min(it * len(max_dist) // iters, len(max_dist) - 1)]
        yaw = x[3] / yaw_lever
        P = P0 @ Rz(yaw).T + c + x[:3]
        d, idx = submap.tree.query(P, distance_upper_bound=md)
        m = np.isfinite(d)
        if m.sum() < min_inliers:
            return res
        q = submap.pts[idx[m]]
        n = submap.normals[idx[m]]
        p = P[m]
        r = np.einsum("ij,ij->i", n, p - q)
        pr = p - c - x[:3]                             # rotated point relative to centre
        J = np.empty((len(r), 4))
        J[:, 0:3] = n
        J[:, 3] = (n[:, 0] * -pr[:, 1] + n[:, 1] * pr[:, 0]) / yaw_lever
        a = np.abs(r)
        w = np.where(a < huber, 1.0, huber / np.maximum(a, 1e-9))
        H = (J * w[:, None]).T @ J
        b = -(J * w[:, None]).T @ r
        # Degeneracy check on the ABSOLUTE information (roughly: how many good
        # points constrain each direction). Normalising by the point count would let
        # a big flat ground area hide the trees/walls that do pin down x and y.
        evals, V = np.linalg.eigh(H)
        inv = np.where(evals > eig_thresh, 1.0 / np.maximum(evals, 1e-12), 0.0)
        dx = V @ (inv * (V.T @ b))
        # mark weak axes: components of weak eigenvectors along each axis
        weak_vecs = V[:, evals <= eig_thresh]
        weak = (np.abs(weak_vecs) > 0.5).any(axis=1) if weak_vecs.size else np.zeros(4, bool)
        x = x + dx
        if np.linalg.norm(dx[:3]) < 1e-3 and abs(dx[3] / yaw_lever) < 1e-4:
            break
    res.n_inliers = int(m.sum())
    res.inlier_frac = float(m.mean())
    res.rmse = float(np.sqrt(np.mean(r ** 2)))
    res.eig = evals
    res.weak = weak
    res.t = x[:3]
    res.dyaw = x[3] / yaw_lever
    # while exploring, much of a scan is new (not in the map yet), so the inlier
    # *count* and residual matter more than the inlier fraction
    res.ok = res.n_inliers >= min_inliers and res.inlier_frac >= min_frac and res.rmse < 0.3
    res.ms = (time.time() - t0) * 1000.0
    return res



# ----------------------------------------------------------------------------
# Loop closure: keyframe pose graph (x, y, z, yaw per keyframe)
# ----------------------------------------------------------------------------
def rel_pose(a, b):
    """Pose b expressed in the frame of pose a (4-DOF: x, y, z, yaw)."""
    dp = Rz(-a[3]) @ (np.asarray(b[:3]) - np.asarray(a[:3]))
    return np.array([dp[0], dp[1], dp[2], wrap(b[3] - a[3])])


class PoseGraph:
    """Keyframe poses + odometry edges (consecutive keyframes) + loop edges
    (same place seen again later). optimise() spreads a loop's correction over the
    whole chain instead of just snapping the current pose."""

    def __init__(self):
        self.poses = []          # np.array([x, y, z, yaw]) in the map frame
        self.scans = []          # float32 Nx3, points in the keyframe's (x, y, z, yaw) frame
        self.cum = []            # path length up to each keyframe
        self.times = []          # time each keyframe was taken
        self.edges = []          # (i, j, meas[4], sigma[4], is_loop)

    def __len__(self):
        return len(self.poses)

    def world_scan(self, i):
        q = self.poses[i]
        return self.scans[i].astype(np.float64) @ Rz(q[3]).T + q[:3]

    def add(self, pose, scan_local, t=0.0):
        pose = np.asarray(pose, dtype=np.float64)
        k = len(self.poses)
        self.times.append(float(t))
        self.poses.append(pose)
        self.scans.append(scan_local.astype(np.float32))
        if k == 0:
            self.cum.append(0.0)
        else:
            prev = self.poses[k - 1]
            d = float(np.linalg.norm(pose[:3] - prev[:3]))
            self.cum.append(self.cum[-1] + d)
            sig = np.array([0.05 + 0.01 * d] * 3 + [math.radians(0.5 + 0.1 * d)])
            self.edges.append((k - 1, k, rel_pose(prev, pose), sig, False))
        return k

    def add_loop(self, i, j, pose_j_measured, sigma_xyz=0.1, sigma_yaw_deg=1.0):
        meas = rel_pose(self.poses[i], pose_j_measured)
        self.edges.append((i, j, meas, np.array([sigma_xyz] * 3 + [math.radians(sigma_yaw_deg)]), True))

    def optimise(self):
        n = len(self.poses)
        if n < 3:
            return 0.0
        x0 = np.array(self.poses[1:]).reshape(-1)          # keyframe 0 is fixed
        p0 = self.poses[0]
        E = self.edges
        I = np.array([e[0] for e in E])
        J = np.array([e[1] for e in E])
        M = np.array([e[2] for e in E])
        S = np.array([e[3] for e in E])

        def unpack(x):
            return np.vstack([p0, x.reshape(-1, 4)])

        def fun(x):
            P = unpack(x)
            a, b = P[I], P[J]
            c, s_ = np.cos(a[:, 3]), np.sin(a[:, 3])
            d = b[:, :3] - a[:, :3]
            rx = c * d[:, 0] + s_ * d[:, 1]
            ry = -s_ * d[:, 0] + c * d[:, 1]
            rz = d[:, 2]
            ryaw = (b[:, 3] - a[:, 3] - M[:, 3] + np.pi) % (2 * np.pi) - np.pi
            r = np.stack([rx - M[:, 0], ry - M[:, 1], rz - M[:, 2], ryaw], 1) / S
            return r.reshape(-1)

        sp = lil_matrix((4 * len(E), 4 * (n - 1)), dtype=int)
        for k, (i, j) in enumerate(zip(I, J)):
            for node in (i, j):
                if node > 0:
                    sp[4 * k:4 * k + 4, 4 * (node - 1):4 * node] = 1
        sol = least_squares(fun, x0, jac_sparsity=sp, method="trf", loss="soft_l1", f_scale=3.0,
                            max_nfev=50, x_scale=1.0)
        P = unpack(sol.x)
        P[:, 3] = (P[:, 3] + np.pi) % (2 * np.pi) - np.pi
        moved = float(np.max(np.linalg.norm(P[:, :3] - np.array(self.poses)[:, :3], axis=1)))
        self.poses = [P[i] for i in range(n)]
        return moved

# starting-guess offsets (m) tried one per scan while relocalising
RELOCK_OFFSETS = [(0, 0), (3, 0), (-3, 0), (0, 3), (0, -3), (3, 3), (3, -3), (-3, 3), (-3, -3),
                  (6, 0), (-6, 0), (0, 6), (0, -6)]


# ----------------------------------------------------------------------------
# Full estimator
# ----------------------------------------------------------------------------
class SlamParams:
    def __init__(self):
        self.lidar_offset = np.array([0.5, 0.0, -0.1])   # sensor position in body (settings.json)
        self.sweep_period = 0.2          # s of LiDAR data per scan-match
        self.scan_voxel = 0.5            # downsample for matching
        self.map_voxel = 0.2             # map resolution
        self.submap_radius = 35.0        # m around the drone used for matching
        self.submap_voxel = 0.3          # submap is thinned to this before normals (speed)
        self.submap_rebuild_dist = 3.0   # m moved before the submap is rebuilt
        self.submap_rebuild_time = 4.0   # s, also rebuild this often (map grows)
        self.min_range = 1.0             # ignore returns closer than this (own body)
        self.max_range = 50.0
        self.icp_sigma = 0.05            # m, position measurement noise when ICP is good
        self.baro_sigma = 0.25           # m
        self.use_icp = True              # False = IMU + barometer only (drift baseline)
        self.gate_base = 0.3             # m, largest correction accepted right after a fix
        self.gate_per_s = 1.0            # (unused, kept for compatibility)
        self.gate_chi2 = 25.0            # Mahalanobis^2 limit for a position fix (about 5 sigma)
        self.gate_max = 6.0              # m, never accept a bigger jump from normal tracking
        self.gate_yaw_deg = 3.0          # deg, same idea for yaw
        self.loop_closure = True         # loop detection + pose-graph optimisation
        self.local_window = 150.0        # m of recent flight path whose keyframes form the
                                         # map used for localisation (older areas are only
                                         # matched through loop closure)
        self.pg_kf_dist = 2.0            # m between pose-graph keyframes
        self.pg_kf_yaw_deg = 20.0        # or this much rotation
        self.pg_scan_voxel = 0.25        # keyframe scans are stored at this resolution
        self.loop_radius = 10.0          # m: look for an old keyframe this close ...
        self.loop_min_path = 40.0        # ... that was visited at least this much path ago
        self.loop_every = 3              # try loop detection every N keyframes
        self.global_reloc_after = 8.0    # s lost before searching the WHOLE map
        self.global_reloc_every = 10.0   # s between whole-map searches (they are slow)
        self.global_reloc_spacing = 5.0  # m between candidate starting positions
        self.map_insert_min_frac = 0.3   # only insert scans that matched well ...
        self.map_insert_max_rmse = 0.25  # ... with a reasonable residual
        self.kf_dist = 0.5               # m moved before a scan is added to the map
        self.kf_yaw_deg = 5.0            # or this much rotation
        self.kf_time = 1.0               # or this much time


class SlamEstimator:
    def __init__(self, params=None):
        self.prm = params or SlamParams()
        self.att = None
        self.kf = None
        self.map = VoxelMap(self.prm.map_voxel)
        self.submap = None
        self.submap_centre = None
        self.submap_time = -1e9
        self.last_imu_t = None
        self._a_motion = np.zeros(3)
        self._static = True              # on the ground before take-off: gravity is reliable
        self.last_xy_fix_t = -1e9        # time of the last LiDAR fix that constrained x and y
        self._v_prev = None
        self.baro0 = None
        self._sweep = []                 # list of (t, Nx3 map-frame pts)
        self._sweep_t0 = None
        self.obstacle_pts = np.empty((0, 3))   # latest points in the level body frame
        self._obs_buf = []
        self.pg = PoseGraph()
        self.map_version = 0             # incremented whenever the map is rebuilt after a loop closure
        self.loop_events = []            # (t, keyframe i, keyframe j, max correction m)
        self._last_loop_try = -1
        self.stats = {"icp_calls": 0, "icp_ok": 0, "icp_ms": [], "weak_z": 0, "weak_xy": 0,
                      "map_inserts": 0, "relocks": 0, "gated": 0}
        self._relock_cand = None
        self._relock_k = 0
        self._last_global_try = -1e9
        self._global_cand = None
        self._global_map = None          # (n_keyframes, map_version, Submap)
        self._last_scan_rel = None       # last sweep relative to the estimate (for global search)
        self._lost_scans = []            # sweeps collected while lost (relative to the estimate)
        self.last_icp = None
        self.last_inserted = None
        self._since_kf = []
        self._last_kf = None             # (t, p, yaw) of the last scan added to the map

    # -- initialisation ------------------------------------------------------
    def initialise(self, accel_samples, baro_alt=None, p0=None):
        """Call while the drone sits still. Map frame = this pose, yaw 0."""
        a = np.mean(np.asarray(accel_samples, dtype=np.float64), axis=0)
        self.att = AttitudeFilter.from_accel(a, yaw=0.0)
        self.kf = PosVelKF(np.zeros(3) if p0 is None else np.asarray(p0, float), np.zeros(3))
        self.baro0 = baro_alt
        self.z0 = float(self.kf.x[2])

    @property
    def ready(self):
        return self.att is not None

    @property
    def R(self):
        return self.att.R

    @property
    def p(self):
        return self.kf.x[0:3].copy()

    @property
    def v(self):
        return self.kf.x[3:6].copy()

    @property
    def yaw(self):
        return yaw_of(self.att.R)

    # -- sensors -------------------------------------------------------------
    def on_imu(self, gyro, accel, t):
        if self.last_imu_t is not None:
            dt = t - self.last_imu_t
            if 0.0 < dt < 0.25:
                aided = False      # motion-acceleration feedback removed (it could reinforce errors)
                # with a recent LiDAR fix the velocity (and so the drone's own
                # acceleration) is trustworthy and is removed from the accelerometer;
                # without one, assume small acceleration (we hover when lost)
                self.att.step(gyro, accel, dt, self._a_motion if aided else None)
                a_w = self.att.R @ np.asarray(accel, dtype=np.float64) + GRAV_W
                self.kf.predict(a_w, dt)
                # low-passed motion acceleration from the (LiDAR-corrected) velocity
                v = self.kf.x[3:6]
                if self._v_prev is not None:
                    a_v = (v - self._v_prev) / dt
                    k = min(1.0, dt / 0.3)
                    self._a_motion = (1 - k) * self._a_motion + k * np.clip(a_v, -3.0, 3.0)
                self._v_prev = v.copy()
        self.last_imu_t = t

    def on_baro(self, alt):
        if self.baro0 is None:
            self.baro0 = alt
            return
        self.kf.update_z(self.z0 - (alt - self.baro0), self.prm.baro_sigma)

    def on_lidar(self, pts_sensor, t):
        """pts_sensor: Nx3 in the LiDAR frame (SensorLocalFrame, no rotation vs body)."""
        if pts_sensor is None or len(pts_sensor) == 0:
            return
        pts = np.asarray(pts_sensor, dtype=np.float64)
        r = np.linalg.norm(pts, axis=1)
        pts = pts[(r > self.prm.min_range) & (r < self.prm.max_range)]
        if len(pts) == 0:
            return
        body = pts + self.prm.lidar_offset
        # obstacle buffer in the level body frame (roll/pitch removed, yaw kept as body)
        lvl = body @ level_rotation(self.att.R).T
        self._obs_buf.append((t, lvl))
        self._obs_buf = [(tt, q) for (tt, q) in self._obs_buf if t - tt < 0.4]
        self.obstacle_pts = np.vstack([q for (_, q) in self._obs_buf])
        # map-frame points using the current (predicted) pose
        world = body @ self.att.R.T + self.kf.x[0:3]
        if self._sweep_t0 is None:
            self._sweep_t0 = t
        self._sweep.append(world)

    def add_obstacle_points(self, body_pts, t):
        """Extra obstacle points (e.g. from the depth camera) for the safety/avoidance
        layer. They do not affect localisation."""
        if body_pts is None or len(body_pts) == 0:
            return
        lvl = np.asarray(body_pts, dtype=np.float64) @ level_rotation(self.att.R).T
        self._obs_buf.append((t, lvl))
        self._obs_buf = [(tt, q) for (tt, q) in self._obs_buf if t - tt < 0.4]
        self.obstacle_pts = np.vstack([q for (_, q) in self._obs_buf])

    # -- scan matching ---------------------------------------------------------
    def _rebuild_submap(self, now):
        if len(self.pg) >= 3:
            # local map = recent keyframes (+ scans since the last one): consistent with
            # the current drift, so old, slightly offset copies of a place can't confuse it
            cum = self.pg.cum
            idx = [i for i in range(len(self.pg)) if cum[-1] - cum[i] < self.prm.local_window]
            parts = [self.pg.world_scan(i) for i in idx] + list(self._since_kf)
            pts = np.vstack(parts)
            d = pts[:, :2] - self.p[:2]
            pts = pts[(d[:, 0] ** 2 + d[:, 1] ** 2) < self.prm.submap_radius ** 2]
        else:
            pts = self.map.near(self.p, self.prm.submap_radius)
        if self.prm.submap_voxel > self.map.voxel:
            pts = voxel_downsample(pts, self.prm.submap_voxel)
        self.submap = Submap(pts)
        self.submap_centre = self.p
        self.submap_time = now

    def maybe_scan_match(self, t):
        """Call often. Runs ICP once enough LiDAR data has been collected.
        Returns the ICPResult when a match was attempted, else None."""
        if self._sweep_t0 is None or t - self._sweep_t0 < self.prm.sweep_period:
            return None
        scan = np.vstack(self._sweep)
        self._sweep, self._sweep_t0 = [], None
        scan_ds = voxel_downsample(scan, self.prm.scan_voxel)
        self._last_scan_rel = (scan_ds - self.p, self.yaw)
        # while lost (and hovering/turning on the spot) keep collecting sweeps so the
        # whole-map search gets a full 360-degree view instead of one 0.2 s slice
        if self.fix_age(t) > 2.0:
            self._lost_scans.append((t, scan_ds - self.p))
            self._lost_scans = [(tt, q) for (tt, q) in self._lost_scans if t - tt < 12.0]
        else:
            self._lost_scans = []

        # first scans build the initial map
        if len(self.map) < 500:
            self.map.insert(scan, t)
            self.last_xy_fix_t = t
            return None
        if not self.prm.use_icp:
            return None

        moved = self.submap_centre is None or \
            np.linalg.norm(self.p[:2] - self.submap_centre[:2]) > self.prm.submap_rebuild_dist
        if self.submap is None or moved or t - self.submap_time > self.prm.submap_rebuild_time:
            self._rebuild_submap(t)

        c = self.p
        if self.fix_age(t) > 1.0:
            # Relocalising after losing the fix: wider search. After a few seconds the
            # estimate may be several metres off, so also try shifted starting guesses
            # (one per scan, round-robin). Accept only when two consecutive matches
            # agree on the same absolute position and yaw.
            off = np.zeros(3)
            if self.fix_age(t) > 5.0:
                k = self._relock_k % len(RELOCK_OFFSETS)
                off[:2] = RELOCK_OFFSETS[k]
                self._relock_k += 1
            c0 = c + off
            res = icp_4dof(scan_ds + off, c0, self.submap, iters=20,
                           max_dist=(4.0, 2.5, 1.5, 0.8), min_frac=0.15)
            good = res.ok and res.rmse < 0.3 and not (res.weak[0] or res.weak[1])
            cand = (c0 + res.t, res.dyaw)
            prev = self._relock_cand
            self._relock_cand = cand if good else None
            res.ok = bool(good and prev is not None and
                          np.linalg.norm(cand[0] - prev[0]) < 0.4 and abs(cand[1] - prev[1]) < 0.03)
            res.t = c0 + res.t - c                    # total correction relative to the estimate
            if res.ok:
                self.stats["relocks"] += 1
        else:
            # search further when the filter itself is less sure where it is
            r0 = float(np.clip(1.5 + 3.0 * self.kf.pos_sigma(), 1.5, 4.0))
            res = icp_4dof(scan_ds, c, self.submap, max_dist=(r0, max(1.0, r0 * 0.6), 0.6))
        self.stats["icp_calls"] += 1
        self.stats["icp_ms"].append(res.ms)
        self.last_icp = res
        if not res.ok:
            return res
        # innovation gate: a well-tracked drone should only need small corrections.
        # A big jump right after a good fix is far more likely a wrong match
        # (e.g. sliding along a long wall) than real drift, so reject it.
        # Statistical gate: accept the correction if it is plausible given how
        # uncertain the filter currently is (small corrections are always fine).
        # A fixed metre limit rejected correct fixes after fast drift (braking).
        axes = ~res.weak[:3]
        var = np.full(3, self.prm.icp_sigma ** 2)
        d2 = self.kf.position_mahalanobis(c + res.t, np.diag(var), axes)
        size = float(np.linalg.norm(np.where(res.weak[:3], 0.0, res.t)))
        if (size > self.prm.gate_base and d2 > self.prm.gate_chi2) or size > self.prm.gate_max or \
                abs(res.dyaw) > math.radians(self.prm.gate_yaw_deg + 10.0 * self.fix_age(t)):
            res.ok = False
            self.stats["gated"] += 1
            return res
        self.stats["icp_ok"] += 1

        # apply correction: yaw directly, position through the Kalman filter
        if not res.weak[3]:
            self.att.correct_yaw(res.dyaw)
        p_meas = c + res.t
        var = np.full(3, self.prm.icp_sigma ** 2)
        var[res.weak[:3]] = 1e6                         # don't trust weak directions
        if res.weak[2]:
            self.stats["weak_z"] += 1
        if res.weak[0] or res.weak[1]:
            self.stats["weak_xy"] += 1
        self.kf.update_position(p_meas, np.diag(var))
        if not (res.weak[0] or res.weak[1]):
            self.last_xy_fix_t = t

        fully_constrained = not res.weak.any()
        if fully_constrained and res.inlier_frac >= self.prm.map_insert_min_frac \
                and res.rmse <= self.prm.map_insert_max_rmse and self._is_keyframe(t):
            # re-project the raw sweep with the corrected (posterior) pose
            dy = 0.0 if res.weak[3] else res.dyaw
            corrected = (scan - c) @ Rz(dy).T + self.p
            self.map.insert(corrected, t)
            self.stats["map_inserts"] += 1
            self._last_kf = (t, self.p, self.yaw)
            self.last_inserted = (self.p, corrected)      # for the occupancy grid
            self._since_kf.append(voxel_downsample(corrected, self.prm.pg_scan_voxel))
            self._pose_graph_step(t, corrected)
        return res

    # -- loop closure ----------------------------------------------------------
    def _pose_graph_step(self, t, corrected_world):
        pose = np.array([*self.p, self.yaw])
        if len(self.pg):
            last = self.pg.poses[-1]
            if (np.linalg.norm(pose[:3] - last[:3]) < self.prm.pg_kf_dist and
                    abs(wrap(pose[3] - last[3])) < math.radians(self.prm.pg_kf_yaw_deg)):
                return
        local = voxel_downsample((corrected_world - pose[:3]) @ Rz(pose[3]), self.prm.pg_scan_voxel)
        k = self.pg.add(pose, local, t)
        self._since_kf = []
        if self.prm.loop_closure and k - self._last_loop_try >= self.prm.loop_every:
            self._last_loop_try = k
            self._try_loop(t, k)

    def _try_loop(self, t, k):
        pg = self.pg
        P = np.array(pg.poses)
        cum = np.array(pg.cum)
        old = (cum[k] - cum) > self.prm.loop_min_path
        if not old.any():
            return False
        d = np.linalg.norm(P[:, :2] - P[k, :2], axis=1)
        cand = np.where(old & (d < self.prm.loop_radius))[0]
        if len(cand) == 0:
            return False
        j = int(cand[np.argmin(d[cand])])
        # target: old keyframes around j only (not the recent, possibly drifted, ones)
        near = np.where(old & (np.linalg.norm(P[:, :2] - P[j, :2], axis=1) < 15.0))[0]
        tgt = np.vstack([pg.world_scan(m) for m in near])
        sub = Submap(voxel_downsample(tgt, 0.3))
        if not sub.ok:
            return False
        src = voxel_downsample(pg.world_scan(k), 0.5)
        best = None
        for off in [(0, 0), (2, 0), (-2, 0), (0, 2), (0, -2)]:
            o = np.array([off[0], off[1], 0.0])
            r = icp_4dof(src + o, P[k, :3] + o, sub, iters=25, max_dist=(3.0, 2.0, 1.0, 0.5), min_frac=0.2)
            if r.ok and r.rmse < 0.15 and not r.weak.any() and r.n_inliers >= 300:
                if best is None or r.rmse < best[0].rmse:
                    best = (r, o)
        if best is None:
            return False
        r, o = best
        pose_k = np.array([*(P[k, :3] + o + r.t), wrap(P[k, 3] + r.dyaw)])
        if np.linalg.norm(pose_k[:3] - P[k, :3]) < 0.15 and abs(r.dyaw) < math.radians(0.5):
            return False                                   # already consistent: nothing to fix
        old_k = P[k].copy()
        pg.add_loop(j, k, pose_k)
        moved = pg.optimise()
        self._apply_graph_correction(old_k, pg.poses[k])
        self._rebuild_map()
        self.loop_events.append((t, j, k, moved))
        self.stats["loops"] = self.stats.get("loops", 0) + 1
        return True

    def _apply_graph_correction(self, old, new):
        """Move the live state by the same rigid 4-DOF change as the newest keyframe."""
        dy = wrap(new[3] - old[3])
        Rd = Rz(dy)
        self.kf.x[0:3] = Rd @ (self.kf.x[0:3] - old[:3]) + new[:3]
        self.kf.x[3:6] = Rd @ self.kf.x[3:6]
        self.kf.x[6:9] = Rd @ self.kf.x[6:9]
        self.att.correct_yaw(dy)
        self._sweep, self._sweep_t0 = [], None             # drop half-built sweep (old frame)
        self._since_kf = []

    def _rebuild_map(self):
        self.map = VoxelMap(self.prm.map_voxel)
        for i in range(len(self.pg)):
            self.map.insert(self.pg.world_scan(i), self.pg.times[i] if i < len(self.pg.times) else 0.0)
        self.submap = None
        self.map_version += 1

    def try_global_relocalise(self, t):
        """When lost for a while, the estimate may be tens of metres off - too far for
        the local search. Try the last scan from a grid of starting positions over
        the whole mapped area (every few metres along the flown path) and several
        headings. Accept only an unambiguous match that is found twice in a row
        (the drone is holding position while lost, so both must agree).
        Returns True if the pose was reset."""
        if (self.fix_age(t) < self.prm.global_reloc_after or len(self.pg) < 5 or
                self._last_scan_rel is None or t - self._last_global_try < self.prm.global_reloc_every):
            return False
        self._last_global_try = t
        t0 = time.time()
        key = (len(self.pg), self.map_version)
        if self._global_map is None or self._global_map[0] < key[0] - 5 or self._global_map[1] != key[1]:
            allp = np.vstack([self.pg.world_scan(i) for i in range(len(self.pg))])
            self._global_map = (key[0], key[1], Submap(voxel_downsample(allp, 0.35)))
        sub = self._global_map[2]
        if not sub.ok:
            return False
        rel, yaw_then = self._last_scan_rel
        if len(self._lost_scans) >= 10:
            rel = voxel_downsample(np.vstack([q for (_, q) in self._lost_scans]), 0.4)
            yaw_then = self.yaw
        # 1) coarse search: grid over the mapped area x a few headings, scored by the
        #    fraction of (thinned) scan points that land on map points. Cheap.
        P = np.array(self.pg.poses)
        lo, hi = P[:, :2].min(axis=0) - 10.0, P[:, :2].max(axis=0) + 10.0
        sp = 4.0
        gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + 1e-6, sp), np.arange(lo[1], hi[1] + 1e-6, sp))
        grid = np.stack([gx.ravel(), gy.ravel()], 1)
        # bounded cost: only within 60 m of the current estimate, at most ~600 cells
        grid = grid[np.hypot(grid[:, 0] - self.p[0], grid[:, 1] - self.p[1]) < 60.0]
        if len(grid) > 600:
            grid = grid[np.linspace(0, len(grid) - 1, 600).astype(int)]
        coarse = voxel_downsample(rel, 1.0)
        if len(coarse) > 600:
            coarse = coarse[np.linspace(0, len(coarse) - 1, 600).astype(int)]
        z = self.p[2]
        scored = []
        for dy_deg in (0.0, 20.0, -20.0):
            q = coarse @ Rz(math.radians(dy_deg)).T
            for g in grid:
                c = np.array([g[0], g[1], z])
                d, _ = sub.tree.query(q + c, distance_upper_bound=0.8)
                scored.append((float(np.isfinite(d).mean()), c, math.radians(dy_deg)))
        scored.sort(key=lambda x: -x[0])
        picks = []
        for sc in scored:
            if all(np.linalg.norm(sc[1][:2] - p_[1][:2]) > 3.0 or abs(sc[2] - p_[2]) > 0.2 for p_ in picks):
                picks.append(sc)
            if len(picks) >= 8:
                break
        # 2) refine the best few with ICP
        results = []
        for frac0, c, dy in picks:
            pts = rel @ Rz(dy).T + c
            r = icp_4dof(pts, c, sub, iters=20, max_dist=(2.0, 1.2, 0.6), min_frac=0.1, min_inliers=200)
            if r.ok and not r.weak.any():
                # a 360-degree scan also sees unmapped areas, so judge by inliers + residual
                results.append((r.rmse / max(r.inlier_frac, 1e-3), c + r.t, wrap(yaw_then + dy + r.dyaw), r.inlier_frac))
        starts = picks
        self.stats["global_ms"] = self.stats.get("global_ms", []) + [(time.time() - t0) * 1000.0]
        if not results:
            self._global_cand = None
            return False
        results.sort(key=lambda x: x[0])
        best = results[0]
        if DEBUG:
            print("[global] %d starts, %d ok, scan %d pts; best:" % (len(starts), len(results), len(rel)),
                  [(round(r_[0], 3), np.round(r_[1][:2], 1).tolist()) for r_ in results[:5]])
        # ambiguity: a clearly different place that fits almost as well -> don't trust either
        for other in results[1:]:
            if np.linalg.norm(other[1][:2] - best[1][:2]) > 3.0 and other[0] < 1.25 * best[0]:
                self._global_cand = None
                return False
        prev = self._global_cand
        self._global_cand = best
        if prev is None or np.linalg.norm(prev[1] - best[1]) > 1.0 or abs(wrap(prev[2] - best[2])) > math.radians(3):
            return False
        # accept: move the estimate there (the drone is hovering, so velocity ~0)
        self.att.correct_yaw(wrap(best[2] - self.yaw))
        self.kf.x[0:3] = best[1]
        self.kf.x[3:6] = 0.0
        self.kf.P = np.diag([0.04] * 3 + [0.04] * 3 + [0.25] * 3)
        self._sweep, self._sweep_t0 = [], None
        self._since_kf = []
        self.submap = None
        self._global_cand = None
        self.last_xy_fix_t = t
        self.stats["global_relocks"] = self.stats.get("global_relocks", 0) + 1
        return True

    def assume_hover(self, sigma=0.1):
        """Zero-velocity pseudo-measurement. Use ONLY while the drone has been told to
        hold still for a while (the autopilot is holding it) and LiDAR has no fix:
        it stops the IMU-only estimate from running away while we search."""
        self.kf.update_zero_velocity(sigma)

    def assume_velocity(self, v_world, sigma=0.3):
        """Like assume_hover, but while the autopilot is flying a known, slow
        commanded velocity (backtracking along the already-flown path)."""
        self.kf.update_velocity(v_world, sigma)

    def fix_age(self, t):
        """Seconds since LiDAR last pinned down x and y. Large = flying on IMU only."""
        return t - self.last_xy_fix_t

    def set_flying(self):
        self._static = False

    def _is_keyframe(self, t):
        if self._last_kf is None:
            return True
        t0, p0, y0 = self._last_kf
        return (np.linalg.norm(self.p - p0) > self.prm.kf_dist or
                abs(wrap(self.yaw - y0)) > math.radians(self.prm.kf_yaw_deg) or
                t - t0 > self.prm.kf_time)


# ----------------------------------------------------------------------------
# Obstacle avoidance (VFH-style) + waypoint controller
# ----------------------------------------------------------------------------
class NavParams:
    def __init__(self):
        self.cruise_speed = 2.0       # m/s
        self.max_vz = 1.0             # m/s
        self.max_yaw_rate = 45.0      # deg/s
        self.lookahead = 8.0          # m, required free distance along a heading
        self.stop_dist = 3.0          # m, closer than this ahead -> stop/climb
        self.half_width = 1.5         # m, corridor half-width (drone + margin)
        self.z_band = 1.0             # m above/below the drone treated as "in the way"
        self.fov_deg = 80.0           # candidate headings +-this (LiDAR sees +-90)
        self.step_deg = 5.0
        self.reach_xy = 1.0           # m
        self.reach_z = 0.6            # m
        self.climb_step = 2.0         # m to climb when blocked
        self.max_alt = 15.0           # m above start
        self.face_motion = True       # nose points where we fly (LiDAR only sees forward)
        self.safety_r = 2.5           # m: closer than this to anything -> push away from it
        self.push_gain = 0.8          # m/s of push at contact distance
        self.lost_after = 3.0         # s without an x/y LiDAR fix -> stop and search
        self.slow_after = 1.0         # s without a fix -> fly slowly
        self.search_yaw_rate = 20.0   # deg/s while searching


def clearance(pts_lvl, heading, prm):
    """Free distance along `heading` (rad, relative to the body x-axis) in a corridor."""
    if len(pts_lvl) == 0:
        return prm.lookahead
    c, s = math.cos(heading), math.sin(heading)
    x = pts_lvl[:, 0] * c + pts_lvl[:, 1] * s
    y = -pts_lvl[:, 0] * s + pts_lvl[:, 1] * c
    z = pts_lvl[:, 2]
    m = (x > 0) & (x < prm.lookahead) & (np.abs(y) < prm.half_width) & (np.abs(z) < prm.z_band)
    return float(x[m].min()) if m.any() else prm.lookahead


def choose_heading(pts_lvl, goal_bearing, prm, prefer=None):
    """Returns (heading_rel_body, free_distance, blocked).
    prefer: previously chosen heading (relative to the body). Sticking close to it
    stops the drone flipping between 'go left' and 'go right' in front of a wall."""
    cands = np.radians(np.arange(-prm.fov_deg, prm.fov_deg + 1e-6, prm.step_deg))
    clear = np.array([clearance(pts_lvl, h, prm) for h in cands])
    gb = float(np.clip(goal_bearing, -math.radians(prm.fov_deg), math.radians(prm.fov_deg)))
    free = clear >= prm.lookahead - 1e-6
    if free.any():
        cost = np.abs(cands - gb)
        if prefer is not None:
            cost = cost + 0.8 * np.abs(cands - prefer)
        i = np.argmin(np.where(free, cost, np.inf))
        return float(cands[i]), float(clear[i]), False
    i = int(np.argmax(clear))
    if clear[i] > prm.stop_dist:
        return float(cands[i]), float(clear[i]), False
    return 0.0, float(clear[i]), True


class WaypointNavigator:
    """Follows waypoints (map frame, NED) using ONLY the estimator's pose."""

    def __init__(self, waypoints, params=None):
        self.wps = [np.asarray(w, dtype=np.float64) for w in waypoints]
        self.i = 0
        self.prm = params or NavParams()
        self.climb_target = None
        self.state = "go"
        self._last_h_world = None

    @property
    def done(self):
        return self.i >= len(self.wps)

    @property
    def goal(self):
        return None if self.done else self.wps[self.i]

    def command(self, p, yaw, pts_lvl, fix_age=0.0):
        """Navigation command plus a safety layer that works without localisation:
        if anything the LiDAR sees is within safety_r at flying height, remove the
        velocity component toward it and push gently away."""
        (vx, vy, vz, yr), status = self._command(p, yaw, pts_lvl, fix_age)
        prm = self.prm
        if len(pts_lvl):
            near = pts_lvl[(np.abs(pts_lvl[:, 2]) < prm.z_band)]
            if len(near):
                dh = np.hypot(near[:, 0], near[:, 1])
                i = int(np.argmin(dh))
                d = float(dh[i])
                if d < prm.safety_r:
                    n = near[i, :2] / max(d, 1e-6)             # direction to the obstacle (body)
                    toward = vx * n[0] + vy * n[1]
                    if toward > 0:
                        vx, vy = vx - toward * n[0], vy - toward * n[1]
                    push = prm.push_gain * (prm.safety_r - d) / prm.safety_r
                    vx, vy = vx - push * n[0], vy - push * n[1]
                    status += " (too close %.1f m)" % d
        return (vx, vy, vz, yr), status

    def _command(self, p, yaw, pts_lvl, fix_age=0.0):
        """Returns body-frame (vx, vy, vz_down, yaw_rate_deg) and a status string.
        fix_age: seconds since the last good LiDAR position fix. If localisation is
        lost the drone stops (the autopilot holds it) and turns slowly so the LiDAR
        can find structure again, instead of flying on a drifting estimate."""
        prm = self.prm
        if self.done:
            return (0.0, 0.0, 0.0, 0.0), "done"
        if fix_age > prm.lost_after:
            return (0.0, 0.0, 0.0, prm.search_yaw_rate), "lost: searching"
        g = self.wps[self.i]
        dxy = g[:2] - p[:2]
        dist = float(np.linalg.norm(dxy))
        if self.climb_target is not None and dist > 2 * prm.reach_xy:
            z_goal = min(g[2], self.climb_target)       # NED: smaller z = higher
        else:
            z_goal = g[2]
        dz = z_goal - p[2]
        if dist < prm.reach_xy and abs(g[2] - p[2]) < prm.reach_z:
            self.i += 1
            self.climb_target = None
            self._last_h_world = None
            return (0.0, 0.0, 0.0, 0.0), "reached wp %d" % self.i

        vz = float(np.clip(0.8 * dz, -prm.max_vz, prm.max_vz))
        if dist < prm.reach_xy:                          # only altitude left
            return (0.0, 0.0, vz, 0.0), "altitude"

        bearing_world = math.atan2(dxy[1], dxy[0])
        goal_rel = wrap(bearing_world - yaw)
        # goal behind us / outside what the LiDAR sees: turn first
        if abs(goal_rel) > math.radians(prm.fov_deg):
            yr = math.copysign(prm.max_yaw_rate, goal_rel)
            return (0.0, 0.0, vz, yr), "turning"

        prefer = None
        if self._last_h_world is not None:
            pr = wrap(self._last_h_world - yaw)
            if abs(pr) <= math.radians(prm.fov_deg):
                prefer = pr
        h, free, blocked = choose_heading(pts_lvl, goal_rel, prm, prefer)
        self._last_h_world = wrap(yaw + h)
        if blocked:
            alt_now = -p[2]
            if alt_now < prm.max_alt - 0.3:
                # stop and climb above the obstacle
                target = min(alt_now + prm.climb_step, prm.max_alt)
                self.climb_target = -target
                return (0.0, 0.0, -prm.max_vz, 0.0), "blocked: climbing"
            # at the altitude limit: rotate on the spot to look for a gap
            return (0.0, 0.0, 0.0, prm.max_yaw_rate), "blocked: searching"

        speed = min(prm.cruise_speed, 0.6 * dist + 0.3, 0.5 * free + 0.2)
        if fix_age > prm.slow_after:
            speed = min(speed, 0.7)
        if prm.face_motion:
            yr = float(np.clip(math.degrees(h) * 1.5, -prm.max_yaw_rate, prm.max_yaw_rate))
            # slow down while the nose is still swinging round
            speed *= max(0.2, math.cos(h)) if abs(h) < math.pi / 2 else 0.2
        else:
            yr = 0.0
        vx, vy = speed * math.cos(h), speed * math.sin(h)
        status = "avoiding" if abs(wrap(h - goal_rel)) > math.radians(10) else "cruise"
        return (vx, vy, vz, yr), status
