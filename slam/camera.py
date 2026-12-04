"""
camera.py - FPV camera (RGB + depth) for the drone.

* CameraReader : background thread with its own AirSim connection that grabs the
                 RGB image and the depth image of camera "0" a few times a second.
* depth_to_body: turns a depth image into 3D points in the drone's body frame.
* DenseMapper  : puts those points into a 3D voxel map using the drone's OWN pose
                 estimate. The camera sees +-45 deg up/down, so walls, trees and
                 buildings get their full height (the 16-channel LiDAR only sees a
                 thin +-10/20 deg band).
* render_*     : small helpers for the live window.

Everything that needs AirSim is inside CameraReader; the rest is numpy/OpenCV only.
"""
import math
import threading
import time

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


class CameraReader(threading.Thread):
    def __init__(self, airsim_mod, ip, camera="0", vehicle="Drone1", hz=5.0, want_depth=True):
        threading.Thread.__init__(self)
        self.daemon = True
        self.airsim = airsim_mod
        self.c = airsim_mod.MultirotorClient(ip=ip)
        self.camera = camera
        self.vehicle = vehicle
        self.period = 1.0 / hz
        self.want_depth = want_depth
        self.lock = threading.Lock()
        self.latest = None            # (t, rgb_bgr uint8 HxWx3, depth float32 HxW or None)
        self.n_frames = 0
        self.err = None
        self.stop_flag = False
        self.depth_ok = None          # None = unknown, False = not provided by the sim
        self._mode = "external"       # how simGetImages is called (see _get_images)
        self.call_style = None        # the style that worked (reported at the end)

    def run(self):
        A = self.airsim
        while not self.stop_flag:
            t0 = time.time()
            try:
                reqs = [A.ImageRequest(self.camera, A.ImageType.Scene, False, True)]
                if self.want_depth and self.depth_ok is not False:
                    reqs.append(A.ImageRequest(self.camera, A.ImageType.DepthPerspective, True, False))
                res = self._get_images(reqs)
                rgb = None
                if res and len(res[0].image_data_uint8) > 0:
                    buf = np.frombuffer(res[0].image_data_uint8, dtype=np.uint8)
                    rgb = cv2.imdecode(buf, cv2.IMREAD_COLOR) if cv2 is not None else None
                depth = None
                if len(res) > 1:
                    r = res[1]
                    if r.width > 0 and len(r.image_data_float) == r.width * r.height:
                        depth = np.array(r.image_data_float, dtype=np.float32).reshape(r.height, r.width)
                        self.depth_ok = True
                    elif self.depth_ok is None:
                        self.depth_ok = False
                ts = res[0].time_stamp * 1e-9 if res else time.time()
                if rgb is not None:
                    with self.lock:
                        self.latest = (ts, rgb, depth)
                        self.n_frames += 1
            except Exception as e:
                self.err = str(e)
                time.sleep(0.5)
            dt = time.time() - t0
            if dt < self.period:
                time.sleep(self.period - dt)

    def _get_images(self, reqs):
        """simGetImages that works whichever AirSim version is on each side.
        Your environment's AirSim server expects 3 arguments (requests, vehicle,
        external) while the pip client sends 2. Try every calling style, remember the
        one that works, and keep all error texts if none does."""
        A = self.airsim
        order = [self._mode] + [m for m in ("external", "plain", "normal") if m != self._mode]
        errs = []
        for m in order:
            try:
                if m == "normal":
                    res = self.c.simGetImages(reqs, vehicle_name=self.vehicle)
                else:
                    args = [reqs, self.vehicle] + ([False] if m == "external" else [])
                    raw = self.c.client.call("simGetImages", *args)
                    res = [A.ImageResponse.from_msgpack(r) for r in raw]
                if self._mode != m or self.call_style is None:
                    self.call_style = m
                self._mode = m
                return res
            except Exception as e:
                errs.append("%s: %s" % (m, str(e)[:160]))
        raise RuntimeError(" || ".join(errs))

    def get(self):
        with self.lock:
            return self.latest


def depth_to_body(depth, fov_deg=90.0, cam_offset=(0.5, 0.0, -0.1), step=4, min_d=1.0, max_d=35.0):
    """Depth (distance along each pixel's ray, metres) -> Nx3 points in the body frame
    (x forward, y right, z down). Camera assumed level and looking forward (as in
    settings.json: Pitch/Roll/Yaw 0)."""
    h, w = depth.shape
    f = (w / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    vs, us = np.mgrid[0:h:step, 0:w:step]
    d = depth[vs, us].astype(np.float64)
    ok = (d > min_d) & (d < max_d)
    x = np.ones_like(d)
    y = (us - (w - 1) / 2.0) / f
    z = (vs - (h - 1) / 2.0) / f
    n = np.sqrt(x * x + y * y + z * z)
    pts = np.stack([x / n * d, y / n * d, z / n * d], -1)[ok]
    return pts + np.asarray(cam_offset)


class DenseMapper:
    """3D map from the depth camera, placed with the drone's own pose estimate."""

    def __init__(self, voxel=0.2):
        from slam_core import VoxelMap
        self.map = VoxelMap(voxel)
        self.frames = 0

    def add(self, body_pts, R, p, t=0.0):
        if len(body_pts) == 0:
            return
        self.map.insert(body_pts @ R.T + p, t)
        self.frames += 1


def colorize_depth(depth, max_d=40.0, size=320):
    d = np.clip(np.nan_to_num(depth, nan=max_d, posinf=max_d), 0, max_d)
    img = (255 - (d / max_d * 255)).astype(np.uint8)
    img = cv2.applyColorMap(img, cv2.COLORMAP_TURBO)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)


def height_colors(z_up, lo=None, hi=None):
    """RGB uint8 colours for heights (turbo colormap)."""
    lo = np.percentile(z_up, 1) if lo is None else lo
    hi = np.percentile(z_up, 99) if hi is None else hi
    v = np.clip((z_up - lo) / max(hi - lo, 1e-6), 0, 1)
    lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0, ::-1]
    return lut[(v * 255).astype(int)]


def write_ply_colored(path, pts_ned, rgb=None, t=None):
    """PLY for CloudCompare / MeshLab, in a right-handed frame:
    x = forward at take-off, y = LEFT, z = UP (same convention as map.pgm / ROS).
    Colours by height unless rgb is given; height is also stored as a scalar field
    ("height_m") so CloudCompare can recolour, filter or rasterize by it."""
    P = np.asarray(pts_ned, dtype=np.float64).copy()
    if len(P) == 0:
        return
    P[:, 1] = -P[:, 1]
    P[:, 2] = -P[:, 2]
    col = height_colors(P[:, 2]) if rgb is None else np.broadcast_to(np.asarray(rgb), (len(P), 3))
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex %d\nproperty float x\nproperty float y\n"
                "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
                "property float height_m\n%send_header\n" % (len(P), "property float t_s\n" if t is not None else ""))
        if t is None:
            data = np.column_stack([P, col, P[:, 2]])
            np.savetxt(f, data, fmt="%.3f %.3f %.3f %d %d %d %.3f")
        else:
            data = np.column_stack([P, col, P[:, 2], np.asarray(t, dtype=np.float64)])
            np.savetxt(f, data, fmt="%.3f %.3f %.3f %d %d %d %.3f %.2f")


def height_map_image(pts_ned, res=0.5, path=None):
    """Top view: highest point in each cell, coloured by height, with a scale bar.
    x (forward at take-off) up the image, y (right) to the right."""
    P = np.asarray(pts_ned, dtype=np.float64)
    if len(P) == 0:
        return None
    zu = -P[:, 2]
    ij = np.floor(P[:, :2] / res).astype(int)
    i0, j0 = ij.min(axis=0)
    ij -= [i0, j0]
    H, W = ij.max(axis=0) + 1
    hm = np.full((H, W), np.nan)
    order = np.argsort(zu)                     # later (higher) points overwrite lower ones
    hm[ij[order, 0], ij[order, 1]] = zu[order]
    lo, hi = np.nanpercentile(hm, 1), np.nanpercentile(hm, 99)
    v = np.clip((hm - lo) / max(hi - lo, 1e-6), 0, 1)
    img = cv2.applyColorMap((np.nan_to_num(v) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[np.isnan(hm)] = (40, 40, 40)
    img = np.flipud(img)
    scale = max(1, int(600 / max(H, W)))
    img = cv2.resize(img, (W * scale, H * scale), interpolation=cv2.INTER_NEAREST)
    # scale bar
    bar = np.zeros((img.shape[0], 70, 3), np.uint8)
    for r in range(img.shape[0]):
        c = cv2.applyColorMap(np.array([[int(255 * (1 - r / max(img.shape[0] - 1, 1)))]], np.uint8),
                              cv2.COLORMAP_TURBO)[0, 0]
        bar[r, 5:25] = c
    cv2.putText(bar, "%.0fm" % hi, (27, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(bar, "%.0fm" % lo, (27, img.shape[0] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    out = np.hstack([img, bar])
    cv2.putText(out, "height map (max height per %.1f m cell), forward = up" % res, (5, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    if path:
        cv2.imwrite(path, out)
    return out
