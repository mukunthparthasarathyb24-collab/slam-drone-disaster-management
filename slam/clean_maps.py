"""
clean_maps.py - make CloudCompare-ready clouds from a run folder.

CloudCompare can crash when the SOR filter is applied to several large ASCII
clouds at once (it holds them all in memory). This does the cleaning here:

  1. voxel downsample  (default 0.10 m)  -> far fewer points, same shape
  2. statistical outlier removal (SOR)   -> same idea as CloudCompare's SOR:
     drop points whose mean distance to their k nearest neighbours is more than
     n_sigma standard deviations above the average
  3. writes BINARY PLY (loads much faster than ASCII):
       map_lidar_clean.ply   map_dense_clean.ply   map_merged_clean.ply
     same frame as the other PLYs: x forward at take-off, y left, z up, with a
     height_m scalar field and colours by height.

Usage (WSL):
    python3 clean_maps.py runs/2026-11-28_08-00-07
    python3 clean_maps.py runs/2026-11-28_08-00-07 --voxel 0.15 --k 8 --sigma 1.5
"""
import argparse
import os
import sys

import numpy as np
from scipy.spatial import cKDTree


def read_ply(path):
    """Reads the ASCII or binary PLYs this project writes (x y z r g b [height_m])."""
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
        if binary:
            dt = np.dtype([(name, "<f4" if t == "float" else "u1") for (t, name) in props])
            a = np.frombuffer(f.read(n * dt.itemsize), dtype=dt, count=n)
            return np.column_stack([a["x"], a["y"], a["z"]]).astype(np.float64)
        data = np.loadtxt(f, max_rows=n, usecols=(0, 1, 2), ndmin=2)
        return data


def voxel_down(P, v):
    if v <= 0 or len(P) == 0:
        return P
    key = np.floor(P / v).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    return P[np.sort(idx)]


def sor(P, k=8, n_sigma=1.5):
    if len(P) <= k + 1:
        return P
    d, _ = cKDTree(P).query(P, k=k + 1)
    m = d[:, 1:].mean(axis=1)
    keep = m < m.mean() + n_sigma * m.std()
    return P[keep]


def height_colors(z):
    lo, hi = np.percentile(z, 1), np.percentile(z, 99)
    t = np.clip((z - lo) / max(hi - lo, 1e-6), 0, 1)
    r = np.clip(1.5 - np.abs(4 * t - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * t - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * t - 1), 0, 1)
    return (np.column_stack([r, g, b]) * 255).astype(np.uint8)


def write_ply_binary(path, P):
    col = height_colors(P[:, 2])
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("height_m", "<f4")])
    a = np.empty(len(P), dtype=dt)
    a["x"], a["y"], a["z"] = P[:, 0], P[:, 1], P[:, 2]
    a["red"], a["green"], a["blue"] = col[:, 0], col[:, 1], col[:, 2]
    a["height_m"] = P[:, 2]
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                 "property float height_m\nend_header\n" % len(P)).encode("ascii"))
        f.write(a.tobytes())


def clean_run(run_dir, voxel=0.10, k=8, n_sigma=1.5, verbose=True):
    out = {}
    clouds = []
    for src, dst in (("map.ply", "map_lidar_clean.ply"), ("map_dense.ply", "map_dense_clean.ply")):
        p = os.path.join(run_dir, src)
        if not os.path.exists(p):
            continue
        P = read_ply(p)
        n0 = len(P)
        P = sor(voxel_down(P, voxel), k, n_sigma)
        write_ply_binary(os.path.join(run_dir, dst), P)
        clouds.append(P)
        out[dst] = (n0, len(P))
        if verbose:
            print("  %-22s %8d -> %8d points" % (dst, n0, len(P)))
    if len(clouds) == 2:
        M = voxel_down(np.vstack(clouds), voxel)
        write_ply_binary(os.path.join(run_dir, "map_merged_clean.ply"), M)
        out["map_merged_clean.ply"] = (sum(len(c) for c in clouds), len(M))
        if verbose:
            print("  %-22s %8s -> %8d points" % ("map_merged_clean.ply", "", len(M)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--voxel", type=float, default=0.10, help="m (0 = no downsampling)")
    ap.add_argument("--k", type=int, default=8, help="neighbours for SOR")
    ap.add_argument("--sigma", type=float, default=1.5, help="SOR threshold in std devs")
    a = ap.parse_args()
    if not os.path.isdir(a.run_dir):
        sys.exit("no such folder: " + a.run_dir)
    print("[*] cleaning", a.run_dir)
    clean_run(a.run_dir, a.voxel, a.k, a.sigma)
