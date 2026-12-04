"""
autolabel.py - self-supervised obstacle labels from the drone's own depth camera.

No human labelling. For every saved frame (RGB + depth + the drone's own attitude
and height from its IMU/barometer estimate):

  1. every depth pixel -> 3D point; rotate by the drone's attitude so "up" is up
  2. obstacle pixel  = closer than --max-range m AND more than --min-height m above
     the take-off ground level (sky and ground are therefore not obstacles)
  3. split into separate objects where the depth jumps (a tree in front of a
     building becomes its own object), drop tiny blobs
  4. write a YOLO dataset:
        <out>/det/  images/{train,val}, labels/{train,val}  (boxes, class 0 = obstacle)
        <out>/seg/  images/{train,val}, labels/{train,val}  (polygons, YOLO-seg format)
        <out>/masks/      per-frame obstacle masks (png, 255 = obstacle)
        <out>/previews/   RGB with mask + boxes drawn, and preview_grid.jpg
        <out>/det/data.yaml, <out>/seg/data.yaml, <out>/autolabel_report.txt

Only roll, pitch and height are used - these come from the IMU attitude filter and
the barometer, which stay good even when the LiDAR x/y position has drifted.

Known limits (geometry, not appearance):
  * assumes the ground is roughly flat at take-off level (slopes / ramps -> false
    obstacles or missed low ones; raise --min-height on uneven ground)
  * objects lower than --min-height (kerbs, debris piles) are not labelled
  * only one class ("obstacle"); objects touching each other at the same depth
    become one box (e.g. a continuous wall + building)
  * depth beyond --max-range is ignored, so far buildings are not labelled

Usage (WSL, AirSim folder), after flights made with --save-frames (on by default):
    python3 autolabel.py runs/2026-11-30_10-15-42
    python3 autolabel.py runs/2026-11-30_*  --out datasets/obstacles_v1
    yolo detect train data=datasets/obstacles_v1/det/data.yaml model=yolov8n.pt imgsz=256
"""
import argparse
import glob
import math
import os
import shutil
import time

import cv2
import numpy as np


def load_frames(run_dir):
    fdir = os.path.join(run_dir, "frames")
    csv_path = os.path.join(fdir, "frames.csv")
    if not os.path.exists(csv_path):
        return []
    data = np.atleast_2d(np.loadtxt(csv_path, delimiter=",", skiprows=1))
    out = []
    for row in data:
        k = int(row[0])
        rgb = os.path.join(fdir, "frame_%06d.png" % k)
        dep = os.path.join(fdir, "frame_%06d_depth.npy" % k)
        if os.path.exists(rgb) and os.path.exists(dep):
            out.append(dict(run=os.path.basename(os.path.normpath(run_dir)), k=k, t=row[1],
                            p=row[2:5], R=row[5:14].reshape(3, 3), fix_age=row[14], rgb=rgb, depth=dep))
    return out


_RAYS = {}


def rays(h, w, fov_deg):
    key = (h, w, fov_deg)
    if key not in _RAYS:
        f = (w / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
        vs, us = np.mgrid[0:h, 0:w]
        x = np.ones((h, w))
        y = (us - (w - 1) / 2.0) / f
        z = (vs - (h - 1) / 2.0) / f
        n = np.sqrt(x * x + y * y + z * z)
        _RAYS[key] = np.stack([x / n, y / n, z / n], -1)      # body frame: x fwd, y right, z down
    return _RAYS[key]


def obstacle_mask(depth, R, p, fov_deg=90.0, cam_offset=(0.5, 0.0, -0.1),
                  min_range=0.8, max_range=30.0, min_height=0.7):
    """Pixels that are near enough and stand above the take-off ground level."""
    h, w = depth.shape
    d = depth.astype(np.float64)
    ok = np.isfinite(d) & (d > min_range) & (d < max_range)
    P = rays(h, w, fov_deg) * d[..., None] + np.asarray(cam_offset)   # body frame
    down = P @ R[2]                                    # world "down" component (NED)
    height = -(p[2] + down)                            # metres above take-off ground
    return ok & (height > min_height), height


def split_objects(mask, depth, min_area, edge_rel=0.08):
    """Connected obstacle regions, cut where depth jumps by more than edge_rel (relative)."""
    m = mask.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    d = np.where(m > 0, depth, np.nan).astype(np.float32)
    ld = np.log(np.nan_to_num(d, nan=1e3) + 1e-3)
    gx = np.abs(np.diff(ld, axis=1, append=ld[:, -1:]))
    gy = np.abs(np.diff(ld, axis=0, append=ld[-1:, :]))
    edges = (np.maximum(gx, gy) > edge_rel) & (m > 0)
    cut = (m > 0) & ~cv2.dilate(edges.astype(np.uint8), np.ones((2, 2), np.uint8)).astype(bool)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cut.astype(np.uint8), connectivity=4)
    objs = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        objs.append((lab == i, (x, y, w, h)))
    return m > 0, objs


def yolo_box(box, W, H):
    x, y, w, h = box
    return (x + w / 2.0) / W, (y + h / 2.0) / H, w / W, h / H


def polygon(obj_mask, W, H, eps=1.5):
    cs, _ = cv2.findContours(obj_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    c2 = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
    if len(c2) < 3:                                   # very thin object: use its rectangle
        x, y, w, h = cv2.boundingRect(c)
        c2 = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
    c = c2
    return [(float(px) / W, float(py) / H) for px, py in c]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folders made with --save-frames (globs ok)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-range", type=float, default=30.0, help="m; farther pixels are not labelled")
    ap.add_argument("--min-height", type=float, default=0.7, help="m above take-off ground to count as obstacle")
    ap.add_argument("--min-area", type=float, default=0.003, help="smallest object, fraction of image area")
    ap.add_argument("--val-frac", type=float, default=0.2, help="last part of each run goes to validation")
    ap.add_argument("--fov", type=float, default=90.0)
    ap.add_argument("--preview-every", type=int, default=10)
    a = ap.parse_args()

    run_dirs = []
    for r in a.runs:
        run_dirs += sorted(glob.glob(r)) if any(ch in r for ch in "*?[") else [r]
    frames = []
    for r in run_dirs:
        f = load_frames(r)
        print("  %-28s %4d frames" % (r, len(f)))
        frames += [dict(x, split="val" if i >= int(len(f) * (1 - a.val_frac)) else "train") for i, x in enumerate(f)]
    if not frames:
        raise SystemExit("no saved frames found - fly with autonomous_slam.py (frames are saved by default)")

    out = a.out or os.path.join("datasets", "obstacles_" + time.strftime("%Y-%m-%d_%H-%M-%S"))
    for sub in ("det", "seg"):
        for s in ("train", "val"):
            os.makedirs(os.path.join(out, sub, "images", s), exist_ok=True)
            os.makedirs(os.path.join(out, sub, "labels", s), exist_ok=True)
    os.makedirs(os.path.join(out, "masks"), exist_ok=True)
    os.makedirs(os.path.join(out, "previews"), exist_ok=True)

    n_boxes, fracs, previews, empty = [], [], [], 0
    for i, fr in enumerate(frames):
        rgb = cv2.imread(fr["rgb"])
        depth = np.load(fr["depth"]).astype(np.float32)
        H, W = depth.shape
        if rgb.shape[:2] != (H, W):
            rgb = cv2.resize(rgb, (W, H))
        mask, height = obstacle_mask(depth, fr["R"], fr["p"], a.fov, max_range=a.max_range,
                                     min_height=a.min_height)
        mclean, objs = split_objects(mask, depth, a.min_area * H * W)
        name = "%s_%06d" % (fr["run"], fr["k"])
        s = fr["split"]
        for sub in ("det", "seg"):
            shutil.copyfile(fr["rgb"], os.path.join(out, sub, "images", s, name + ".png"))
        with open(os.path.join(out, "det", "labels", s, name + ".txt"), "w") as f:
            for _, box in objs:
                f.write("0 %.6f %.6f %.6f %.6f\n" % yolo_box(box, W, H))
        with open(os.path.join(out, "seg", "labels", s, name + ".txt"), "w") as f:
            for om, _ in objs:
                poly = polygon(om, W, H)
                if poly:
                    f.write("0 " + " ".join("%.5f %.5f" % pt for pt in poly) + "\n")
        cv2.imwrite(os.path.join(out, "masks", name + ".png"), (mclean * 255).astype(np.uint8))
        n_boxes.append(len(objs))
        fracs.append(float(mclean.mean()))
        empty += int(len(objs) == 0)
        if i % a.preview_every == 0:
            vis = rgb.copy()
            vis[mclean] = (0.5 * vis[mclean] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
            for _, (x, y, w, h) in objs:
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 1)
            cv2.putText(vis, "%s %d objs" % (name[-6:], len(objs)), (3, 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (255, 255, 255), 1)
            cv2.imwrite(os.path.join(out, "previews", name + ".jpg"), vis)
            previews.append(np.hstack([rgb, vis]))

    if previews:
        sel = previews[:: max(1, len(previews) // 12)][:12]
        rows = [np.hstack(sel[j:j + 3]) for j in range(0, len(sel) - len(sel) % 3 or len(sel), 3) if len(sel[j:j + 3]) == 3]
        if rows:
            cv2.imwrite(os.path.join(out, "previews", "preview_grid.jpg"), np.vstack(rows))

    for sub in ("det", "seg"):
        with open(os.path.join(out, sub, "data.yaml"), "w") as f:
            # no "path:" line -> YOLO uses this file's own folder, so the dataset works on
            # any machine (an absolute path broke it when labelled from another system)
            f.write("train: images/train\nval: images/val\nnames:\n  0: obstacle\n")
    n_tr = sum(1 for f in frames if f["split"] == "train")
    lines = ["Self-supervised obstacle labels (%s)" % time.strftime("%Y-%m-%d %H:%M"),
             "No human labels: obstacle = depth pixel < %.0f m away and > %.1f m above take-off ground,"
             % (a.max_range, a.min_height),
             "split where depth jumps; attitude/height from the drone's own IMU + barometer estimate.", "",
             "runs: %s" % ", ".join(os.path.basename(os.path.normpath(r)) for r in run_dirs),
             "frames: %d (train %d / val %d)" % (len(frames), n_tr, len(frames) - n_tr),
             "objects per frame: mean %.1f, max %d; frames with no object: %d"
             % (np.mean(n_boxes), max(n_boxes), empty),
             "obstacle pixels per frame: mean %.0f%%" % (100 * np.mean(fracs)), "",
             "Check previews/preview_grid.jpg before training: labels are geometric, see limits in autolabel.py.",
             "Train (on your PC or the Jetson, with ultralytics installed):",
             "  yolo detect train data=%s model=yolov8n.pt imgsz=256 epochs=50" % os.path.join(out, "det", "data.yaml"),
             "  yolo segment train data=%s model=yolov8n-seg.pt imgsz=256 epochs=50" % os.path.join(out, "seg", "data.yaml")]
    open(os.path.join(out, "autolabel_report.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("[+] saved to", out)


if __name__ == "__main__":
    main()
