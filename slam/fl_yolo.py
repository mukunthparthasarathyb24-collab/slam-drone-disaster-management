"""
fl_yolo.py - UAV-assisted weighted federated learning of a YOLO obstacle detector,
on the drone's SELF-LABELLED images (autolabel.py - no human labels).

Clients = places that keep their own images and never share them:
    --clients runs   one client per flight / area (default; frames are named <run>_<k>)
    --clients K      split the frames into K contiguous blocks (one per area of a flight)
Each round the drone (server):
    sends the global YOLO weights -> every client fine-tunes them for --local-epochs
    on its own images -> uploads only the weights -> drone aggregates
        weight_i = n_i * q_i^p
        n_i = client's training images, q_i = client's own held-out mAP50 after local
        training (self-reported label/data quality; --scheme fedavg uses n_i only)
The global model is evaluated every round on the dataset's val split, which no
client trains on.

Needs:  pip install ultralytics   (PyTorch comes with it; a GPU helps a lot)
Usage:
    python3 fl_yolo.py datasets/obstacles_v1                 # weighted, clients = flights
    python3 fl_yolo.py datasets/obstacles_v1 --clients 4 --rounds 10 --scheme fedavg
    python3 fl_yolo.py datasets/obstacles_v1 --compare       # fedavg AND weighted, same start
    --init yolov8n.pt starts from COCO-pretrained weights (downloads once); default
    yolov8n.yaml starts from scratch (no download).
Outputs fl_yolo_runs/<time>/: global_<scheme>.pt (the federated model), rounds.csv,
    fl_yolo.png, summary.txt
Limits: labels are geometric (see autolabel.py); quality q_i is self-reported by
each client, so a client with consistently wrong labels on its own held-out data
would not be caught. Simulation data from AirSim, not real-world validation.
"""
import argparse
import csv
import glob
import os
import shutil
import time

import numpy as np


def list_frames(ds_det):
    imgs = sorted(glob.glob(os.path.join(ds_det, "images", "train", "*.png")))
    out = []
    for p in imgs:
        name = os.path.splitext(os.path.basename(p))[0]
        run, k = name.rsplit("_", 1)
        lab = os.path.join(ds_det, "labels", "train", name + ".txt")
        out.append((run, int(k), p, lab))
    return out


def make_clients(frames, mode):
    if mode == "runs":
        runs = sorted(set(f[0] for f in frames))
        return {r: [f for f in frames if f[0] == r] for r in runs}
    k = int(mode)
    frames = sorted(frames, key=lambda f: (f[0], f[1]))
    blocks = np.array_split(np.arange(len(frames)), k)
    return {"area%d" % i: [frames[j] for j in b] for i, b in enumerate(blocks) if len(b)}


def build_client_dataset(root, name, frames, val_frac=0.2):
    """Client folder: its own train + held-out val (last part of its frames)."""
    d = os.path.join(root, name)
    n_val = max(1, int(round(len(frames) * val_frac)))
    parts = {"train": frames[:-n_val], "val": frames[-n_val:]}
    for s, fs in parts.items():
        os.makedirs(os.path.join(d, "images", s), exist_ok=True)
        os.makedirs(os.path.join(d, "labels", s), exist_ok=True)
        for (_, _, img, lab) in fs:
            b = os.path.basename(img)
            shutil.copyfile(img, os.path.join(d, "images", s, b))
            shutil.copyfile(lab, os.path.join(d, "labels", s, os.path.splitext(b)[0] + ".txt"))
    yaml = os.path.join(d, "data.yaml")
    with open(yaml, "w") as f:
        f.write("train: images/train\nval: images/val\nnames:\n  0: obstacle\n")
    return yaml, len(parts["train"])


def average_state_dicts(sds, weights):
    import torch
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    out = {}
    for k in sds[0]:
        t0 = sds[0][k]
        if torch.is_floating_point(t0):
            out[k] = sum(float(wi) * sd[k].float() for wi, sd in zip(w, sds)).to(t0.dtype)
        else:
            out[k] = torch.stack([sd[k] for sd in sds]).max(0).values   # e.g. num_batches_tracked
    return out


def make_initial_global(init, work):
    """One shared 1-class starting model. Every client must start from IDENTICAL
    weights; otherwise each builds its own random 1-class head and averaging those
    is meaningless (that made the first version unstable)."""
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel
    path = os.path.join(work, "init_1class.pt")
    if os.path.exists(path):
        return path
    torch.manual_seed(0)
    src = YOLO(init)
    cfg = src.model.yaml if isinstance(getattr(src.model, "yaml", None), dict) else "yolov8n.yaml"
    cfg = dict(cfg)
    cfg["nc"] = 1
    m = DetectionModel(cfg, nc=1, verbose=False)
    if init.endswith(".pt"):
        m.load(src.model)                                  # copy every pretrained layer that fits
    m.names = {0: "obstacle"}
    m.args = getattr(src.model, "args", {}) or {}
    torch.save({"model": m, "train_args": {}, "epoch": -1, "optimizer": None}, path)
    return path


def run_fl(args, scheme, clients, global_yaml, work):
    from ultralytics import YOLO
    gpath = os.path.join(work, "global_%s.pt" % scheme)
    shutil.copyfile(make_initial_global(args.init, work), gpath)
    # local training must stay close to the global model: no warm-up restart, small constant lr
    # (ultralytics restarts warm-up + optimizer every call, which made rounds unstable)
    common = dict(imgsz=args.imgsz, batch=args.batch, workers=0, plots=False, verbose=False,
                  device=args.device, amp=args.device != "cpu", exist_ok=True, val=True,
                  optimizer="SGD", lr0=args.lr0, lrf=1.0, momentum=0.9, warmup_epochs=0,
                  close_mosaic=0)
    rows = []
    for r in range(1, args.rounds + 1):
        sds, ws, info = [], [], []
        for name, (yaml, n) in clients.items():
            if n == 0:
                continue
            m = YOLO(gpath)
            m.train(data=yaml, epochs=args.local_epochs, project=os.path.join(work, "clients"),
                    name="%s_%s_r%d" % (scheme, name, r), **common)
            local = YOLO(str(m.trainer.last))
            q_raw = float(local.val(data=yaml, imgsz=args.imgsz, batch=args.batch, plots=False,
                                    verbose=False, device=args.device).box.map50)
            q = max(0.02, q_raw)
            template = str(m.trainer.last)               # 1-class model structure for the global
            sds.append({k: v.detach().cpu() for k, v in local.model.state_dict().items()})
            ws.append(n * (q ** args.q_power if scheme == "weighted" else 1.0))
            info.append((name, n, q_raw))
        g = YOLO(template)
        g.model.load_state_dict(average_state_dicts(sds, ws))
        g.save(gpath)
        met = YOLO(gpath).val(data=global_yaml, imgsz=args.imgsz, batch=args.batch, plots=False,
                              verbose=False, device=args.device)
        rows.append(dict(round=r, map50=float(met.box.map50), map=float(met.box.map),
                         clients=";".join("%s:n=%d,q=%.2f,w=%.2f" % (nm, n, q, w / sum(ws))
                                          for (nm, n, q), w in zip(info, ws))))
        print("  [%s] round %d: global mAP50 %.3f  mAP50-95 %.3f   (%s)"
              % (scheme, r, rows[-1]["map50"], rows[-1]["map"], rows[-1]["clients"]))
    return rows, gpath


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="autolabel.py output folder (uses its det/ part)")
    ap.add_argument("--clients", default="runs", help="'runs' or a number of area blocks")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--scheme", choices=["weighted", "fedavg"], default="weighted")
    ap.add_argument("--compare", action="store_true", help="run fedavg and weighted")
    ap.add_argument("--q-power", type=float, default=1.0)
    ap.add_argument("--init", default="yolov8n.yaml", help="yolov8n.yaml (scratch) or yolov8n.pt (pretrained)")
    ap.add_argument("--lr0", type=float, default=0.005, help="client learning rate (constant, SGD)")
    ap.add_argument("--imgsz", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="cpu, 0 (first GPU), ... default: auto")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.device is None:
        try:
            import torch
            args.device = "0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            raise SystemExit("needs ultralytics: pip install ultralytics")

    det = os.path.join(args.dataset, "det")
    global_yaml = os.path.join(det, "data.yaml")
    frames = list_frames(det)
    if not frames:
        raise SystemExit("no training images in %s - run autolabel.py first" % det)
    groups = make_clients(frames, args.clients)
    if len(groups) < 2:
        print("[!] only one client (one flight). Use --clients 3 to split it into areas, or label more flights.")
    work = os.path.abspath(args.out or os.path.join("fl_yolo_runs", time.strftime("%Y-%m-%d_%H-%M-%S")))
    os.makedirs(work, exist_ok=True)
    clients = {name: build_client_dataset(os.path.join(work, "client_data"), name, fs)
               for name, fs in groups.items()}
    print("[*] %d clients: %s" % (len(clients), ", ".join("%s (%d train imgs)" % (k, v[1]) for k, v in clients.items())))
    print("[*] device %s, %d rounds x %d local epochs, init %s" % (args.device, args.rounds, args.local_epochs, args.init))

    schemes = ["fedavg", "weighted"] if args.compare else [args.scheme]
    results = {}
    for s in schemes:
        results[s], gpath = run_fl(args, s, clients, global_yaml, work)

    with open(os.path.join(work, "rounds.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["scheme", "round", "global_map50", "global_map50_95", "clients"])
        for s, rows in results.items():
            for r in rows:
                wr.writerow([s, r["round"], "%.4f" % r["map50"], "%.4f" % r["map"], r["clients"]])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        for s, rows in results.items():
            ax.plot([r["round"] for r in rows], [r["map50"] for r in rows], "o-", label=s)
        ax.set_xlabel("round (one drone tour)")
        ax.set_ylabel("global mAP50 on held-out frames")
        ax.set_title("Federated YOLO on self-labelled AirSim frames (%d clients)" % len(clients), fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(work, "fl_yolo.png"), dpi=130)
    except Exception as e:
        print("[!] plot skipped:", e)
    lines = ["Federated YOLO on self-labelled frames (%s)" % time.strftime("%Y-%m-%d %H:%M"),
             "dataset: %s; clients: %s" % (args.dataset, ", ".join("%s(%d)" % (k, v[1]) for k, v in clients.items())),
             "rounds %d x local epochs %d, init %s, imgsz %d, device %s"
             % (args.rounds, args.local_epochs, args.init, args.imgsz, args.device), ""]
    for s, rows in results.items():
        best = max(rows, key=lambda r: r["map50"])
        lines.append("%-8s final mAP50 %.3f (mAP50-95 %.3f), best %.3f at round %d"
                     % (s, rows[-1]["map50"], rows[-1]["map"], best["map50"], best["round"]))
    lines += ["", "Labels are self-supervised (geometry), so mAP measures agreement with the drone's",
              "own depth-based labels, not human ground truth. Simulation (AirSim) only.",
              "Federated model(s): " + ", ".join(os.path.join(work, "global_%s.pt" % s) for s in results)]
    open(os.path.join(work, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
