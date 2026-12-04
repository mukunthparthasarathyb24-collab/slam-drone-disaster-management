"""
uav_fl.py - UAV-assisted weighted federated learning (simulation, v1).

Scenario (disaster zone, no working network infrastructure):
  * N ground IoT nodes with multi-sensor packages (temperature, smoke/CO,
    humidity, water level, vibration, sound) each learn to classify the local
    hazard: 0 normal, 1 fire, 2 flood, 3 structural collapse.
  * Nodes cannot reach a server. The drone is the mobile server: every round it
    flies a tour over the nodes, sends the current global model, each node in
    radio range trains a few epochs on its own data and uploads only the weights
    (raw data never leaves the node), the drone aggregates, and flies on.
  * WEIGHTED aggregation:  w_i  ~  n_i * q_i
        n_i = number of local training samples           (standard FedAvg part)
        q_i = data/label quality: the node's own held-out accuracy after local
              training, rescaled so chance level -> ~0 and perfect -> 1
              (nodes with noisy labels score lower and count less)
    compared with plain FedAvg (w_i ~ n_i), local-only training, and a
    centralised training on all data pooled (impossible in reality, and with
    faulty nodes it also pools their wrong labels, so it is not an upper bound).

IMPORTANT - what this is and is not:
  * The sensor data is SYNTHETIC (class-conditional Gaussians with per-node
    calibration offsets, label noise and location-dependent class mix). It shows
    the algorithm working; it is not a result about real sensors.
  * The radio is a simple path-loss + Shannon-rate model. Flight time is tour
    length / speed + upload hover time. No real networking yet.
  * Node positions are in the drone's SLAM map frame (x forward at take-off,
    y right), so the tour can be flown GPS-free by autonomous_slam.py --wp.

Usage (WSL, AirSim folder):
    python3 uav_fl.py                                  # 12 nodes, 30 rounds, 3 seeds
    python3 uav_fl.py --map runs/merged_all/merged_map.ply   # place nodes on mapped open ground
    python3 uav_fl.py --nodes 20 --rounds 50 --bad-frac 0.3
    python3 uav_fl.py --flight runs/<a run that flew the tour>  # use which nodes that
                                                     # real AirSim flight actually came in range of
Outputs in fl_runs/<time>/ : accuracy.png, tour.png, nodes.csv, rounds.csv,
    summary.txt, tour_wp.txt (the --wp string to fly the tour in AirSim).
"""
import argparse
import csv
import math
import os
import time

import numpy as np

CLASSES = ["normal", "fire", "flood", "collapse"]
FEATURES = ["temp_C", "smoke_ppm", "humidity_pct", "water_cm", "vibration_g", "sound_dB"]

# class-conditional means / std devs of the synthetic sensors (overlapping on purpose)
MEANS = np.array([
    #  temp  smoke  hum   water  vib   sound
    [30.0,  20.0, 60.0,   2.0, 0.02, 45.0],   # normal
    [44.0,  85.0, 38.0,   2.0, 0.03, 55.0],   # fire
    [27.0,  15.0, 92.0,  45.0, 0.04, 58.0],   # flood
    [31.0,  45.0, 58.0,   4.0, 0.35, 70.0],   # collapse (dust -> some smoke reading)
])
STDS = np.array([6.0, 25.0, 12.0, 15.0, 0.12, 9.0])


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def sample_sensors(rng, labels, calib=None):
    X = MEANS[labels] + rng.normal(0, 1, (len(labels), len(FEATURES))) * STDS
    if calib is not None:
        X = X + calib                                   # per-node sensor calibration error
    return X


class Normaliser:
    """Fixed, physically motivated scaling shared by every node (no data needed)."""
    mu = MEANS.mean(0)
    sd = STDS * 1.5

    @classmethod
    def __call__(cls, X):
        return (X - cls.mu) / cls.sd


NORM = Normaliser()


class IoTNode:
    def __init__(self, idx, pos, rng, hazard_zones, n_range=(60, 400), label_noise=0.0,
                 calib_scale=0.3, fault="random"):
        self.idx, self.pos = idx, np.asarray(pos, dtype=float)
        # location-dependent class mix: closer to a hazard zone -> more of that hazard
        logits = np.zeros(len(CLASSES))
        logits[0] = 1.0
        for cls, (zx, zy, zr) in hazard_zones.items():
            d = math.hypot(self.pos[0] - zx, self.pos[1] - zy)
            logits[cls] += 3.0 * math.exp(-(d / zr) ** 2)
        p = np.exp(logits) / np.exp(logits).sum()
        n = int(rng.integers(*n_range))
        y_true = rng.choice(len(CLASSES), size=n, p=p)
        calib = rng.normal(0, calib_scale, len(FEATURES)) * STDS
        X = NORM(sample_sensors(rng, y_true, calib))
        y = y_true.copy()
        flip = rng.random(n) < label_noise              # wrong labels (bad annotation / faulty node)
        if fault == "systematic":
            # consistent mistakes (e.g. faulty detector): fire<->normal, flood<->collapse
            y[flip] = np.array([1, 0, 3, 2])[y[flip]]
        else:
            y[flip] = rng.integers(0, len(CLASSES), flip.sum())
        n_val = max(10, n // 5)
        self.Xtr, self.ytr = X[n_val:], y[n_val:]
        self.Xval, self.yval = X[:n_val], y[:n_val]
        self.n = len(self.ytr)
        self.label_noise = label_noise
        self.class_mix = p


# ---------------------------------------------------------------------------
# tiny MLP in numpy (6 -> 16 -> 4), small enough for any IoT board / Jetson
# ---------------------------------------------------------------------------
def init_model(rng, d_in=len(FEATURES), d_h=16, d_out=len(CLASSES)):
    return {"W1": rng.normal(0, math.sqrt(2 / d_in), (d_in, d_h)), "b1": np.zeros(d_h),
            "W2": rng.normal(0, math.sqrt(2 / d_h), (d_h, d_out)), "b2": np.zeros(d_out)}


def forward(m, X):
    h = np.maximum(X @ m["W1"] + m["b1"], 0)
    z = h @ m["W2"] + m["b2"]
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return h, p / p.sum(1, keepdims=True)


def train_local(m, X, y, epochs, lr, rng, batch=32):
    m = {k: v.copy() for k, v in m.items()}
    n = len(y)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            b = order[s:s + batch]
            h, p = forward(m, X[b])
            g = p.copy()
            g[np.arange(len(b)), y[b]] -= 1
            g /= len(b)
            gW2, gb2 = h.T @ g, g.sum(0)
            gh = g @ m["W2"].T
            gh[h <= 0] = 0
            gW1, gb1 = X[b].T @ gh, gh.sum(0)
            m["W1"] -= lr * gW1
            m["b1"] -= lr * gb1
            m["W2"] -= lr * gW2
            m["b2"] -= lr * gb2
    return m


def accuracy(m, X, y):
    return float((forward(m, X)[1].argmax(1) == y).mean()) if len(y) else float("nan")


def n_params(m):
    return int(sum(v.size for v in m.values()))


def aggregate(updates, weights):
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    return {k: sum(wi * u[k] for wi, u in zip(w, updates)) for k in updates[0]}


# ---------------------------------------------------------------------------
# radio + flight
# ---------------------------------------------------------------------------
RADIO = dict(bw_hz=1e6, p_tx_dbm=0.0, noise_dbm=-95.0, pl_exp=3.0, pl_1m_db=40.0, min_snr_db=5.0)


def snr_db(d_m):
    """Log-distance path loss, no fading. Defaults: 1 mW IoT radio, exponent 3
    (cluttered ground level) -> usable (SNR >= 5 dB) out to roughly 45 m."""
    pl = RADIO["pl_1m_db"] + 10 * RADIO["pl_exp"] * math.log10(max(d_m, 1.0))
    return RADIO["p_tx_dbm"] - pl - RADIO["noise_dbm"]


def link_rate_bps(d_m):
    """Shannon rate; 0 when the link is below the minimum usable SNR."""
    s = snr_db(d_m)
    if s < RADIO["min_snr_db"]:
        return 0.0
    return RADIO["bw_hz"] * math.log2(1 + 10 ** (s / 10))


def usable_range_m():
    lo, hi = 1.0, 1e5
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if snr_db(mid) >= RADIO["min_snr_db"] else (lo, mid)
    return lo


def plan_tour(nodes_xy, start=(0.0, 0.0)):
    """Nearest-neighbour + 2-opt over node positions, start and end at take-off."""
    pts = [np.asarray(start, float)] + [np.asarray(p, float) for p in nodes_xy]
    n = len(pts)
    left, order = set(range(1, n)), [0]
    while left:
        last = pts[order[-1]]
        j = min(left, key=lambda k: np.linalg.norm(pts[k] - last))
        order.append(j)
        left.remove(j)
    order.append(0)

    def length(o):
        return sum(np.linalg.norm(pts[o[i]] - pts[o[i + 1]]) for i in range(len(o) - 1))
    improved = True
    while improved:
        improved = False
        for i in range(1, len(order) - 2):
            for j in range(i + 1, len(order) - 1):
                new = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                if length(new) < length(order) - 1e-6:
                    order, improved = new, True
    return [k - 1 for k in order[1:-1]], length(order)


# ---------------------------------------------------------------------------
# node placement
# ---------------------------------------------------------------------------
def open_ground_cells(map_ply, res=2.0, clear=4.0):
    """Cells of the drone's map that are open ground (max height < 1.5 m and no tall
    points within `clear` m). Returns xy in the x-forward / y-RIGHT frame."""
    from merge_runs import read_ply_with_t
    P, _ = read_ply_with_t(map_ply)
    P = P[:, [0, 1, 2]].copy()
    P[:, 1] = -P[:, 1]                                  # PLY y-left -> y-right
    ij = np.floor(P[:, :2] / res).astype(int)
    key = ij[:, 0] * 100000 + ij[:, 1]
    order = np.argsort(key)
    k, z = key[order], P[order, 2]
    u, start = np.unique(k, return_index=True)
    zmax = np.maximum.reduceat(z, start)
    cells = np.column_stack([u // 100000, u % 100000])
    cells[cells[:, 1] > 50000, 1] -= 100000
    cells[cells[:, 1] < -50000, 1] += 100000
    xy = (cells + 0.5) * res
    tall = xy[zmax > 1.5]
    low = xy[zmax < 1.5]
    if len(tall):
        from scipy.spatial import cKDTree
        d, _ = cKDTree(tall).query(low)
        low = low[d > clear]
    return low


def place_nodes(rng, n, map_ply=None, radius=35.0, min_sep=6.0):
    cand = None
    if map_ply:
        cand = open_ground_cells(map_ply)
        cand = cand[np.hypot(cand[:, 0], cand[:, 1]) > 5.0]
        if len(cand) < n:
            print("[!] only %d open-ground cells in the map; falling back to random positions" % len(cand))
            cand = None
    pos = []
    tries = 0
    while len(pos) < n and tries < 20000:
        tries += 1
        if cand is not None:
            p = cand[rng.integers(len(cand))]
        else:
            r, a = radius * math.sqrt(rng.random()), rng.random() * 2 * math.pi
            p = np.array([r * math.cos(a), r * math.sin(a)])
        if all(np.linalg.norm(p - q) >= min_sep for q in pos):
            pos.append(p)
    return np.array(pos), (cand is not None)


# ---------------------------------------------------------------------------
# one experiment
# ---------------------------------------------------------------------------
def run_experiment(args, seed, positions, reachable):
    rng = np.random.default_rng(seed)
    # hazard zones around the area (x, y, radius) - fixed per seed
    span = max(10.0, float(np.abs(positions).max()))
    zones = {1: (span * 0.6, span * 0.5, span * 0.5),
             2: (-span * 0.5, span * 0.6, span * 0.5),
             3: (span * 0.2, -span * 0.7, span * 0.5)}
    n_bad = int(round(args.bad_frac * len(positions)))
    bad = set(rng.choice(len(positions), n_bad, replace=False).tolist()) if n_bad else set()
    nodes = []
    for i, p in enumerate(positions):
        noise = rng.uniform(0.45, 0.7) if i in bad else rng.uniform(0.0, 0.08)
        nodes.append(IoTNode(i, p, rng, zones, label_noise=noise, calib_scale=args.calib, fault=args.fault))
    # global test set: clean labels, balanced, random calibration (new deployments)
    y_test = np.repeat(np.arange(len(CLASSES)), 500)
    X_test = NORM(sample_sensors(rng, y_test, rng.normal(0, args.calib, (len(y_test), len(FEATURES))) * STDS))
    # small trusted check set carried by the drone (e.g. from calibrated reference
    # sensors) - only used when --quality server
    y_srv = np.repeat(np.arange(len(CLASSES)), args.server_per_class)
    X_srv = NORM(sample_sensors(rng, y_srv, rng.normal(0, args.calib, (len(y_srv), len(FEATURES))) * STDS))

    m0 = init_model(rng)
    res = {}
    # centralised upper bound (all clean+noisy data pooled at one place)
    Xall = np.vstack([nd.Xtr for nd in nodes])
    yall = np.concatenate([nd.ytr for nd in nodes])
    mc = m0
    cent = []
    for r in range(args.rounds):
        mc = train_local(mc, Xall, yall, 1, args.lr, rng)
        cent.append(accuracy(mc, X_test, y_test))
    res["centralised (all data pooled)"] = cent
    # local-only: mean test accuracy of models trained only on each node's data
    loc = []
    ml = [m0 for _ in nodes]
    for r in range(args.rounds):
        ml = [train_local(m, nd.Xtr, nd.ytr, args.local_epochs, args.lr, rng) for m, nd in zip(ml, nodes)]
        loc.append(float(np.mean([accuracy(m, X_test, y_test) for m in ml])))
    res["local only (avg node)"] = loc

    weights_log = {}
    for scheme in ("FedAvg (n)", "weighted (n x quality)"):
        mg, accs = m0, []
        r_rng = np.random.default_rng(seed + 1000)
        for r in range(args.rounds):
            ups, ws, qs = [], [], []
            for i, nd in enumerate(nodes):
                if i not in reachable:
                    continue
                if r_rng.random() < args.drop:          # node asleep / link failed this round
                    continue
                mi = train_local(mg, nd.Xtr, nd.ytr, args.local_epochs, args.lr, r_rng)
                q_raw = accuracy(mi, X_srv, y_srv) if args.quality == "server" else accuracy(mi, nd.Xval, nd.yval)
                chance = 1.0 / len(CLASSES)
                q = min(1.0, max(0.02, (q_raw - chance) / (1 - chance)))
                ups.append(mi)
                qs.append(q)
                ws.append(nd.n * (q ** args.q_power if "quality" in scheme else 1.0))
                if "quality" in scheme and r == args.rounds - 1:
                    weights_log[i] = (nd.n, q)
            if ups:
                mg = aggregate(ups, ws)
            accs.append(accuracy(mg, X_test, y_test))
        res[scheme] = accs
    return res, nodes, bad, weights_log


def reachable_from_flight(run_dir, positions, alt_node=1.0, model_bits=32 * 200, min_s=2.0):
    """Which nodes did a REAL AirSim flight come close enough to, long enough to
    upload? Uses the simulator's true drone position (radio physics), not SLAM."""
    rows = list(csv.DictReader(open(os.path.join(run_dir, "trajectory.csv"))))
    t = np.array([float(r["t_s"]) for r in rows])
    P = np.array([[float(r["gt_x_fwd"]), float(r["gt_y_right"]), float(r["gt_alt"])] for r in rows])
    dt = np.diff(t, append=t[-1])
    out = {}
    for i, (x, y) in enumerate(positions):
        d = np.sqrt((P[:, 0] - x) ** 2 + (P[:, 1] - y) ** 2 + (P[:, 2] - alt_node) ** 2)
        rate = np.array([link_rate_bps(di) for di in d])
        bits = float((rate * dt).sum())
        in_range_s = float(dt[rate > 0].sum())
        out[i] = (in_range_s, bits)
    ok = {i for i, (s, b) in out.items() if s >= min_s and b >= 2 * model_bits}
    return ok, out


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nodes", type=int, default=12)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--bad-frac", type=float, default=0.25, help="fraction of nodes with very noisy labels")
    ap.add_argument("--calib", type=float, default=0.3, help="sensor calibration error (x feature std)")
    ap.add_argument("--drop", type=float, default=0.1, help="chance a node misses a round")
    ap.add_argument("--q-power", type=float, default=2.0, help="weight = n * quality^q_power")
    ap.add_argument("--fault", choices=["random", "systematic"], default="random",
                    help="noisy nodes: random wrong labels, or consistent mix-ups (fire<->normal, flood<->collapse)")
    ap.add_argument("--quality", choices=["local", "server"], default="local",
                    help="quality score from the node's own held-out data, or from a small trusted set on the drone")
    ap.add_argument("--server-per-class", type=int, default=25, help="trusted samples per class on the drone")
    ap.add_argument("--map", default=None, help="merged_map.ply / map.ply: place nodes on mapped open ground")
    ap.add_argument("--radius", type=float, default=35.0, help="node area radius if no map, m")
    ap.add_argument("--alt", type=float, default=12.0, help="tour altitude (for --wp output), m")
    ap.add_argument("--speed", type=float, default=2.0, help="drone cruise speed, m/s")
    ap.add_argument("--flight", default=None, help="run folder of an AirSim flight of the tour")
    ap.add_argument("--positions", default=None, help="CSV with node x_fwd,y_right (reuse a layout)")
    ap.add_argument("--tx-dbm", type=float, default=0.0, help="node radio power (0 dBm = 1 mW)")
    ap.add_argument("--pl-exp", type=float, default=3.0, help="path-loss exponent (2 free space, 3-4 cluttered)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    RADIO["p_tx_dbm"], RADIO["pl_exp"] = args.tx_dbm, args.pl_exp
    out = args.out or os.path.join("fl_runs", time.strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)
    if args.positions:
        positions = np.loadtxt(args.positions, delimiter=",", skiprows=1, usecols=(1, 2), ndmin=2)
        on_map = False
    else:
        positions, on_map = place_nodes(rng, args.nodes, args.map, args.radius)
    order, tour_len = plan_tour(positions)
    wp = ";".join("%.1f,%.1f,%.0f" % (positions[k][0], positions[k][1], args.alt) for k in order) + ";0,0,%.0f" % args.alt
    open(os.path.join(out, "tour_wp.txt"), "w").write(wp + "\n")

    reachable = set(range(len(positions)))
    flight_info = None
    if args.flight:
        reachable, flight_info = reachable_from_flight(args.flight, positions, model_bits=32 * n_params(init_model(rng)))
        print("[*] flight %s reached %d / %d nodes" % (args.flight, len(reachable), len(positions)))

    m_tmp = init_model(rng)
    model_bits = 32 * n_params(m_tmp)
    hover_s = []
    for p in positions:
        d = math.hypot(0.0, args.alt - 1.0)            # hovering above the node
        hover_s.append(2 * model_bits / link_rate_bps(d) + 1.0)   # down + up + 1 s margin
    round_time = tour_len / args.speed + sum(hover_s)

    print("[*] %d nodes (%s), tour %.0f m, ~%.0f s per round at %.1f m/s, model %d params (%.1f kbit)"
          % (len(positions), "on mapped open ground" if on_map else "random positions", tour_len,
             round_time, args.speed, n_params(m_tmp), model_bits / 1e3))

    all_res = []
    for s in range(args.seeds):
        res, nodes, bad, wlog = run_experiment(args, s, positions, reachable)
        all_res.append(res)
        if s == 0:
            nodes0, bad0, wlog0 = nodes, bad, wlog
        print("  seed %d: " % s + " | ".join("%s %.3f" % (k, v[-1]) for k, v in res.items()))

    keys = list(all_res[0].keys())
    mean = {k: np.mean([r[k] for r in all_res], axis=0) for k in keys}
    std = {k: np.std([r[k] for r in all_res], axis=0) for k in keys}

    with open(os.path.join(out, "rounds.csv"), "w") as f:
        f.write("round," + ",".join("%s_mean,%s_std" % (k, k) for k in keys) + "\n")
        for r in range(args.rounds):
            f.write("%d," % (r + 1) + ",".join("%.4f,%.4f" % (mean[k][r], std[k][r]) for k in keys) + "\n")
    with open(os.path.join(out, "nodes.csv"), "w") as f:
        f.write("node,x_fwd,y_right,n_train,label_noise,bad,quality_last_round,reached,tour_order\n")
        for nd in nodes0:
            q = wlog0.get(nd.idx, (nd.n, float("nan")))[1]
            f.write("%d,%.2f,%.2f,%d,%.2f,%d,%.3f,%d,%d\n" % (nd.idx, nd.pos[0], nd.pos[1], nd.n, nd.label_noise,
                                                             int(nd.idx in bad0), q, int(nd.idx in reachable),
                                                             order.index(nd.idx)))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    styles = {"centralised (all data pooled)": ("k", "--"), "local only (avg node)": ("tab:gray", ":"),
              "FedAvg (n)": ("tab:blue", "-"), "weighted (n x quality)": ("tab:red", "-")}
    x = np.arange(1, args.rounds + 1)
    for k in keys:
        c, ls = styles[k]
        ax.plot(x, mean[k], color=c, ls=ls, label=k)
        ax.fill_between(x, mean[k] - std[k], mean[k] + std[k], color=c, alpha=0.12)
    ax.set_xlabel("round (one drone tour)")
    ax.set_ylabel("test accuracy (clean labels)")
    ax.set_title("UAV FL, %d nodes (%d noisy, %s), quality: %s, %d seeds - SYNTHETIC"
                 % (len(positions), len(bad0), args.fault, args.quality, args.seeds), fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "accuracy.png"), dpi=130)

    fig, ax = plt.subplots(figsize=(7, 7))
    if args.map:
        try:
            from merge_runs import read_ply_with_t
            P, _ = read_ply_with_t(args.map)
            P = P[np.random.default_rng(1).choice(len(P), min(len(P), 150000), replace=False)]
            # plot as seen from above: x forward = up, y right = right
            sc = ax.scatter(-P[:, 1], P[:, 0], c=np.clip(P[:, 2], 0, 12), s=0.2, cmap="turbo")
            plt.colorbar(sc, ax=ax, label="map height (m)", fraction=0.04)
        except Exception as e:
            print("[!] map not drawn:", e)
    path = np.vstack([[0, 0]] + [positions[k] for k in order] + [[0, 0]])
    ax.plot(path[:, 1], path[:, 0], "k-", lw=1.2, label="drone tour (%.0f m)" % tour_len)
    for nd in nodes0:
        col = "tab:red" if nd.idx in bad0 else "tab:green"
        mk = "o" if nd.idx in reachable else "x"
        ax.plot(nd.pos[1], nd.pos[0], mk, color=col, ms=9, mec="k")
        ax.text(nd.pos[1] + 1, nd.pos[0] + 1, str(nd.idx), fontsize=8)
    ax.plot(0, 0, "w*", ms=16, mec="k", label="take-off")
    ax.plot([], [], "o", color="tab:green", mec="k", label="node, good labels")
    ax.plot([], [], "o", color="tab:red", mec="k", label="node, noisy labels")
    if args.flight:
        ax.plot([], [], "x", color="k", label="not reached by the flight")
    ax.set_xlabel("y right (m)")
    ax.set_ylabel("x forward (m)")
    ax.set_aspect("equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=8)
    ax.set_title("IoT nodes and drone tour (drone's SLAM map frame)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "tour.png"), dpi=130)

    q_good = [wlog0[i][1] for i in wlog0 if i not in bad0]
    q_bad = [wlog0[i][1] for i in wlog0 if i in bad0]
    lines = ["UAV-assisted weighted federated learning - simulation v1 (%s)" % time.strftime("%Y-%m-%d %H:%M"),
             "SYNTHETIC sensor data; simple radio model; not a result about real hardware.", "",
             "nodes: %d (%s); with very noisy labels: %d; reached by drone: %d"
             % (len(positions), "on mapped open ground" if on_map else "random positions", len(bad0), len(reachable)),
             "tour: %.0f m, ~%.0f s per round at %.1f m/s (hover incl.)" % (tour_len, round_time, args.speed),
             "radio: %.0f dBm, path-loss exponent %.1f, usable range ~%.0f m (SNR >= %.0f dB)"
             % (RADIO["p_tx_dbm"], RADIO["pl_exp"], usable_range_m(), RADIO["min_snr_db"]),
             "model: MLP %d-16-%d, %d params, %.1f kbit per transfer" % (len(FEATURES), len(CLASSES),
                                                                     n_params(m_tmp), model_bits / 1e3),
             "rounds: %d, local epochs: %d, node drop-out per round: %.0f%%, seeds: %d"
             % (args.rounds, args.local_epochs, 100 * args.drop, args.seeds),
             "label faults: %s; quality score from: %s%s" % (args.fault, args.quality,
                 " (%d trusted samples on the drone)" % (args.server_per_class * len(CLASSES)) if args.quality == "server" else ""), "",
             "final test accuracy (mean +- std over seeds):"]
    for k in keys:
        lines.append("  %-28s %.3f +- %.3f" % (k, mean[k][-1], std[k][-1]))
    for thr in (0.80, 0.85):
        hit = {k: next((r + 1 for r in range(args.rounds) if mean[k][r] >= thr), None)
               for k in ("FedAvg (n)", "weighted (n x quality)")}
        lines.append("rounds to reach %.0f%%: FedAvg %s, weighted %s" % (100 * thr, hit["FedAvg (n)"],
                                                                    hit["weighted (n x quality)"]))
    if q_good:
        lines.append("quality score (seed 0, last round): good nodes %.2f avg, noisy nodes %.2f avg"
                     % (np.mean(q_good), np.mean(q_bad) if q_bad else float("nan")))
    if flight_info:
        lines.append("")
        lines.append("flight %s: per node seconds in usable radio range:" % args.flight)
        lines += ["  node %d: %.1f s%s" % (i, s, "" if i in reachable else "  (not enough - excluded)")
                  for i, (s, b) in flight_info.items()]
    lines += ["", "Fly this tour GPS-free in AirSim:",
              '  python3 autonomous_slam.py --alt %.0f --wp "%s"' % (args.alt, wp),
              "then:  python3 uav_fl.py --positions %s/nodes.csv --flight runs/<that run>" % out]
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("[+] saved to", out)


if __name__ == "__main__":
    main()
