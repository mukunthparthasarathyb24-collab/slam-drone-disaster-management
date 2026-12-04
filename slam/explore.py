"""
explore.py - autonomous exploration for mapping.

1. OccupancyGrid2D : top-down log-odds grid of what is free / blocked / unknown at
                     flying height, built from the LiDAR scans (map frame, NED).
2. Explorer        : finds frontiers (known-free cells next to unknown ones) inside a
                     boundary, plans the shortest safe path to the best one on the
                     inflated grid (Dijkstra, scipy), and plans the way home.

Assumption used to mark free space: obstacles that matter (buildings, trees, poles)
stand on the ground. A LiDAR beam that reached the ground or a far wall therefore
passed over/through no such obstacle at flying height on its way.

numpy + scipy only; nothing here talks to AirSim.
"""
import math

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


class OccupancyGrid2D:
    L_FREE, L_OCC, L_MIN, L_MAX = -0.4, 0.85, -2.0, 3.5
    OCC_T, FREE_T = 0.7, -0.3          # one free observation is enough to call a cell free

    def __init__(self, radius=300.0, res=0.5, max_range=45.0):
        self.res = res
        self.n = int(2 * radius / res) + 1
        self.half = self.n // 2
        self.L = np.zeros((self.n, self.n), dtype=np.float32)
        self.max_range = max_range

    # rows = x (forward/north), cols = y (right/east)
    def to_ij(self, xy):
        ij = np.round(np.asarray(xy)[..., :2] / self.res).astype(np.int64) + self.half
        return ij

    def to_xy(self, ij):
        return (np.asarray(ij, dtype=np.float64) - self.half) * self.res

    def inside(self, ij):
        return (ij[..., 0] >= 0) & (ij[..., 0] < self.n) & (ij[..., 1] >= 0) & (ij[..., 1] < self.n)

    def update(self, origin, pts_world, flight_alt, obstacle_margin=1.5):
        """origin: drone position (NED). pts_world: Nx3 map-frame points of one scan.
        A hit counts as an obstacle if it is higher than (flight_alt - obstacle_margin)
        above the take-off ground; lower hits (ground, low walls) only clear the ray."""
        o = np.asarray(origin, dtype=np.float64)
        P = np.asarray(pts_world, dtype=np.float64)
        d = P[:, :2] - o[:2]
        r = np.hypot(d[:, 0], d[:, 1])
        keep = (r > 0.6) & (r < self.max_range)
        P, d, r = P[keep], d[keep], r[keep]
        if len(P) == 0:
            return
        height = -P[:, 2]
        obst = height > (flight_alt - obstacle_margin)

        # one ray per end cell
        end = self.to_ij(P[:, :2])
        key = end[:, 0] * self.n + end[:, 1]
        _, ui = np.unique(key, return_index=True)
        d, r, end, obst = d[ui], r[ui], end[ui], obst[ui]

        # free cells along each ray (stop one cell short of the end)
        step = self.res * 0.8
        K = int(self.max_range / step) + 1
        s = np.arange(K) * step
        valid = s[None, :] < (r[:, None] - self.res)
        u = d / np.maximum(r, 1e-9)[:, None]
        xs = o[0] + u[:, 0:1] * s[None, :]
        ys = o[1] + u[:, 1:2] * s[None, :]
        fi = np.round(xs[valid] / self.res).astype(np.int64) + self.half
        fj = np.round(ys[valid] / self.res).astype(np.int64) + self.half
        ok = (fi >= 0) & (fi < self.n) & (fj >= 0) & (fj < self.n)
        fk = np.unique(fi[ok] * self.n + fj[ok])
        Lf = self.L.reshape(-1)
        Lf[fk] = np.maximum(Lf[fk] + self.L_FREE, self.L_MIN)

        # free at end cells of non-obstacle hits, occupied at obstacle hits
        ein = self.inside(end)
        ek = end[:, 0] * self.n + end[:, 1]
        e_free = np.unique(ek[ein & ~obst])
        Lf[e_free] = np.maximum(Lf[e_free] + self.L_FREE, self.L_MIN)
        e_occ = np.unique(ek[ein & obst])
        Lf[e_occ] = np.minimum(Lf[e_occ] + self.L_OCC, self.L_MAX)

    def occupied(self):
        return self.L > self.OCC_T

    def free(self):
        return self.L < self.FREE_T

    def known_area_m2(self):
        return float(np.count_nonzero(self.occupied() | self.free())) * self.res * self.res

    def to_image(self):
        """uint8 image: 255 free, 0 occupied, 128 unknown (rows = x up the image)."""
        img = np.full(self.L.shape, 128, np.uint8)
        img[self.free()] = 255
        img[self.occupied()] = 0
        return np.flipud(img)                      # +x (forward) at the top


class ExploreParams:
    def __init__(self):
        self.radius = 150.0          # m from take-off: boundary of the exploration
        self.plan_res = 1.0          # m, planning grid
        self.inflate = 3.0           # m: preferred distance from known obstacles (soft cost)
        self.hard_clear = 1.0        # m: never plan closer than this to a known obstacle
        self.near_cost = 4.0         # extra cost factor right at hard_clear, fading to 0 at inflate
        self.unknown_cost = 1.5      # extra cost factor for planning through unknown cells
        self.min_frontier = 6        # cells (planning grid) per frontier cluster
        self.min_unknown_pocket = 40.0   # m^2: smaller unknown pockets (e.g. the shadow
                                         # behind a tree) are not worth flying to
        self.wp_spacing = 6.0        # m between path waypoints handed to the navigator
        self.turn_penalty = 4.0      # m-equivalent cost for frontiers behind the drone
        self.blacklist_r = 5.0       # m around a failed target
        self.min_target_dist = 4.0   # m: frontiers closer than this are handled by turning on the spot
        self.focus = None            # (x, y) map-frame point to explore toward first (e.g. campus centre)
        self.focus_weight = 0.7      # m of extra cost per m of distance from the focus point
        self.switch_margin = 8.0     # m: keep the current target unless another is this much better


class Explorer:
    def __init__(self, grid, params=None):
        self.g = grid
        self.prm = params or ExploreParams()
        self.blacklist = []
        self.last_info = {}
        self.current_target = None

    # ---- planning grid -------------------------------------------------
    def _coarse(self):
        f = int(round(self.prm.plan_res / self.g.res))
        n = (self.g.n // f) * f
        occ = self.g.occupied()[:n, :n].reshape(n // f, f, n // f, f).any(axis=(1, 3))
        fre = self.g.free()[:n, :n].reshape(n // f, f, n // f, f).any(axis=(1, 3)) & ~occ
        return occ, fre, f

    def _window(self, known, pts_ij, margin=15):
        """Sub-window covering the known area and the given cells (+ margin)."""
        rows = np.where(known.any(axis=1))[0]
        cols = np.where(known.any(axis=0))[0]
        pr = [p[0] for p in pts_ij]
        pc = [p[1] for p in pts_ij]
        if len(rows):
            pr += [rows.min(), rows.max()]
            pc += [cols.min(), cols.max()]
        n = known.shape[0]
        r0, r1 = max(0, min(pr) - margin), min(n - 1, max(pr) + margin)
        c0, c1 = max(0, min(pc) - margin), min(n - 1, max(pc) + margin)
        return r0, r1 + 1, c0, c1 + 1

    def _graph(self, trav, cost, res):
        """8-connected grid graph over traversable cells; `cost` = per-cell multiplier
        (unknown cells and cells near obstacles are more expensive to enter)."""
        H, W = trav.shape
        idx = np.arange(H * W).reshape(H, W)
        rows, cols, wts = [], [], []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
            # source cells (r, c) and their neighbours (r + dr, c + dc), both inside the window
            sa = (slice(max(0, -dr), H - max(0, dr)), slice(max(0, -dc), W - max(0, dc)))
            sb = (slice(max(0, dr), H - max(0, -dr)), slice(max(0, dc), W - max(0, -dc)))
            a, b = trav[sa], trav[sb]
            ia, ib, cb = idx[sa], idx[sb], cost[sb]
            m = a & b
            base = res * (math.sqrt(2) if dr and dc else 1.0)
            rows.append(ia[m])
            cols.append(ib[m])
            wts.append(base * cb[m])
        rows, cols, wts = np.concatenate(rows), np.concatenate(cols), np.concatenate(wts)
        return csr_matrix((wts, (rows, cols)), shape=(H * W, H * W))

    def _simplify(self, xy, alt):
        if xy is None or len(xy) == 0:
            return []
        step = max(1, int(round(self.prm.wp_spacing / self.prm.plan_res)))
        sel = list(range(step, len(xy), step))
        if not sel or sel[-1] != len(xy) - 1:
            sel.append(len(xy) - 1)
        return [(float(xy[i, 0]), float(xy[i, 1]), -alt) for i in sel]

    def _setup(self, p):
        occ, fre, f = self._coarse()
        d_occ = ndimage.distance_transform_edt(~occ) * self.prm.plan_res if occ.any() \
            else np.full(occ.shape, 1e9)
        occ_inf = d_occ < self.prm.hard_clear              # hard no-go
        self._d_occ = d_occ
        known = occ | fre
        n = occ.shape[0]
        half_c = (n - 1) / 2.0
        ii, jj = np.mgrid[0:n, 0:n]
        rr = np.hypot((ii - half_c) * self.prm.plan_res, (jj - half_c) * self.prm.plan_res)
        inside = rr <= self.prm.radius
        p_ij = (np.round(np.asarray(p[:2]) / self.prm.plan_res).astype(int) + int(half_c))
        p_ij = np.clip(p_ij, 0, n - 1)
        return occ, fre, occ_inf, known, inside, p_ij, f

    # ---- public ---------------------------------------------------------
    def plan_frontier(self, p, yaw, alt):
        """Path (list of map-frame waypoints) to the best reachable frontier, or None."""
        occ, fre, occ_inf, known, inside, p_ij, f = self._setup(p)
        r0, r1, c0, c1 = self._window(known, [p_ij])
        sl = (slice(r0, r1), slice(c0, c1))
        trav = (~occ_inf[sl]) & inside[sl]
        unknown = ~known[sl]
        H, W = trav.shape
        src = (p_ij[0] - r0) * W + (p_ij[1] - c0)
        trav[p_ij[0] - r0, p_ij[1] - c0] = True        # the drone's own cell
        G = self._graph(trav, self._cost(unknown, sl), self.prm.plan_res)
        dist, pred = dijkstra(G, directed=True, indices=src, return_predecessors=True)
        dist = dist.reshape(H, W)

        # frontier cells: known free, next to unknown (inside the boundary), reachable.
        # Small enclosed unknown pockets (shadows behind trees/poles) are ignored.
        unk_in = unknown & inside[sl]
        lab_u, nu = ndimage.label(unk_in)
        if nu:
            sizes = ndimage.sum(unk_in, lab_u, index=np.arange(1, nu + 1)) * self.prm.plan_res ** 2
            small = np.concatenate([[False], sizes < self.prm.min_unknown_pocket])
            unk_in = unk_in & ~small[lab_u]
        nb_unknown = np.zeros_like(unk_in)
        nb_unknown[1:, :] |= unk_in[:-1, :]
        nb_unknown[:-1, :] |= unk_in[1:, :]
        nb_unknown[:, 1:] |= unk_in[:, :-1]
        nb_unknown[:, :-1] |= unk_in[:, 1:]
        # targets keep the preferred distance from known obstacles
        front = fre[sl] & nb_unknown & trav & np.isfinite(dist) & (self._d_occ[sl] >= self.prm.inflate)
        lab, nlab = ndimage.label(front, structure=np.ones((3, 3)))
        best = None
        n_clusters = 0
        self.last_info = {"near": 0}
        for k in range(1, nlab + 1):
            cells = np.argwhere(lab == k)
            if len(cells) < self.prm.min_frontier:
                continue
            dk = dist[cells[:, 0], cells[:, 1]]
            c = cells[np.argmin(dk)]
            xy = (np.array([c[0] + r0, c[1] + c0]) - (occ.shape[0] - 1) / 2.0) * self.prm.plan_res
            if any(np.hypot(xy[0] - b[0], xy[1] - b[1]) < self.prm.blacklist_r for b in self.blacklist):
                continue
            if np.hypot(xy[0] - p[0], xy[1] - p[1]) < self.prm.min_target_dist:
                n_near = self.last_info.get("near", 0) + 1
                self.last_info["near"] = n_near
                continue
            n_clusters += 1
            bearing = math.atan2(xy[1] - p[1], xy[0] - p[0])
            turn = 0.5 * (1 - math.cos(bearing - yaw)) * self.prm.turn_penalty
            score = dk.min() + turn - 0.5 * math.sqrt(len(cells))
            if self.prm.focus is not None:
                score += self.prm.focus_weight * math.hypot(xy[0] - self.prm.focus[0], xy[1] - self.prm.focus[1])
            if self.current_target is not None and \
                    math.hypot(xy[0] - self.current_target[0], xy[1] - self.current_target[1]) < 4.0:
                score -= self.prm.switch_margin       # stick with the current target (no left/right dithering)
            if best is None or score < best[0]:
                best = (score, c, xy, len(cells))
        self.last_info["frontier_clusters"] = n_clusters
        if best is None:
            return None
        _, c, xy, size = best
        self.current_target = (float(xy[0]), float(xy[1]))
        path_xy = self._cells_to_xy(pred, src, int(c[0] * W + c[1]), W, r0, c0, occ.shape[0])
        self.last_info.update({"target": xy, "target_size": size, "path_len": float(dist[c[0], c[1]])})
        return self._simplify(path_xy, alt)

    def _cost(self, unknown, sl):
        d = self._d_occ[sl]
        near = np.clip((self.prm.inflate - d) / max(self.prm.inflate - self.prm.hard_clear, 1e-6), 0.0, 1.0)
        return 1.0 + self.prm.unknown_cost * unknown + self.prm.near_cost * near

    def _cells_to_xy(self, pred, src, dst, W, r0, c0, n):
        cells = []
        k = dst
        while k != src and k >= 0:
            cells.append(k)
            k = pred[k]
        cells.append(src)
        cells = np.array(cells[::-1])
        ij = np.stack([cells // W + r0, cells % W + c0], 1).astype(np.float64)
        return (ij - (n - 1) / 2.0) * self.prm.plan_res

    def plan_to(self, p, goal_xy, alt):
        """Path to a given point (e.g. home); falls back to a straight line."""
        occ, fre, occ_inf, known, inside, p_ij, f = self._setup(p)
        n = occ.shape[0]
        g_ij = np.clip(np.round(np.asarray(goal_xy) / self.prm.plan_res).astype(int) + (n - 1) // 2, 0, n - 1)
        r0, r1, c0, c1 = self._window(known, [p_ij, g_ij])
        sl = (slice(r0, r1), slice(c0, c1))
        trav = ~occ_inf[sl]
        H, W = trav.shape
        trav[p_ij[0] - r0, p_ij[1] - c0] = True
        trav[g_ij[0] - r0, g_ij[1] - c0] = True
        G = self._graph(trav, self._cost(~known[sl], sl), self.prm.plan_res)
        src = (p_ij[0] - r0) * W + (p_ij[1] - c0)
        dst = (g_ij[0] - r0) * W + (g_ij[1] - c0)
        dist, pred = dijkstra(G, directed=True, indices=src, return_predecessors=True)
        if not np.isfinite(dist[dst]):
            return [(float(goal_xy[0]), float(goal_xy[1]), -alt)]
        return self._simplify(self._cells_to_xy(pred, src, dst, W, r0, c0, n), alt)

    def add_blacklist(self, xy):
        self.blacklist.append((float(xy[0]), float(xy[1])))


class ExplorationMission:
    """Glue between the estimator, the occupancy grid, the frontier planner and the
    waypoint navigator. Call step() at ~10 Hz with the estimator's time."""

    def __init__(self, est, nav_params, alt=6.0, radius=150.0, time_budget=900.0,
                 replan_every=8.0, target_timeout=60.0, focus=None):
        from slam_core import WaypointNavigator
        self._Nav = WaypointNavigator
        self.est = est
        self.nav_params = nav_params
        self.alt = alt
        self.time_budget = time_budget
        self.replan_every = replan_every
        self.target_timeout = target_timeout
        self.grid = OccupancyGrid2D(radius=radius + 30.0, res=0.5)
        ep = ExploreParams()
        ep.radius = radius
        ep.focus = focus
        self.ex = Explorer(self.grid, ep)
        self.nav = WaypointNavigator([(0.0, 0.0, -alt)], nav_params)   # first: climb over take-off point
        self.mode = "climb"
        self.t0 = None
        self.last_plan_t = -1e9
        self.target = None
        self.target_t = None
        self._last_inserted_id = None
        self._map_version = 0
        self.coverage = []           # (t, known m^2)
        self._last_cov_t = -1e9
        self.n_plans = 0
        self.finished = False
        self.spin_until = None
        self.spun_here = None        # position of the last look-around
        # lost recovery: retrace the path flown with a good fix (known free space,
        # known structure) instead of hovering until the lost-timeout
        self.crumbs = []             # positions with a fresh LiDAR fix, every 1 m
        self.backtrack_after = nav_params.lost_after + 360.0 / nav_params.search_yaw_rate
        self.backtrack_speed = 1.0   # m/s
        self.backtrack_max = 40.0    # m of path to retrace at most
        self.n_backtracks = 0
        self._bt_active = False
        self._bt_left = 0.0
        self.v_cmd_world = None      # set while backtracking (for the estimator)

    def _update_grid(self):
        est = self.est
        if est.map_version != self._map_version:
            # loop closure moved the map: rebuild the grid from the corrected keyframes
            self._map_version = est.map_version
            self.grid.L[:] = 0.0
            for i in range(len(est.pg)):
                self.grid.update(est.pg.poses[i][:3], est.pg.world_scan(i), self.alt)
            self.last_plan_t = -1e9                 # replan on the new map
        li = est.last_inserted
        if li is not None and id(li) != self._last_inserted_id:
            self._last_inserted_id = id(li)
            self.grid.update(li[0], li[1], self.alt)

    def _backtrack(self, p, yaw):
        """Fly slowly back along the breadcrumb trail (body-frame velocity command).
        Returns None when there is nothing left to retrace (then: hover + search)."""
        if not self._bt_active:
            self._bt_active = True
            self.n_backtracks += 1
            self._bt_left = self.backtrack_max
            if self.target is not None:
                self.ex.add_blacklist(self.target)
        while self.crumbs and np.hypot(*(self.crumbs[-1] - p[:2])) < 1.0:
            self.crumbs.pop()
        if not self.crumbs or self._bt_left <= 0.0:
            return None
        d = self.crumbs[-1] - p[:2]
        dist = float(np.hypot(*d))
        v = d / max(dist, 1e-6) * min(self.backtrack_speed, dist)
        self._bt_left -= float(np.hypot(*v)) * 0.1          # called at ~10 Hz
        # keep the clearance safety layer: refuse to move toward a close obstacle
        c, s = math.cos(yaw), math.sin(yaw)
        vb = np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])
        obs = self.est.obstacle_pts
        if obs is not None and len(obs):
            lvl = obs[np.abs(obs[:, 2]) < 1.5]
            if len(lvl):
                hd = math.atan2(vb[1], vb[0])
                ang = np.arctan2(lvl[:, 1], lvl[:, 0])
                rng = np.hypot(lvl[:, 0], lvl[:, 1])
                ahead = np.abs((ang - hd + np.pi) % (2 * np.pi) - np.pi) < math.radians(30)
                if np.any(rng[ahead] < 2.5):
                    return (0.0, 0.0, 0.0, 0.0), "%s | lost: backtrack blocked" % self.mode
        self.v_cmd_world = np.array([v[0], v[1], 0.0])
        return (float(vb[0]), float(vb[1]), 0.0, 0.0), "%s | lost: backtracking (%d m trail)" % (
            self.mode, len(self.crumbs))

    def _set_path(self, wps):
        self.nav = self._Nav(wps, self.nav_params)

    def step(self, t, fix_age):
        if self.t0 is None:
            self.t0 = t
        self._update_grid()
        p, yaw = self.est.p, self.est.yaw
        if t - self._last_cov_t > 5.0:
            self._last_cov_t = t
            self.coverage.append((t - self.t0, self.grid.known_area_m2()))

        lost = fix_age > self.nav_params.lost_after
        self.v_cmd_world = None
        if fix_age < 0.3:
            if self._bt_active:
                # fix is back: avoid the region where we got lost
                self._bt_active = False
                if self.target is not None:
                    self.ex.add_blacklist(self.target)
                    self.ex.current_target = None
                self.last_plan_t = -1e9
            if not self.crumbs or np.hypot(*(p[:2] - self.crumbs[-1])) > 1.0:
                self.crumbs.append(p[:2].copy())
                self.crumbs = self.crumbs[-400:]
        if lost and fix_age > self.backtrack_after and self.mode != "climb":
            bt = self._backtrack(p, yaw)
            if bt is not None:
                return bt
        if self.mode == "climb" and self.nav.done:
            self.mode = "explore"
        if self.mode == "explore" and not lost:
            if t - self.t0 > self.time_budget:
                self.mode = "home"
                self._set_path(self.ex.plan_to(p, (0.0, 0.0), self.alt) + [(0.0, 0.0, -self.alt)])
            else:
                stuck = self.target is not None and t - self.target_t > self.target_timeout
                if stuck:
                    self.ex.add_blacklist(self.target)
                    self.ex.current_target = None
                if self.spin_until is not None:
                    if t < self.spin_until:
                        return (0.0, 0.0, 0.0, 40.0), "%s | look-around" % self.mode
                    self.spin_until = None
                    self.last_plan_t = -1e9
                if (self.nav.done or stuck or t - self.last_plan_t > self.replan_every) and \
                        t - self.last_plan_t > 1.0:
                    self.last_plan_t = t
                    wps = self.ex.plan_frontier(p, yaw, self.alt)
                    self.n_plans += 1
                    near = self.ex.last_info.get("near", 0)
                    if wps is None and near and (self.spun_here is None or
                                                 np.hypot(*(p[:2] - self.spun_here)) > 3.0):
                        # only frontiers right next to us (behind / beside): turn round once
                        self.spun_here = p[:2].copy()
                        self.spin_until = t + 9.0
                        return (0.0, 0.0, 0.0, 40.0), "%s | look-around" % self.mode
                    if wps is None:
                        self.mode = "home"
                        self.target = None
                        self._set_path(self.ex.plan_to(p, (0.0, 0.0), self.alt) + [(0.0, 0.0, -self.alt)])
                    else:
                        tgt = self.ex.last_info["target"]
                        if self.target is None or np.hypot(*(np.asarray(tgt) - self.target)) > 3.0:
                            self.target, self.target_t = np.asarray(tgt, dtype=float), t
                        self._set_path(wps)
        cmd, status = self.nav.command(p, yaw, self.est.obstacle_pts, fix_age)
        if self.mode == "home" and self.nav.done:
            self.finished = True
            status = "home"
        return cmd, "%s | %s" % (self.mode, status)
