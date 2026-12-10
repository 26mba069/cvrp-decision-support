"""
CVRP decision-support solver (group-implemented, no external routing/optimization code).

Contents
--------
* VRPLIB/TSPLIB parser for single-depot CVRP files with EDGE_WEIGHT_TYPE EUC_2D.
* Exact integer EUC_2D distance matrix: d_ij = floor(sqrt(dx^2 + dy^2) + 0.5).
* Multi-start construction: parallel Clarke-Wright savings (several lambda shape
  parameters) and polar sweep with cheapest feasible insertion.
* Local search (VND-style): intra-route 2-opt and Or-opt (chains of 1-3), inter-route
  relocate (1-0), swap (1-1) and 2-opt* (tail exchange, both orientations), all
  delta-evaluated and pruned with K-nearest-neighbour candidate lists.
* Iterated Local Search: radial / string ruin-and-recreate (Regret-2 insertion) and
  route-dissolution kicks, simulated-annealing style acceptance, best-solution tracking.
* Independent post-run feasibility auditor that recomputes everything from the raw
  parsed input data (it does not reuse the solver's distance matrix).

Only the Python standard library and NumPy are used here.
"""
from __future__ import annotations

import math
import random
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

DEFAULT_TIME_LIMIT = 30.0
DEFAULT_SEED = 42

# --------------------------------------------------------------------------------------
# Instance data and parser
# --------------------------------------------------------------------------------------


@dataclass
class CVRPInstance:
    """Parsed single-depot CVRP instance. Internal index 0 is always the depot."""

    name: str
    node_ids: list[int]  # original node IDs, index 0 = depot
    coords: np.ndarray  # shape (n, 2), float64
    demands: list[int]  # demand per internal index (depot demand = 0)
    capacity: int
    depot_id: int
    edge_weight_type: str = "EUC_2D"
    problem_type: str = "CVRP"
    dimension: int = 0
    comment: str = ""

    @property
    def n_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def n_customers(self) -> int:
        return len(self.node_ids) - 1

    @property
    def total_demand(self) -> int:
        return int(sum(self.demands[1:]))

    @property
    def min_vehicles(self) -> int:
        """Trivial lower bound on the number of vehicles: ceil(sum q / Q)."""
        return int(math.ceil(self.total_demand / self.capacity)) if self.capacity > 0 else 0


class VRPParseError(ValueError):
    pass


_SECTIONS = {"NODE_COORD_SECTION", "DEMAND_SECTION", "DEPOT_SECTION"}


def parse_vrp(source: str | bytes) -> CVRPInstance:
    """Parse the text (or bytes) of a VRPLIB CVRP file with EUC_2D coordinates."""
    if isinstance(source, bytes):
        source = source.decode("utf-8", errors="replace")
    header: dict[str, str] = {}
    coords: dict[int, tuple[float, float]] = {}
    coord_order: list[int] = []
    demands: dict[int, int] = {}
    depots: list[int] = []
    section: Optional[str] = None

    for raw in source.splitlines():
        line = raw.strip()
        if not line:
            continue
        upper = line.upper()
        if upper.startswith("EOF"):
            break
        if ":" in line:
            k, v = line.split(":", 1)
            key = k.strip().upper()
        else:
            key, v = upper.split()[0], ""
        if key in _SECTIONS:
            section = key
            continue
        if key.endswith("_SECTION"):
            raise VRPParseError(f"Unsupported section '{key}' (only EUC_2D coordinate instances are supported).")
        if ":" in line:  # header line "KEY : VALUE" (data lines never contain ':')
            header[key] = v.strip()
            section = None
            continue
        parts = line.split()
        try:
            if section == "NODE_COORD_SECTION":
                nid = int(parts[0])
                coords[nid] = (float(parts[1]), float(parts[2]))
                coord_order.append(nid)
            elif section == "DEMAND_SECTION":
                demands[int(parts[0])] = int(round(float(parts[1])))
            elif section == "DEPOT_SECTION":
                for p in parts:
                    val = int(p)
                    if val == -1:
                        section = None
                        break
                    depots.append(val)
            else:
                raise VRPParseError(f"Unexpected line outside any section: '{line[:60]}'")
        except (IndexError, ValueError) as exc:
            if isinstance(exc, VRPParseError):
                raise
            raise VRPParseError(f"Malformed line in {section}: '{line[:60]}'") from exc

    ptype = header.get("TYPE", "CVRP").upper()
    if ptype not in ("CVRP",):
        raise VRPParseError(f"Unsupported problem TYPE '{ptype}' (expected CVRP).")
    ewt = header.get("EDGE_WEIGHT_TYPE", "").upper()
    if ewt != "EUC_2D":
        raise VRPParseError(f"Unsupported EDGE_WEIGHT_TYPE '{ewt or 'missing'}' (expected EUC_2D).")
    if "CAPACITY" not in header:
        raise VRPParseError("CAPACITY is missing.")
    try:
        capacity = int(round(float(header["CAPACITY"])))
    except ValueError as exc:
        raise VRPParseError(f"Invalid CAPACITY '{header['CAPACITY']}'.") from exc
    if capacity <= 0:
        raise VRPParseError("CAPACITY must be positive.")
    if not coords:
        raise VRPParseError("NODE_COORD_SECTION is missing or empty.")
    dimension = int(header.get("DIMENSION", len(coords)))
    if dimension != len(coords):
        raise VRPParseError(f"DIMENSION ({dimension}) does not match number of coordinates ({len(coords)}).")
    if len(coord_order) != len(set(coord_order)):
        raise VRPParseError("Duplicate node IDs in NODE_COORD_SECTION.")
    missing = [nid for nid in coord_order if nid not in demands]
    if missing:
        raise VRPParseError(f"Missing demand for node(s) {missing[:10]}.")
    extra = [nid for nid in demands if nid not in coords]
    if extra:
        raise VRPParseError(f"Demand given for unknown node(s) {extra[:10]}.")
    if not depots:
        depots = [coord_order[0]]  # VRPLIB default when no depot section given
    if len(depots) != 1:
        raise VRPParseError(f"Exactly one depot is required (found {len(depots)}).")
    depot = depots[0]
    if depot not in coords:
        raise VRPParseError(f"Depot node {depot} has no coordinates.")
    if any(d < 0 for d in demands.values()):
        raise VRPParseError("Negative demands are not allowed.")

    ids = [depot] + [nid for nid in coord_order if nid != depot]
    xy = np.array([coords[nid] for nid in ids], dtype=np.float64)
    dem = [0] + [demands[nid] for nid in ids[1:]]
    too_big = [ids[i] for i in range(1, len(ids)) if dem[i] > capacity]
    if too_big:
        raise VRPParseError(f"Customer(s) {too_big[:10]} have demand above vehicle capacity {capacity}.")
    return CVRPInstance(
        name=header.get("NAME", "unnamed"),
        node_ids=ids,
        coords=xy,
        demands=dem,
        capacity=capacity,
        depot_id=depot,
        edge_weight_type=ewt,
        problem_type=ptype,
        dimension=dimension,
        comment=header.get("COMMENT", ""),
    )


def parse_vrp_file(path: str | Path) -> CVRPInstance:
    return parse_vrp(Path(path).read_bytes())


def scenario_instance(inst: CVRPInstance, capacity_pct: float = 0.0, demand_pct: float = 0.0) -> CVRPInstance:
    """Return a *new* instance for a what-if scenario (the benchmark instance is untouched).

    capacity_pct / demand_pct are percentage changes (e.g. -20 means 20 % lower).
    Capacity is rounded down, scaled demands are rounded up (conservative, stays integer).
    """
    cap = int(math.floor(inst.capacity * (1.0 + capacity_pct / 100.0) + 1e-9))
    factor = 1.0 + demand_pct / 100.0
    dem = [0] + [int(math.ceil(d * factor - 1e-9)) for d in inst.demands[1:]]
    return CVRPInstance(
        name=f"{inst.name} [scenario cap{capacity_pct:+.0f}% dem{demand_pct:+.0f}%]",
        node_ids=list(inst.node_ids),
        coords=inst.coords.copy(),
        demands=dem,
        capacity=max(cap, 1),
        depot_id=inst.depot_id,
        edge_weight_type=inst.edge_weight_type,
        problem_type=inst.problem_type,
        dimension=inst.dimension,
        comment=inst.comment,
    )


# --------------------------------------------------------------------------------------
# Distances
# --------------------------------------------------------------------------------------


def build_distance_matrix(coords: np.ndarray) -> np.ndarray:
    """Vectorised EUC_2D matrix: floor(sqrt(dx^2+dy^2) + 0.5) per edge, int64, zero diagonal."""
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.floor(np.sqrt((diff * diff).sum(axis=2)) + 0.5).astype(np.int64)
    np.fill_diagonal(dist, 0)
    return dist


def euc2d(a: tuple[float, float], b: tuple[float, float]) -> int:
    """Scalar EUC_2D edge distance (used by the independent auditor)."""
    return int(math.floor(math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) + 0.5))


# --------------------------------------------------------------------------------------
# Configuration and result
# --------------------------------------------------------------------------------------


@dataclass
class SolverConfig:
    time_limit: float = DEFAULT_TIME_LIMIT  # total optimisation wall-clock budget (s)
    seed: int = DEFAULT_SEED
    safety_margin: float = 0.25  # search stops at time_limit - safety_margin
    n_neighbors: int = 30  # K of the candidate lists
    cw_lambdas: tuple = (0.7, 0.85, 1.0, 1.15, 1.3)
    ruin_min: int = 8
    ruin_max: int = 26
    max_string_len: int = 10
    dissolve_prob: float = 0.08
    sa_t0: float = 0.5  # start temperature, as fraction of mean nearest-neighbour distance
    sa_tf: float = 0.01  # final temperature, same unit
    # --- optional what-if constraints (None / 0 = benchmark, unconstrained) ---
    max_vehicles: Optional[int] = None
    max_route_distance: Optional[int] = None
    vehicle_cost_weight: float = 0.0  # added to objective per vehicle (distance units)

    def is_benchmark(self) -> bool:
        return (
            self.max_vehicles is None
            and not self.max_route_distance
            and self.vehicle_cost_weight == 0.0
            and abs(self.time_limit - DEFAULT_TIME_LIMIT) < 1e-9
            and self.seed == DEFAULT_SEED
        )


@dataclass
class SolveResult:
    instance_name: str
    mode: str  # "benchmark" or "scenario"
    routes: list[list[int]]  # original node IDs, customers only (depot implicit at both ends)
    total_distance: int
    vehicles_used: int
    elapsed_sec: float  # actual optimisation wall-clock time (monotonic)
    best_found_sec: float  # elapsed time when the returned solution was found
    feasible: bool  # verdict of the independent auditor
    validation: dict
    history: list[dict]  # anytime convergence log of new best solutions
    iterations: int
    capacity: int
    total_demand: int
    lower_bound_vehicles: int
    route_details: list[dict]
    construction: list[dict]
    config: dict
    depot_id: int
    timed_out_initial_ls: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    def to_sol_text(self) -> str:
        """CVRPLIB-style .sol text (routes list customer node IDs as in the input file)."""
        lines = [f"Route #{k}: " + " ".join(str(c) for c in rt) for k, rt in enumerate(self.routes, 1)]
        lines.append(f"Cost {self.total_distance}")
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# Search state
# --------------------------------------------------------------------------------------


class _State:
    """Routes + auxiliary arrays (positions, loads, costs, prefix loads/distances)."""

    __slots__ = ("n", "D", "q", "routes", "route_of", "pos", "load", "cost", "cl", "cd")

    def __init__(self, n, D, q, routes):
        self.n = n
        self.D = D
        self.q = q
        self.routes = [list(r) for r in routes if r]
        self.route_of = [-1] * n
        self.pos = [0] * n
        R = len(self.routes)
        self.load = [0] * R
        self.cost = [0] * R
        self.cl = [None] * R
        self.cd = [None] * R
        for r in range(R):
            self.refresh(r)

    def refresh(self, r):
        D = self.D
        q = self.q
        rt = self.routes[r]
        route_of = self.route_of
        pos = self.pos
        prev = 0
        acc = 0
        ld = 0
        cls = []
        cds = []
        for k, c in enumerate(rt):
            route_of[c] = r
            pos[c] = k
            acc += D[prev][c]
            ld += q[c]
            cls.append(ld)
            cds.append(acc)
            prev = c
        acc += D[prev][0]
        self.cost[r] = acc if rt else 0
        self.load[r] = ld
        self.cl[r] = cls
        self.cd[r] = cds

    def add_route(self, rt):
        self.routes.append(rt)
        self.load.append(0)
        self.cost.append(0)
        self.cl.append(None)
        self.cd.append(None)
        r = len(self.routes) - 1
        self.refresh(r)
        return r

    def copy(self):
        return _State(self.n, self.D, self.q, self.routes)

    def total(self):
        return sum(self.cost)

    def n_routes(self):
        return sum(1 for r in self.routes if r)


# --------------------------------------------------------------------------------------
# Intra-route improvement (2-opt + Or-opt), pure function on a route list
# --------------------------------------------------------------------------------------


def _intra_opt(rt, D):
    m0 = len(rt)
    if m0 < 3:
        return rt
    p = [0] + rt + [0]
    m = len(p)
    while True:
        improved = False
        # ---- 2-opt (first improvement) ----
        for i in range(m - 3):
            a = p[i]
            b = p[i + 1]
            Da = D[a]
            Db = D[b]
            dab = Da[b]
            j = i + 2
            while j < m - 1:
                c = p[j]
                e = p[j + 1]
                if Da[c] + Db[e] - dab - D[c][e] < 0:
                    p[i + 1 : j + 1] = p[i + 1 : j + 1][::-1]
                    improved = True
                    b = p[i + 1]
                    Db = D[b]
                    dab = Da[b]
                j += 1
        # ---- Or-opt: move chains of 1..3 customers (both orientations) ----
        for L in (1, 2, 3):
            i = 1
            while i + L <= m - 1:
                s0 = p[i]
                sL = p[i + L - 1]
                prv = p[i - 1]
                nxt = p[i + L]
                gain = D[prv][s0] + D[sL][nxt] - D[prv][nxt]
                moved = False
                if gain > 0:
                    best = 0
                    bj = -1
                    brev = False
                    Ds0 = D[s0]
                    DsL = D[sL]
                    for j in range(m - 1):
                        if i - 1 <= j <= i + L - 1:
                            continue
                        x = p[j]
                        y = p[j + 1]
                        dxy = D[x][y]
                        g1 = gain - (Ds0[x] + DsL[y] - dxy)
                        if g1 > best:
                            best, bj, brev = g1, j, False
                        if L > 1:
                            g2 = gain - (DsL[x] + Ds0[y] - dxy)
                            if g2 > best:
                                best, bj, brev = g2, j, True
                    if bj >= 0:
                        seg = p[i : i + L]
                        if brev:
                            seg.reverse()
                        del p[i : i + L]
                        ins = bj + 1 if bj < i else bj + 1 - L
                        p[ins:ins] = seg
                        improved = True
                        moved = True
                if not moved:
                    i += 1
        if not improved:
            break
    return p[1:-1]


def _route_cost(rt, D):
    if not rt:
        return 0
    c = D[0][rt[0]] + D[rt[-1]][0]
    for a, b in zip(rt, rt[1:]):
        c += D[a][b]
    return c


# --------------------------------------------------------------------------------------
# Construction heuristics
# --------------------------------------------------------------------------------------


def _clarke_wright(n, D, q, Q, knn, lam, dist_cap):
    route_id = list(range(n))
    routes = {c: [c] for c in range(1, n)}
    load = {c: q[c] for c in range(1, n)}
    cost = {c: 2 * D[0][c] for c in range(1, n)}
    pairs = set()
    for i in range(1, n):
        for j in knn[i]:
            pairs.add((i, j) if i < j else (j, i))
    D0 = D[0]
    savings = sorted(((D0[a] + D0[b] - lam * D[a][b], a, b) for a, b in pairs), reverse=True)
    for s, a, b in savings:
        if s <= 0:
            break
        ra = route_id[a]
        rb = route_id[b]
        if ra == rb or load[ra] + load[rb] > Q:
            continue
        A = routes[ra]
        B = routes[rb]
        if A[-1] == a:
            pass
        elif A[0] == a:
            A.reverse()
        else:
            continue
        if B[0] == b:
            pass
        elif B[-1] == b:
            B.reverse()
        else:
            continue
        newcost = cost[ra] + cost[rb] - D[a][0] - D[0][b] + D[a][b]
        if dist_cap and newcost > dist_cap:
            continue
        A.extend(B)
        for c in B:
            route_id[c] = ra
        load[ra] += load[rb]
        cost[ra] = newcost
        del routes[rb], load[rb], cost[rb]
    return list(routes.values())


def _sweep(coords, D, q, Q, offset, dist_cap):
    n = len(q)
    ang = np.arctan2(coords[1:, 1] - coords[0, 1], coords[1:, 0] - coords[0, 0])
    order = (np.argsort((ang - offset) % (2 * math.pi), kind="stable") + 1).tolist()
    routes = []
    cur: list[int] = []
    ld = 0
    cst = 0
    for c in order:
        placed = False
        if cur and ld + q[c] <= Q:
            best = None
            bp = 0
            prev = 0
            for k in range(len(cur) + 1):
                nxt = cur[k] if k < len(cur) else 0
                d = D[prev][c] + D[c][nxt] - D[prev][nxt]
                if best is None or d < best:
                    best, bp = d, k
                prev = nxt
            if not dist_cap or cst + best <= dist_cap:
                cur.insert(bp, c)
                ld += q[c]
                cst += best
                placed = True
        if not placed:
            if cur:
                routes.append(cur)
            cur = [c]
            ld = q[c]
            cst = 2 * D[0][c]
    if cur:
        routes.append(cur)
    assert sum(len(r) for r in routes) == n - 1
    return routes


# --------------------------------------------------------------------------------------
# Search engine
# --------------------------------------------------------------------------------------


class _Engine:
    def __init__(self, inst: CVRPInstance, cfg: SolverConfig, t0: float, progress_cb=None):
        self.inst = inst
        self.cfg = cfg
        self.t0 = t0
        self.deadline = t0 + max(0.2, cfg.time_limit - cfg.safety_margin)
        self.rng = random.Random(cfg.seed)
        self.progress_cb = progress_cb
        # ---- preprocessing inside the timer ----
        Dnp = build_distance_matrix(inst.coords)
        self.n = n = inst.n_nodes
        self.D = Dnp.tolist()
        self.q = list(inst.demands)
        self.Q = inst.capacity
        K = max(1, min(cfg.n_neighbors, n - 2))
        cust = Dnp[1:, 1:].astype(np.float64)
        np.fill_diagonal(cust, np.inf)
        order = np.argsort(cust, axis=1, kind="stable")[:, :K] + 1
        self.knn = [[]] + order.tolist()
        nn = [self.D[c][self.knn[c][0]] for c in range(1, n)] if n > 2 else [1]
        self.mean_nn = max(1.0, float(np.mean(nn)))
        self.cap = int(cfg.max_route_distance) if cfg.max_route_distance else 0
        self.fleet = int(cfg.max_vehicles) if cfg.max_vehicles else 0
        self.w = float(cfg.vehicle_cost_weight)
        self.history: list[dict] = []
        self.best_found_sec = 0.0
        self.timed_out_ls = False
        self.iterations = 0

    # ------------------------------------------------------------------ helpers
    def elapsed(self):
        return time.monotonic() - self.t0

    def violation(self, st: _State):
        v = 0
        if self.fleet:
            v += max(0, st.n_routes() - self.fleet)
        if self.cap:
            v += sum(1 for r, rt in enumerate(st.routes) if rt and st.cost[r] > self.cap)
        return v

    def objective(self, st: _State):
        return st.total() + self.w * st.n_routes()

    def key(self, st: _State):
        return (self.violation(st), self.objective(st))

    # ------------------------------------------------------------------ local search
    def intra_all(self, st: _State, rs):
        D = self.D
        for r in rs:
            if len(st.routes[r]) >= 3:
                st.routes[r] = _intra_opt(st.routes[r], D)
                st.refresh(r)

    def local_search(self, st: _State, active):
        D = self.D
        q = self.q
        Q = self.Q
        knn = self.knn
        cap = self.cap
        w = self.w
        routes = st.routes
        route_of = st.route_of
        pos = st.pos
        load = st.load
        cost = st.cost
        cl = st.cl
        cd = st.cd
        deadline = self.deadline
        mono = time.monotonic
        n = self.n

        inq = bytearray(n)
        queue = deque()
        for u in active:
            if u > 0 and not inq[u]:
                inq[u] = 1
                queue.append(u)
        counter = 0
        while queue:
            counter += 1
            if (counter & 15) == 0 and mono() > deadline:
                self.timed_out_ls = True
                return False
            u = queue.popleft()
            inq[u] = 0
            r1 = route_of[u]
            if r1 < 0:
                continue
            rt1 = routes[r1]
            m1 = len(rt1)
            i = pos[u]
            pu = rt1[i - 1] if i > 0 else 0
            nu = rt1[i + 1] if i + 1 < m1 else 0
            Du = D[u]
            rem_gain = D[pu][u] + Du[nu] - D[pu][nu]
            qu = q[u]
            load1 = load[r1]
            cl1 = cl[r1]
            pre1 = cl1[i]
            pre1b = cl1[i - 1] if i > 0 else 0
            veh1 = w if m1 == 1 else 0.0
            best = -1e-7
            move = None
            for v in knn[u]:
                r2 = route_of[v]
                if r2 == r1 or r2 < 0:
                    continue
                rt2 = routes[r2]
                m2 = len(rt2)
                j = pos[v]
                pv = rt2[j - 1] if j > 0 else 0
                nv = rt2[j + 1] if j + 1 < m2 else 0
                Dv = D[v]
                load2 = load[r2]
                # ---- relocate u next to v ----
                if load2 + qu <= Q:
                    ins = Du[v] + Du[nv] - Dv[nv]
                    delta = ins - rem_gain - veh1
                    if delta < best and (not cap or cost[r2] + ins <= cap):
                        best, move = delta, (0, u, r1, r2, j + 1)
                    ins = D[pv][u] + Du[v] - D[pv][v]
                    delta = ins - rem_gain - veh1
                    if delta < best and (not cap or cost[r2] + ins <= cap):
                        best, move = delta, (0, u, r1, r2, j)
                # ---- swap u and v ----
                qv = q[v]
                if load1 - qu + qv <= Q and load2 - qv + qu <= Q:
                    d1 = D[pu][v] + Dv[nu] - D[pu][u] - Du[nu]
                    d2 = D[pv][u] + Du[nv] - D[pv][v] - Dv[nv]
                    delta = d1 + d2
                    if delta < best and (not cap or (cost[r1] + d1 <= cap and cost[r2] + d2 <= cap)):
                        best, move = delta, (1, u, r1, r2, v)
                cl2 = cl[r2]
                cd2 = cd[r2]
                cd1 = cd[r1]
                # ---- 2-opt* type A: rt1[:i+1] + rt2[j:]  |  rt2[:j] + rt1[i+1:] ----
                pre2b = cl2[j - 1] if j > 0 else 0
                la = pre1 + load2 - pre2b
                lb = pre2b + load1 - pre1
                if la <= Q and lb <= Q:
                    delta = Du[v] + D[pv][nu] - Du[nu] - D[pv][v]
                    if j == 0 and i == m1 - 1:
                        delta -= w
                    if delta < best:
                        ok = True
                        if cap:
                            ca = cd1[i] + Du[v] + (cost[r2] - cd2[j])
                            cb = (cd2[j - 1] if j > 0 else 0) + D[pv][nu] + ((cost[r1] - cd1[i + 1]) if i + 1 < m1 else 0)
                            ok = ca <= cap and cb <= cap
                        if ok:
                            best, move = delta, (2, u, r1, r2, i, j)
                # ---- 2-opt* type A mirrored: rt2[:j+1] + rt1[i:]  |  rt1[:i] + rt2[j+1:] ----
                pre2 = cl2[j]
                la = pre2 + load1 - pre1b
                lb = pre1b + load2 - pre2
                if la <= Q and lb <= Q:
                    delta = Dv[u] + D[pu][nv] - Dv[nv] - D[pu][u]
                    if i == 0 and j == m2 - 1:
                        delta -= w
                    if delta < best:
                        ok = True
                        if cap:
                            ca = cd2[j] + Dv[u] + (cost[r1] - cd1[i])
                            cb = (cd1[i - 1] if i > 0 else 0) + D[pu][nv] + ((cost[r2] - cd2[j + 1]) if j + 1 < m2 else 0)
                            ok = ca <= cap and cb <= cap
                        if ok:
                            best, move = delta, (3, u, r1, r2, i, j)
                # ---- 2-opt* type B: rt1[:i+1] + rev(rt2[:j+1])  |  rev(rt1[i+1:]) + rt2[j+1:] ----
                la = pre1 + pre2
                lb = load1 + load2 - la
                if la <= Q and lb <= Q:
                    delta = Du[v] + D[nu][nv] - Du[nu] - Dv[nv]
                    if i == m1 - 1 and j == m2 - 1:
                        delta -= w
                    if delta < best:
                        ok = True
                        if cap:
                            ca = cd1[i] + Du[v] + cd2[j]
                            cb = ((cost[r1] - cd1[i + 1]) if i + 1 < m1 else 0) + D[nu][nv] + ((cost[r2] - cd2[j + 1]) if j + 1 < m2 else 0)
                            ok = ca <= cap and cb <= cap
                        if ok:
                            best, move = delta, (4, u, r1, r2, i, j)
                # ---- 2-opt* type C: rt1[:i] + rev(rt2[:j])  |  rev(rt1[i:]) + rt2[j:] ----
                la = pre1b + pre2b
                lb = load1 + load2 - la
                if la <= Q and lb <= Q:
                    delta = Du[v] + D[pu][pv] - D[pu][u] - D[pv][v]
                    if i == 0 and j == 0:
                        delta -= w
                    if delta < best:
                        ok = True
                        if cap:
                            ca = (cd1[i - 1] if i > 0 else 0) + D[pu][pv] + (cd2[j - 1] if j > 0 else 0)
                            # tail costs from u (resp. v) to depot along the route
                            t1 = cost[r1] - cd1[i]
                            t2 = cost[r2] - cd2[j]
                            cb = t1 + Du[v] + t2
                            ok = ca <= cap and cb <= cap
                        if ok:
                            best, move = delta, (5, u, r1, r2, i, j)
            if move is None:
                continue
            # ---------------- apply the best move found for u ----------------
            kind = move[0]
            r1 = move[2]
            r2 = move[3]
            A = routes[r1]
            B = routes[r2]
            if kind == 0:
                A.remove(u)
                B.insert(move[4], u)
                na, nb = A, B
            elif kind == 1:
                v = move[4]
                ia = pos[u]
                ib = pos[v]
                A[ia] = v
                B[ib] = u
                na, nb = A, B
            else:
                i, j = move[4], move[5]
                if kind == 2:
                    na, nb = A[: i + 1] + B[j:], B[:j] + A[i + 1 :]
                elif kind == 3:
                    na, nb = B[: j + 1] + A[i:], A[:i] + B[j + 1 :]
                elif kind == 4:
                    na, nb = A[: i + 1] + B[: j + 1][::-1], A[i + 1 :][::-1] + B[j + 1 :]
                else:
                    na, nb = A[:i] + B[:j][::-1], A[i:][::-1] + B[j:]
            if len(na) >= 3:
                na = _intra_opt(na, D)
            if len(nb) >= 3:
                nb = _intra_opt(nb, D)
            routes[r1] = na
            routes[r2] = nb
            st.refresh(r1)
            st.refresh(r2)
            for rr in (r1, r2):
                for c in routes[rr]:
                    if not inq[c]:
                        inq[c] = 1
                        queue.append(c)
        return True

    # ------------------------------------------------------------------ ruin & recreate
    def ruin_radial(self, st: _State, k):
        seed = self.rng.randrange(1, self.n)
        return [seed] + self.knn[seed][: k - 1]

    def ruin_string(self, st: _State, k):
        rng = self.rng
        seed = rng.randrange(1, self.n)
        removed = []
        taken = set()
        seen_routes = set()
        for c in [seed] + self.knn[seed]:
            if len(removed) >= k:
                break
            r = st.route_of[c]
            if c in taken or r < 0 or r in seen_routes:
                continue
            rt = st.routes[r]
            L = rng.randint(1, max(1, min(len(rt), self.cfg.max_string_len, k - len(removed))))
            start = st.pos[c] - rng.randint(0, L - 1)
            start = max(0, min(start, len(rt) - L))
            for x in rt[start : start + L]:
                taken.add(x)
                removed.append(x)
            seen_routes.add(r)
        return removed

    def ruin_dissolve(self, st: _State):
        cand = [r for r, rt in enumerate(st.routes) if rt]
        cand.sort(key=lambda r: st.load[r])
        r = self.rng.choice(cand[: min(3, len(cand))])
        return list(st.routes[r])

    def remove_nodes(self, st: _State, removed):
        rem = set(removed)
        touched = {st.route_of[c] for c in rem if st.route_of[c] >= 0}
        for r in touched:
            st.routes[r] = [c for c in st.routes[r] if c not in rem]
            st.refresh(r)
        for c in rem:
            st.route_of[c] = -1
        return touched

    def _best_in_route(self, st, c, r):
        """Cheapest feasible insertion of c in route r -> (cost, position) or None."""
        if st.load[r] + self.q[c] > self.Q:
            return None
        D = self.D
        Dc = D[c]
        rt = st.routes[r]
        prev = 0
        best = None
        bp = 0
        for k in range(len(rt) + 1):
            nxt = rt[k] if k < len(rt) else 0
            d = Dc[prev] + Dc[nxt] - D[prev][nxt]
            if best is None or d < best:
                best, bp = d, k
            prev = nxt
        if best is None or (self.cap and st.cost[r] + best > self.cap):
            return None
        return (best, bp)

    def recreate(self, st: _State, removed, touched):
        """Regret-2 cheapest feasible insertion. Returns set of touched routes."""
        D = self.D
        rng = self.rng
        pending = list(removed)
        rng.shuffle(pending)
        live = [r for r, rt in enumerate(st.routes) if rt]
        ins = {}
        for c in pending:
            ins[c] = {r: self._best_in_route(st, c, r) for r in live}
        n_routes = len(live)
        while pending:
            can_open = (not self.fleet) or n_routes < self.fleet
            best_c = None
            best_reg = -1e18
            best_opt = None
            for c in pending:
                opts = ins[c]
                b1 = None
                b2 = None
                r1 = -1
                for r, val in opts.items():
                    if val is None:
                        continue
                    cst = val[0]
                    if b1 is None or cst < b1:
                        b2 = b1
                        b1, r1 = cst, r
                    elif b2 is None or cst < b2:
                        b2 = cst
                new_cost = 2 * D[0][c] + self.w
                if can_open and (not self.cap or 2 * D[0][c] <= self.cap):
                    if b1 is None or new_cost < b1:
                        b2 = b1
                        b1, r1 = new_cost, -1
                    elif b2 is None or new_cost < b2:
                        b2 = new_cost
                if b1 is None:
                    # nothing feasible: forced new route (violates a scenario constraint)
                    regret = 1e12
                    r1 = -1
                else:
                    regret = (b2 - b1) if b2 is not None else 1e9
                if regret > best_reg:
                    best_reg, best_c, best_opt = regret, c, r1
            c = best_c
            pending.remove(c)
            del ins[c]
            if best_opt == -1:
                r = st.add_route([c])
                n_routes += 1
                for c2 in pending:
                    ins[c2][r] = self._best_in_route(st, c2, r)
            else:
                r = best_opt
                bp = self._best_in_route(st, c, r)[1]
                st.routes[r].insert(bp, c)
                st.refresh(r)
                for c2 in pending:
                    ins[c2][r] = self._best_in_route(st, c2, r)
            touched.add(r)
        return touched

    # ------------------------------------------------------------------ bookkeeping
    def record_best(self, st: _State, source: str):
        now = self.elapsed()
        self.best_found_sec = now
        viol = self.violation(st)
        self.history.append(
            {
                "elapsed_sec": round(now, 4),
                "distance": int(st.total()),
                "vehicles": st.n_routes(),
                "feasible": viol == 0,
                "source": source,
            }
        )

    # ------------------------------------------------------------------ main loop
    def run(self):
        cfg = self.cfg
        D, q, Q, n = self.D, self.q, self.Q, self.n
        construction = []
        cands = []
        for lam in cfg.cw_lambdas:
            routes = _clarke_wright(n, D, q, Q, self.knn, lam, self.cap)
            cands.append((f"Clarke-Wright (lambda={lam})", routes))
        for off in (0.0, self.rng.uniform(0, 2 * math.pi)):
            routes = _sweep(self.inst.coords, D, q, Q, off, self.cap)
            cands.append((f"Sweep (start angle={off:.2f} rad)", routes))
        scored = []
        for name, routes in cands:
            routes = [_intra_opt(r, D) if len(r) >= 3 else r for r in routes]
            st = _State(n, D, q, routes)
            k = self.key(st)
            construction.append({"method": name, "distance": int(st.total()), "vehicles": st.n_routes()})
            scored.append((k, name, st))
        scored.sort(key=lambda t: t[0])

        best = None
        best_key = None
        # full local search from the two most promising starts
        for _, name, st in scored[:2]:
            if time.monotonic() > self.deadline and best is not None:
                break
            self.local_search(st, range(1, n))
            st = _State(n, D, q, st.routes)
            k = self.key(st)
            for row in construction:
                if row["method"] == name:
                    row["after_local_search"] = int(st.total())
            if best is None or k < best_key:
                best, best_key = st, k
                self.record_best(best, f"construction+VND: {name}")
        cur = best.copy()
        cur_key = best_key
        best = best.copy()

        # ------------- Iterated Local Search with ruin & recreate -------------
        rng = self.rng
        T0 = cfg.sa_t0 * self.mean_nn
        Tf = max(1e-6, cfg.sa_tf * self.mean_nn)
        t_start = self.elapsed()
        t_span = max(1e-6, (self.deadline - self.t0) - t_start)
        last_cb = 0.0
        lb = self.inst.min_vehicles
        while time.monotonic() < self.deadline:
            self.iterations += 1
            cand = cur.copy()
            excess = self.violation(cand) > 0
            nv = cand.n_routes()
            p_dis = cfg.dissolve_prob * (2.0 if nv > lb else 0.5)
            if excess or rng.random() < p_dis:
                removed = self.ruin_dissolve(cand)
                op = "dissolve"
            else:
                k = rng.randint(cfg.ruin_min, cfg.ruin_max)
                if rng.random() < 0.5:
                    removed = self.ruin_radial(cand, k)
                    op = "radial"
                else:
                    removed = self.ruin_string(cand, k)
                    op = "string"
            touched = self.remove_nodes(cand, removed)
            touched = self.recreate(cand, removed, touched)
            self.intra_all(cand, touched)
            active = []
            for r in touched:
                active.extend(cand.routes[r])
            finished = self.local_search(cand, active)
            if not finished:
                # deadline hit inside local search: candidate is still feasible, keep checking it
                pass
            cand = _State(n, D, q, cand.routes)
            k = self.key(cand)
            if k < best_key:
                best, best_key = cand.copy(), k
                self.record_best(best, f"ILS iter {self.iterations} ({op})")
            # simulated-annealing acceptance on (violation, objective)
            frac = min(1.0, (self.elapsed() - t_start) / t_span)
            T = T0 * (Tf / T0) ** frac
            if k[0] < cur_key[0] or (
                k[0] == cur_key[0] and k[1] < cur_key[1] - T * math.log(max(1e-12, rng.random()))
            ):
                cur, cur_key = cand, k
            if self.progress_cb is not None:
                now = self.elapsed()
                if now - last_cb > 0.5:
                    last_cb = now
                    try:
                        self.progress_cb(now, cfg.time_limit, int(best.total()), best.n_routes())
                    except Exception:  # never let UI callbacks break the search
                        pass
        return best, construction


# --------------------------------------------------------------------------------------
# Independent feasibility auditor
# --------------------------------------------------------------------------------------


def validate_solution(
    inst: CVRPInstance,
    routes: list[list[int]],
    max_vehicles: Optional[int] = None,
    max_route_distance: Optional[int] = None,
    claimed_distance: Optional[int] = None,
) -> dict:
    """Check a solution (routes of original node IDs, depot omitted or included at the ends)
    against the raw parsed data. Distances are recomputed edge by edge with math.sqrt.
    """
    errors: list[str] = []
    id_index = {nid: k for k, nid in enumerate(inst.node_ids)}
    coord = {nid: (float(inst.coords[k, 0]), float(inst.coords[k, 1])) for nid, k in id_index.items()}
    demand = {nid: int(inst.demands[k]) for nid, k in id_index.items()}
    depot = inst.depot_id
    customers = set(inst.node_ids) - {depot}
    seen: dict[int, int] = {}
    route_loads: list[int] = []
    route_dists: list[int] = []
    unknown: list[int] = []
    depot_inside = 0
    for ridx, rt in enumerate(routes, 1):
        seq = list(rt)
        if seq and seq[0] == depot:
            seq = seq[1:]
        if seq and seq[-1] == depot:
            seq = seq[:-1]
        if not seq:
            route_loads.append(0)
            route_dists.append(0)
            continue
        load = 0
        dist = 0
        prev = depot
        for nid in seq:
            if nid not in id_index:
                unknown.append(nid)
                continue
            if nid == depot:
                depot_inside += 1
                continue
            seen[nid] = seen.get(nid, 0) + 1
            load += demand[nid]
            dist += euc2d(coord[prev], coord[nid])
            prev = nid
        dist += euc2d(coord[prev], coord[depot])  # closing depot leg
        route_loads.append(load)
        route_dists.append(dist)
        if load > inst.capacity:
            errors.append(f"Route {ridx}: load {load} exceeds capacity {inst.capacity}.")
        if max_route_distance and dist > max_route_distance:
            errors.append(f"Route {ridx}: distance {dist} exceeds route-distance cap {max_route_distance}.")
    if unknown:
        errors.append(f"Unknown node IDs in routes: {sorted(set(unknown))[:10]}.")
    if depot_inside:
        errors.append(f"Depot appears {depot_inside} time(s) in the middle of a route.")
    missing = sorted(customers - set(seen))
    dupes = sorted(c for c, k in seen.items() if k > 1)
    if missing:
        errors.append(f"{len(missing)} customer(s) not visited, e.g. {missing[:10]}.")
    if dupes:
        errors.append(f"{len(dupes)} customer(s) visited more than once, e.g. {dupes[:10]}.")
    used = sum(1 for l, d in zip(route_loads, route_dists) if d > 0 or l > 0)
    if max_vehicles and used > max_vehicles:
        errors.append(f"{used} vehicles used, exceeds fleet cap {max_vehicles}.")
    total = int(sum(route_dists))
    if claimed_distance is not None and int(claimed_distance) != total:
        errors.append(f"Claimed distance {claimed_distance} differs from recomputed {total}.")
    checks = {
        "all_node_ids_known": not unknown,
        "routes_start_end_at_depot": depot_inside == 0,
        "every_customer_exactly_once": not missing and not dupes,
        "capacity_respected": all(l <= inst.capacity for l in route_loads),
        "distance_recomputed_matches": claimed_distance is None or int(claimed_distance) == total,
    }
    if max_vehicles:
        checks["fleet_cap_respected"] = used <= max_vehicles
    if max_route_distance:
        checks["route_distance_cap_respected"] = all(d <= max_route_distance for d in route_dists)
    return {
        "feasible": not errors,
        "errors": errors,
        "checks": checks,
        "total_distance": total,
        "vehicles_used": used,
        "route_loads": route_loads,
        "route_distances": route_dists,
        "customers_expected": len(customers),
        "customers_visited": len(seen),
    }


# --------------------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------------------


def solve(
    inst: CVRPInstance,
    config: Optional[SolverConfig] = None,
    progress_callback: Optional[Callable[[float, float, int, int], None]] = None,
) -> SolveResult:
    """Run one fresh optimisation. Timer starts before the distance matrix is built."""
    cfg = config or SolverConfig()
    t0 = time.monotonic()
    eng = _Engine(inst, cfg, t0, progress_callback)
    best, construction = eng.run()
    best = _State(eng.n, eng.D, eng.q, best.routes)
    elapsed = time.monotonic() - t0
    # ------------------------- post-run (not optimisation) -------------------------
    ids = inst.node_ids
    routes_ids = [[ids[c] for c in rt] for rt in best.routes if rt]
    total = int(best.total())
    validation = validate_solution(
        inst, routes_ids, cfg.max_vehicles, cfg.max_route_distance, claimed_distance=total
    )
    details = []
    for k, rt in enumerate(routes_ids):
        ld = validation["route_loads"][k]
        details.append(
            {
                "vehicle": k + 1,
                "stops": len(rt),
                "distance": validation["route_distances"][k],
                "load": ld,
                "capacity": inst.capacity,
                "slack": inst.capacity - ld,
                "utilization_pct": round(100.0 * ld / inst.capacity, 2),
                "sequence": [inst.depot_id] + rt + [inst.depot_id],
                "feasible": ld <= inst.capacity
                and (not cfg.max_route_distance or validation["route_distances"][k] <= cfg.max_route_distance),
            }
        )
    return SolveResult(
        instance_name=inst.name,
        mode="benchmark" if cfg.is_benchmark() else "scenario",
        routes=routes_ids,
        total_distance=validation["total_distance"],
        vehicles_used=len(routes_ids),
        elapsed_sec=round(elapsed, 4),
        best_found_sec=round(eng.best_found_sec, 4),
        feasible=bool(validation["feasible"]),
        validation=validation,
        history=eng.history,
        iterations=eng.iterations,
        capacity=inst.capacity,
        total_demand=inst.total_demand,
        lower_bound_vehicles=inst.min_vehicles,
        route_details=details,
        construction=construction,
        config=asdict(cfg),
        depot_id=inst.depot_id,
        timed_out_initial_ls=eng.timed_out_ls and eng.iterations == 0,
    )
