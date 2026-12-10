"""
Streamlit decision-support application for the single-depot CVRP.

* Uploaded .vrp files are processed in memory and stored only in this browser
  session's st.session_state (no local instance files are needed or written).
* Default Benchmark Mode = original capacity, unrestricted homogeneous fleet,
  integer EUC_2D distance, seed 42, 30 s budget. It calls exactly the same
  solver.solve() with the same SolverConfig() defaults as solve_cli.py.
* What-if scenarios (answer speed, capacity/demand, fleet size, vehicle speed and
  shift limits, road closures / slow zones, unavailable customers) are solved
  separately on modified copies of the data and never overwrite benchmark results.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from map_views import map3d_figure, navigation_figure

from solver import (
    DEFAULT_SEED,
    DEFAULT_TIME_LIMIT,
    SolverConfig,
    VRPParseError,
    customers_in_closed_zones,
    depot_in_closed_zone,
    parse_vrp,
    scenario_instance,
    solve,
)

st.set_page_config(page_title="CVRP Decision Support", page_icon="🚚", layout="wide")

PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    "#bcbd22", "#17becf", "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173", "#3182bd",
    "#e6550d", "#31a354", "#756bb1", "#636363",
]
MAX_SCENARIOS = 8

# ----------------------------------------------------------------------------- state
ss = st.session_state
for key, default in (("file_hash", None), ("file_name", None), ("instance", None), ("parse_error", None),
                     ("bench", None), ("scenarios", {})):
    if key not in ss:
        ss[key] = default


def color(k: int) -> str:
    return PALETTE[k % len(PALETTE)]


# ----------------------------------------------------------------------------- helpers
def cost_of(res, fixed: float, var: float) -> tuple[float, float, float]:
    f = fixed * res.vehicles_used
    v = var * (res.travel_distance if res.travel_distance is not None else res.total_distance)
    return f, v, f + v


def util_stats(res):
    u = [d["utilization_pct"] for d in res.route_details] or [0.0]
    return sum(u) / len(u), min(u), max(u)


def route_hours(d: dict, speed: float, svc_min: float) -> float:
    trav = d.get("travel_distance", d["distance"])
    return trav / speed + d["stops"] * svc_min / 60.0 if speed > 0 else float("nan")


def fleet_df(res, speed: float = 0.0, svc_min: float = 0.0) -> pd.DataFrame:
    rows = []
    for d in res.route_details:
        row = {
            "Vehicle": d["vehicle"],
            "Stops": d["stops"],
            "Distance": d["distance"],
        }
        if d.get("travel_distance", d["distance"]) != d["distance"]:
            row["Driven (with detours)"] = d["travel_distance"]
        row.update({
            "Load": d["load"],
            "Capacity": d["capacity"],
            "Slack": d["slack"],
            "Utilization %": d["utilization_pct"],
        })
        if speed > 0:
            row["Route hours"] = round(route_hours(d, speed, svc_min), 2)
        row["Feasible"] = d["feasible"]
        row["Visit sequence"] = " -> ".join(map(str, d["sequence"]))
        rows.append(row)
    return pd.DataFrame(rows)


def run_with_progress(inst, cfg, label, excluded=()):
    bar = st.progress(0.0, text=f"{label}: starting…")

    def cb(elapsed, limit, best, veh):
        bar.progress(min(1.0, elapsed / max(limit, 1e-6)),
                     text=f"{label}: {elapsed:4.1f}s / {limit:.0f}s · best distance {best:,} · {veh} vehicles")

    res = solve(inst, cfg, progress_callback=cb, excluded_customers=excluded)
    bar.progress(1.0, text=f"{label}: finished in {res.elapsed_sec:.2f}s")
    return res


def zone_shapes(zones) -> list[dict]:
    shapes = []
    for z in zones or []:
        closed = z["kind"] == "closed"
        shapes.append(dict(type="circle", xref="x", yref="y", x0=z["x"] - z["radius"], x1=z["x"] + z["radius"],
                           y0=z["y"] - z["radius"], y1=z["y"] + z["radius"], layer="below",
                           line=dict(color="#d62728" if closed else "#ff7f0e", width=2, dash="solid" if closed else "dot"),
                           fillcolor="rgba(214,39,40,0.15)" if closed else "rgba(255,127,14,0.12)"))
    return shapes


def zone_labels(fig, zones):
    for z in zones or []:
        lab = z.get("name") or ("Closed" if z["kind"] == "closed" else "Slow")
        lab += " (closed)" if z["kind"] == "closed" else f" (slow ×{z['factor']:g})"
        fig.add_annotation(x=z["x"], y=z["y"] + z["radius"], text=lab, showarrow=False, yshift=10,
                           font=dict(size=11, color="#d62728" if z["kind"] == "closed" else "#b35900"))


def excluded_trace(base_inst, excluded):
    if not excluded:
        return None
    idx = {nid: k for k, nid in enumerate(base_inst.node_ids)}
    pts = [idx[n] for n in excluded if n in idx]
    return go.Scatter(x=[float(base_inst.coords[k, 0]) for k in pts], y=[float(base_inst.coords[k, 1]) for k in pts],
                      mode="markers", name=f"Not served in scenario ({len(pts)})",
                      marker=dict(symbol="x", size=8, color="#d62728"),
                      text=[f"Node {base_inst.node_ids[k]} — excluded (closed zone / unavailable)" for k in pts],
                      hoverinfo="text")


def route_map(inst, res, focus=None, title="", zones=None, base_inst=None) -> go.Figure:
    xy = {nid: (float(inst.coords[k, 0]), float(inst.coords[k, 1])) for k, nid in enumerate(inst.node_ids)}
    dem = {nid: inst.demands[k] for k, nid in enumerate(inst.node_ids)}
    depot = inst.depot_id
    fig = go.Figure()
    cx = [xy[n][0] for n in inst.node_ids[1:]]
    cy = [xy[n][1] for n in inst.node_ids[1:]]
    fig.add_trace(go.Scatter(x=cx, y=cy, mode="markers", name="Customers",
                             marker=dict(size=4, color="#c7c7c7"),
                             text=[f"Node {n}<br>Demand {dem[n]}" for n in inst.node_ids[1:]],
                             hoverinfo="text"))
    for k, rt in enumerate(res.routes):
        if focus and (k + 1) not in focus:
            continue
        seq = [depot] + rt + [depot]
        cum = 0
        hov = [f"<b>Vehicle {k + 1}</b><br>Depot {depot} (start)"]
        for s, n in enumerate(rt, 1):
            cum += dem[n]
            hov.append(f"<b>Vehicle {k + 1}</b> · stop {s}/{len(rt)}<br>Node {n} · demand {dem[n]}"
                       f"<br>Cumulative load {cum}/{inst.capacity}")
        hov.append(f"<b>Vehicle {k + 1}</b><br>Depot {depot} (return) · load {cum}/{inst.capacity}")
        d = res.route_details[k]
        fig.add_trace(go.Scatter(
            x=[xy[n][0] for n in seq], y=[xy[n][1] for n in seq], mode="lines+markers",
            name=f"V{k + 1} ({d['load']}/{inst.capacity}, {d['distance']})",
            line=dict(width=2, color=color(k)), marker=dict(size=6, color=color(k)),
            text=hov, hoverinfo="text"))
    if base_inst is not None:
        tr = excluded_trace(base_inst, res.excluded_customers)
        if tr is not None:
            fig.add_trace(tr)
    fig.add_trace(go.Scatter(x=[xy[depot][0]], y=[xy[depot][1]], mode="markers", name=f"Depot ({depot})",
                             marker=dict(size=18, symbol="star", color="black", line=dict(width=1, color="white")),
                             hovertext=f"Depot node {depot}", hoverinfo="text"))
    fig.update_layout(title=title, height=680, legend=dict(itemsizing="constant", font=dict(size=10)),
                      margin=dict(l=10, r=10, t=40, b=10), hovermode="closest", shapes=zone_shapes(zones))
    zone_labels(fig, zones)
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def replay_figure(inst, res, focus=None) -> go.Figure:
    """Step-by-step animated playback: frame k shows every vehicle's first k stops."""
    xy = {nid: (float(inst.coords[k, 0]), float(inst.coords[k, 1])) for k, nid in enumerate(inst.node_ids)}
    depot = inst.depot_id
    idx = [k for k in range(len(res.routes)) if not focus or (k + 1) in focus]
    seqs = {k: [depot] + res.routes[k] + [depot] for k in idx}
    steps = max(len(s) for s in seqs.values()) if seqs else 1
    xs = [float(inst.coords[k, 0]) for k in range(1, inst.n_nodes)]
    ys = [float(inst.coords[k, 1]) for k in range(1, inst.n_nodes)]
    base = [go.Scatter(x=xs, y=ys, mode="markers", marker=dict(size=4, color="#d0d0d0"), name="Customers",
                       hoverinfo="skip"),
            go.Scatter(x=[xy[depot][0]], y=[xy[depot][1]], mode="markers", name="Depot",
                       marker=dict(size=16, symbol="star", color="black"))]

    def traces(step):
        out = []
        for k in idx:
            s = seqs[k][: step + 1]
            out.append(go.Scatter(x=[xy[n][0] for n in s], y=[xy[n][1] for n in s], mode="lines+markers",
                                  line=dict(color=color(k), width=2), marker=dict(size=5, color=color(k)),
                                  name=f"V{k + 1}", text=[f"V{k + 1} node {n}" for n in s], hoverinfo="text"))
        return out

    frames = [go.Frame(data=base + traces(s), name=str(s)) for s in range(1, steps)]
    fig = go.Figure(data=base + traces(1), frames=frames)
    fig.update_layout(
        height=640, margin=dict(l=10, r=10, t=40, b=10), title="Stop-by-stop replay (all vehicles advance one stop per frame)",
        updatemenus=[dict(type="buttons", showactive=False, x=0.0, y=1.08, xanchor="left", direction="left",
                          buttons=[dict(label="▶ Play", method="animate",
                                        args=[None, dict(frame=dict(duration=450, redraw=True), fromcurrent=True,
                                                         transition=dict(duration=0))]),
                                   dict(label="⏸ Pause", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=0, currentvalue=dict(prefix="Stop #: "), pad=dict(t=30),
                      steps=[dict(label=str(s), method="animate",
                                  args=[[str(s)], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
                             for s in range(1, steps)])],
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def live_movement_figure(inst, res, speed: float, svc_min: float, focus=None, n_frames: int = 120,
                         frame_ms: int = 90, zones=None) -> dict:
    """Animated vehicles driving their routes on a common clock.

    Every vehicle leaves the depot at t = 0, drives each leg at `speed` (distance units per hour)
    and spends `svc_min` minutes at each customer. Customers change from grey to the vehicle's
    colour when they are served. Legs are drawn as straight lines (zone detours are not drawn).
    """
    xy = [(float(inst.coords[k, 0]), float(inst.coords[k, 1])) for k in range(inst.n_nodes)]
    idx_of = {nid: k for k, nid in enumerate(inst.node_ids)}
    vehicles = [k for k in range(len(res.routes)) if not focus or (k + 1) in focus]
    speed = speed if speed > 0 else 1.0
    svc = max(0.0, svc_min) / 60.0
    # timeline per vehicle: list of (t0, t1, (x0,y0), (x1,y1)) segments (dwell = same point)
    timelines, arrivals, ends = {}, {}, {}
    for k in vehicles:
        seq = [0] + [idx_of[n] for n in res.routes[k]] + [0]
        t = 0.0
        segs, arr = [], {}
        for a, b in zip(seq[:-1], seq[1:]):
            d = math.dist(xy[a], xy[b])
            t1 = t + d / speed
            segs.append((t, t1, xy[a], xy[b]))
            t = t1
            if b != 0:
                arr[b] = t
                segs.append((t, t + svc, xy[b], xy[b]))
                t += svc
        timelines[k], arrivals[k], ends[k] = segs, arr, t
    T = max(ends.values()) if ends else 1.0
    times = [T * f / (n_frames - 1) for f in range(n_frames)]
    starts = {k: [s[0] for s in timelines[k]] for k in vehicles}

    def pos(k, t):
        segs = timelines[k]
        if t >= ends[k]:
            return xy[0], "back at depot"
        i = max(0, bisect.bisect_right(starts[k], t) - 1)
        t0, t1, p0, p1 = segs[i]
        f = 0.0 if t1 <= t0 else min(1.0, (t - t0) / (t1 - t0))
        state = "serving customer" if p0 == p1 else "driving"
        return (p0[0] + f * (p1[0] - p0[0]), p0[1] + f * (p1[1] - p0[1])), state

    serve_order = [(arrivals[k][c], c, k) for k in vehicles for c in arrivals[k]]
    serve_order.sort()
    focus_cust = {c for _, c, _ in serve_order}
    route_cust = list(focus_cust)
    # ---- static layer: faint planned routes, depot, zone circles
    data = []
    for k in vehicles:
        seq = [0] + [idx_of[n] for n in res.routes[k]] + [0]
        data.append(go.Scatter(x=[xy[c][0] for c in seq], y=[xy[c][1] for c in seq], mode="lines",
                               line=dict(color=color(k), width=1), opacity=0.25, hoverinfo="skip", showlegend=False))
    data.append(go.Scatter(x=[xy[0][0]], y=[xy[0][1]], mode="markers", name="Depot",
                           marker=dict(size=18, symbol="star", color="black"), hoverinfo="name"))
    n_static = len(data)

    def dynamic(t):
        served = [(c, k) for at, c, k in serve_order if at <= t]
        served_set = {c for c, _ in served}
        pending = [c for c in route_cust if c not in served_set]
        vx, vy, vt, vh, vc = [], [], [], [], []
        for k in vehicles:
            (px, py), state = pos(k, t)
            done = sum(1 for at in arrivals[k].values() if at <= t)
            vx.append(px)
            vy.append(py)
            vt.append(f"V{k + 1}")
            vh.append(f"<b>Vehicle {k + 1}</b><br>{state}<br>stops done {done}/{len(arrivals[k])}")
            vc.append(color(k))
        return [
            dict(type="scatter", x=[xy[c][0] for c in pending], y=[xy[c][1] for c in pending], mode="markers",
                 marker=dict(size=6, color="#bdbdbd"), name="Waiting customers", hoverinfo="skip"),
            dict(type="scatter", x=[xy[c][0] for c, _ in served], y=[xy[c][1] for c, _ in served], mode="markers",
                 marker=dict(size=7, color=[color(k) for _, k in served]), name="Served customers", hoverinfo="skip"),
            dict(type="scatter", x=vx, y=vy, mode="markers+text", text=["🚚"] * len(vx), textposition="middle center",
                 textfont=dict(size=18), marker=dict(size=20, color=vc, opacity=0.35, line=dict(width=2, color=vc)),
                 hovertext=vh, hoverinfo="text", name="Vehicles"),
        ]

    dyn_idx = list(range(n_static, n_static + 3))
    # frames are plain dicts (much faster than validated plotly objects for ~100+ frames)
    frames = []
    for f, t in enumerate(times):
        served_n = sum(1 for at, _, _ in serve_order if at <= t)
        frames.append(dict(data=dynamic(t), traces=dyn_idx, name=str(f),
                           layout=dict(title=dict(text=f"Live vehicle movement · clock {int(t)}h{int((t % 1) * 60):02d}m"
                                                       f" · {served_n}/{len(serve_order)} customers served"))))
    fig = go.Figure(data=data + [go.Scatter(**{k: v for k, v in tr.items() if k != "type"}) for tr in dynamic(0.0)])
    play = dict(frame=dict(duration=frame_ms, redraw=True), fromcurrent=True, transition=dict(duration=0), mode="immediate")
    fig.update_layout(
        height=680, margin=dict(l=10, r=10, t=50, b=10), shapes=zone_shapes(zones),
        title=f"Live vehicle movement · clock 0h00m · 0/{len(serve_order)} customers served",
        updatemenus=[dict(type="buttons", showactive=False, x=0.0, y=1.09, xanchor="left", direction="left",
                          buttons=[dict(label="▶ Play", method="animate", args=[None, play]),
                                   dict(label="⏸ Pause", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=0, currentvalue=dict(prefix="Clock (h): "), pad=dict(t=30),
                      steps=[dict(label=f"{t:.1f}", method="animate",
                                  args=[[str(f)], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
                             for f, t in enumerate(times)])],
        legend=dict(orientation="h", y=-0.05),
    )
    zone_labels(fig, zones)
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    out = fig.to_dict()
    out["frames"] = frames
    return out


def convergence_fig(res, name="Best distance") -> go.Figure:
    h = [r for r in res.history if r.get("feasible", True)] or res.history
    x = [r["elapsed_sec"] for r in h] + [res.elapsed_sec]
    y = [r["distance"] for r in h] + [h[-1]["distance"] if h else res.total_distance]
    veh = [r["vehicles"] for r in h] + [h[-1]["vehicles"] if h else res.vehicles_used]
    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines+markers", line_shape="hv", name=name,
                               customdata=veh, hovertemplate="t=%{x:.2f}s<br>distance=%{y:,}<br>vehicles=%{customdata}<extra></extra>"))
    fig.add_vline(x=res.best_found_sec, line_dash="dot", annotation_text=f"best found @ {res.best_found_sec:.2f}s")
    fig.update_layout(height=420, xaxis_title="Elapsed optimisation time (s)", yaxis_title="Total integer distance",
                      margin=dict(l=10, r=10, t=40, b=10), title="Anytime convergence curve")
    return fig


def kpi_banner(inst, res, fixed, var, label, speed=0.0, svc_min=0.0):
    avg_u, min_u, max_u = util_stats(res)
    f, v, tot = cost_of(res, fixed, var)
    if res.feasible:
        st.success(f"✅ **{label}: FEASIBLE** — independent audit passed: every customer exactly once, "
                   f"all routes start/end at depot {inst.depot_id}, all loads ≤ capacity {inst.capacity}, "
                   f"distance recomputed from raw coordinates = {res.validation['total_distance']:,}.")
    else:
        st.error(f"❌ **{label}: NOT FEASIBLE** — " + "; ".join(res.validation["errors"]))
    c = st.columns(4)
    c[0].metric("Total distance (integer EUC_2D)", f"{res.total_distance:,}")
    c[1].metric("Vehicles used", res.vehicles_used, delta=f"{res.vehicles_used - res.lower_bound_vehicles:+d} vs LB {res.lower_bound_vehicles}",
                delta_color="off")
    c[2].metric("Optimisation time (elapsed_sec)", f"{res.elapsed_sec:.2f} s")
    c[3].metric("Best solution found at (best_found_sec)", f"{res.best_found_sec:.2f} s")
    c = st.columns(4)
    c[0].metric("Avg capacity utilisation", f"{avg_u:.1f} %")
    c[1].metric("Min / max utilisation", f"{min_u:.0f} % / {max_u:.0f} %")
    c[2].metric("Operating cost", f"{tot:,.0f}", help=f"Fixed {f:,.0f} + variable {v:,.0f}")
    c[3].metric("ILS iterations", f"{res.iterations:,}")
    extra = []
    if res.travel_distance is not None and res.travel_distance != res.total_distance:
        extra.append(("Driven distance incl. detours", f"{res.travel_distance:,}"))
    if res.excluded_customers:
        extra.append(("Customers not served (excluded)", len(res.excluded_customers)))
    if speed > 0 and res.route_details:
        hrs = [route_hours(d, speed, svc_min) for d in res.route_details]
        extra.append(("Longest route (hours)", f"{max(hrs):.2f}"))
        extra.append(("Total vehicle hours", f"{sum(hrs):,.1f}"))
    if extra:
        c = st.columns(len(extra))
        for col, (lab, val) in zip(c, extra):
            col.metric(lab, val)


def downloads(res, prefix, key, speed=0.0, svc_min=0.0):
    c = st.columns(3)
    c[0].download_button("⬇ Routes (.sol)", res.to_sol_text(), file_name=f"{prefix}.sol", mime="text/plain", key=f"sol{key}")
    c[1].download_button("⬇ Vehicle table (.csv)", fleet_df(res, speed, svc_min).to_csv(index=False),
                         file_name=f"{prefix}_vehicles.csv", mime="text/csv", key=f"csv{key}")
    c[2].download_button("⬇ Full result (.json)", json.dumps(res.to_dict(), indent=2), file_name=f"{prefix}.json",
                         mime="application/json", key=f"json{key}")


def fleet_section(inst, res, key, speed=0.0, svc_min=0.0):
    df = fleet_df(res, speed, svc_min)
    fig = go.Figure(go.Bar(x=[f"V{v}" for v in df["Vehicle"]], y=df["Utilization %"],
                           marker_color=["#d62728" if u < 60 else "#2ca02c" if u >= 85 else "#ff7f0e" for u in df["Utilization %"]],
                           customdata=df[["Load", "Slack", "Distance"]].values,
                           hovertemplate="%{x}<br>util %{y:.1f}%<br>load %{customdata[0]} · slack %{customdata[1]}<br>distance %{customdata[2]}<extra></extra>"))
    fig.add_hline(y=100, line_dash="dash", line_color="black")
    fig.update_layout(height=340, yaxis_title="Capacity utilisation %", margin=dict(l=10, r=10, t=30, b=10),
                      title="Fleet utilisation (red < 60 %, orange 60–85 %, green ≥ 85 %)")
    st.plotly_chart(fig, use_container_width=True, key=f"fleetbar{key}")
    low = df[df["Utilization %"] < 60]
    if len(low):
        st.info(f"Bottleneck hint: {len(low)} vehicle(s) run below 60 % utilisation "
                f"(vehicles {', '.join(map(str, low['Vehicle'].tolist()))}); these are candidates for consolidation.")
    st.dataframe(df, use_container_width=True, hide_index=True, height=420,
                 column_config={"Utilization %": st.column_config.ProgressColumn("Utilization %", min_value=0, max_value=100, format="%.1f%%"),
                                "Visit sequence": st.column_config.TextColumn("Visit sequence", width="large")})


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("1 · Load instance")
    up = st.file_uploader("Upload a CVRP .vrp file (EUC_2D)", type=None, accept_multiple_files=False,
                          help="Processed in memory for this session only.")
    if up is not None:
        data = up.getvalue()
        h = hashlib.sha256(data).hexdigest()
        if h != ss.file_hash:
            ss.file_hash, ss.file_name = h, up.name
            ss.bench = None
            ss.scenarios = {}
            try:
                ss.instance, ss.parse_error = parse_vrp(data), None
            except VRPParseError as exc:
                ss.instance, ss.parse_error = None, str(exc)
    st.header("2 · Cost model (reporting)")
    fixed_cost = st.number_input("Fixed cost per vehicle dispatched", min_value=0.0, value=500.0, step=50.0)
    var_cost = st.number_input("Variable cost per distance unit", min_value=0.0, value=1.0, step=0.1)
    st.header("3 · Operations (reporting)")
    base_speed = st.number_input("Vehicle speed (distance units per hour)", min_value=1.0, value=500.0, step=50.0,
                                 help="Turns distances into driving hours for reports and the live animation.")
    base_svc = st.number_input("Service time per stop (minutes)", min_value=0.0, value=10.0, step=1.0)
    st.caption("These settings change reported costs, hours and the animation clock only. The benchmark objective "
               "stays total distance.")
    st.divider()
    st.caption("Solver: Clarke–Wright / sweep construction → VND (2-opt, Or-opt, relocate, swap, 2-opt*) → "
               "Iterated Local Search with ruin-and-recreate (Regret-2). Group-implemented, no external solvers.")

st.title("🚚 Vehicle Routing Decision-Support System")
inst = ss.instance
if ss.parse_error:
    st.error(f"Could not read **{ss.file_name}**: {ss.parse_error}")
if inst is None:
    st.info("Upload a standard CVRP `.vrp` file (single depot, `EDGE_WEIGHT_TYPE: EUC_2D`) in the sidebar to begin.")
    st.stop()

c = st.columns(5)
c[0].metric("Instance", inst.name)
c[1].metric("Customers", inst.n_customers)
c[2].metric("Vehicle capacity Q", inst.capacity)
c[3].metric("Total demand Σq", f"{inst.total_demand:,}")
c[4].metric("Vehicle lower bound ⌈Σq/Q⌉", inst.min_vehicles)

tab_b, tab_map, tab_conv, tab_fleet, tab_scen, tab_cmp, tab_about = st.tabs(
    ["🏁 Benchmark run", "🗺 Route map & live movement", "📈 Convergence", "🚛 Fleet diagnostics",
     "🧪 What-if scenario studio", "⚖ Compare plans", "ℹ Method & rules"])

# ----------------------------------------------------------------------------- benchmark
with tab_b:
    st.subheader("Default Benchmark Mode")
    st.markdown(f"Original capacity **Q = {inst.capacity}** · unrestricted homogeneous fleet · integer EUC_2D distance · "
                f"seed **{DEFAULT_SEED}** · **{DEFAULT_TIME_LIMIT:.0f} s** budget · no optional constraints. "
                "Each click is a fresh run from the uploaded data (no cached solutions or warm starts).")
    if st.button("▶ Run Default Benchmark (30 s)", type="primary"):
        ss.bench = run_with_progress(inst, SolverConfig(), "Benchmark")
    if ss.bench is not None:
        kpi_banner(inst, ss.bench, fixed_cost, var_cost, "Benchmark", base_speed, base_svc)
        with st.expander("Construction heuristics (starting solutions, before ILS)"):
            st.dataframe(pd.DataFrame(ss.bench.construction), hide_index=True, use_container_width=True)
        with st.expander("Audit checks"):
            st.json(ss.bench.validation["checks"])
        downloads(ss.bench, f"{inst.name}_benchmark", "b", base_speed, base_svc)
    else:
        st.caption("No benchmark result yet for this file.")


def plan_options():
    """(label -> (result, instance, zones, speed, service minutes)) for every solved plan."""
    opts = {}
    if ss.bench is not None:
        opts["Benchmark"] = (ss.bench, inst, [], base_speed, base_svc)
    for name, sc in ss.scenarios.items():
        opts[f"Scenario: {name}"] = (sc["result"], sc["instance"], sc["zones"], sc["speed"], sc["svc_min"])
    return opts


# ----------------------------------------------------------------------------- map
with tab_map:
    opts = plan_options()
    if not opts:
        st.info("Run the benchmark (or a scenario) first.")
    else:
        src = st.selectbox("Plan to display", list(opts), key="map_src")
        res, rinst, rzones, rspeed, rsvc = opts[src]
        focus = st.multiselect("Focus on vehicle(s) (empty = all)", [d["vehicle"] for d in res.route_details], key="focus")
        view = st.radio("View", ["🚚 Live vehicle movement (animated)", "🧭 Navigation view (single vehicle)",
                                 "🌐 3D map", "Static route network", "Stop-by-stop replay"],
                        horizontal=True, key="map_view")
        vehicle_ids = [d["vehicle"] for d in res.route_details]
        if view.startswith("🧭"):
            c = st.columns([1.2, 1, 1, 1.4])
            veh = c[0].selectbox("Vehicle", vehicle_ids, index=vehicle_ids.index(focus[0]) if focus else 0,
                                 format_func=lambda v: f"Vehicle {v} · {len(res.routes[v - 1])} stops",
                                 key="nav_vehicle")
            pace = c[1].select_slider("Playback speed", ["Slow", "Normal", "Fast"], value="Normal", key="nav_pace")
            others = c[2].toggle("Show other routes", value=True, key="nav_others")
            c[3].caption(f"Clock uses speed {rspeed:g} units/h and {rsvc:g} min service per stop.")
            st.plotly_chart(navigation_figure(rinst, res, int(veh), rspeed, rsvc, n_frames=140,
                                              frame_ms={"Slow": 160, "Normal": 80, "Fast": 35}[pace],
                                              show_others=others),
                            use_container_width=True, key="navmap", theme=None)
            st.caption("Press ▶ Drive. The cyan arrow is the selected vehicle; the cyan line is the part already "
                       "driven, the white line is still ahead. Rings mark the depot (start and return); numbered "
                       "circles are the stops in visiting order (hover for demand and ETA). Dim blue lines are the "
                       "other vehicles' routes.")
        elif view.startswith("🌐"):
            c = st.columns([1.6, 1.2, 1.2])
            hmode = c[0].radio("Height shows", ["Demand (flat routes)", "Load on board", "Clock (time)"],
                               horizontal=True, key="m3_mode")
            veh = c[1].selectbox("Highlight vehicle", ["All vehicles"] + vehicle_ids,
                                 index=(1 + vehicle_ids.index(focus[0])) if focus else 0, key="m3_vehicle")
            c[2].caption("Drag to rotate · scroll to zoom · right-drag to pan. Select one vehicle to animate it.")
            fig3 = map3d_figure(rinst, res, rspeed, rsvc,
                                {"Demand (flat routes)": "flat", "Load on board": "load", "Clock (time)": "time"}[hmode],
                                None if veh == "All vehicles" else int(veh), palette=PALETTE)
            st.plotly_chart(fig3, use_container_width=True, key="map3d", theme=None)
            st.caption("Pillars stand on each customer (height = demand). 'Load on board' lifts each route by the "
                       "goods still in the truck, so every route starts high at the depot and steps down at each "
                       "delivery. 'Clock' lifts each stop by its arrival time.")
        elif view.startswith("🚚"):
            c = st.columns(3)
            pace = c[0].select_slider("Playback speed", ["Slow", "Normal", "Fast"], value="Normal", key="pace")
            frames = c[1].select_slider("Smoothness (frames)", [60, 90, 120, 180], value=120, key="nframes")
            c[2].caption(f"Clock uses speed {rspeed:g} units/h and {rsvc:g} min service per stop "
                         f"({'sidebar settings' if src == 'Benchmark' else 'scenario settings'}).")
            fig = live_movement_figure(rinst, res, rspeed, rsvc, focus, n_frames=int(frames),
                                       frame_ms={"Slow": 180, "Normal": 90, "Fast": 40}[pace], zones=rzones)
            st.plotly_chart(fig, use_container_width=True, key="live")
            st.caption("Press ▶ Play. Every vehicle (🚚) leaves the depot at time 0, drives its route and stops at each "
                       "customer for the service time. Grey customers are waiting; coloured ones have been served. "
                       "Drag the clock slider to jump in time. Legs are drawn as straight lines; detours around closed "
                       "zones are included in the reported distances but not drawn.")
        elif view == "Static route network":
            st.plotly_chart(route_map(rinst, res, focus, f"{src}: {res.vehicles_used} routes, distance {res.total_distance:,}",
                                      zones=rzones, base_inst=inst), use_container_width=True, key="mainmap")
            st.caption("Click legend entries to hide/show routes; double-click to isolate one. Hover a stop for node, demand and cumulative load.")
        else:
            st.plotly_chart(replay_figure(rinst, res, focus), use_container_width=True, key="replay")

# ----------------------------------------------------------------------------- convergence
with tab_conv:
    if ss.bench is None:
        st.info("Run the benchmark first.")
    else:
        fig = convergence_fig(ss.bench, "Benchmark")
        for name, sc in ss.scenarios.items():
            h = sc["result"].history
            if h:
                fig.add_trace(go.Scatter(x=[r["elapsed_sec"] for r in h] + [sc["result"].elapsed_sec],
                                         y=[r["distance"] for r in h] + [h[-1]["distance"]],
                                         mode="lines+markers", line_shape="hv", name=f"Scenario: {name}"))
        st.plotly_chart(fig, use_container_width=True, key="conv")
        st.dataframe(pd.DataFrame(ss.bench.history), hide_index=True, use_container_width=True)

# ----------------------------------------------------------------------------- fleet
with tab_fleet:
    if ss.bench is None:
        st.info("Run the benchmark first.")
    else:
        fleet_section(inst, ss.bench, "b", base_speed, base_svc)
        downloads(ss.bench, f"{inst.name}_benchmark", "f", base_speed, base_svc)

# ----------------------------------------------------------------------------- scenarios
with tab_scen:
    st.subheader("What-if scenario studio")
    st.caption("Each scenario is solved separately on a modified copy of the data. Benchmark results are never changed. "
               f"Up to {MAX_SCENARIOS} scenarios are kept for comparison in this session.")

    st.markdown("##### ⏱ 1 · Answer speed (how long the optimiser may run)")
    c = st.columns([2, 1])
    speed_choice = c[0].radio("Answer speed", ["⚡ Quick (5 s)", "⚖ Balanced (15 s)", "🎯 Thorough (30 s)", "Custom"],
                              index=2, horizontal=True, label_visibility="collapsed")
    if speed_choice == "Custom":
        tl = c[1].slider("Time limit (s)", 2, 30, 20)
    else:
        tl = {"⚡": 5, "⚖": 15, "🎯": 30}[speed_choice[0]]
        c[1].caption(f"Time limit: **{tl} s**. A shorter time gives a faster answer, usually with a slightly longer total distance.")

    st.markdown("##### 🚛 2 · Fleet, capacity and demand")
    c = st.columns(4)
    cap_pct = c[0].slider("Vehicle capacity change (%)", -50, 100, 0, 5, help="e.g. −30 % = smaller urban vans")
    dem_pct = c[1].slider("Customer demand change (%)", -50, 100, 0, 5, help="Demand surge (+) or drop (−); rounded up")
    fleet_cap = c[2].number_input("Vehicles available (0 = unlimited)", 0, 1000, 0,
                                  help="Fleet-size limit, e.g. after breakdowns or drivers being unavailable.")
    if ss.bench is not None:
        c[3].caption(f"Benchmark used **{ss.bench.vehicles_used}** vehicles; lower bound for the scenario "
                     f"≈ ⌈Σq·(1+dem%)/(Q·(1+cap%))⌉.")

    st.markdown("##### 🕒 3 · Delivery speed and route limits")
    c = st.columns(4)
    sc_speed = c[0].number_input("Vehicle speed (units/hour)", 1.0, 100000.0, float(base_speed), 50.0, key="sc_speed",
                                 help="Slower speed = traffic, weather, urban driving.")
    sc_svc = c[1].number_input("Service time per stop (min)", 0.0, 600.0, float(base_svc), 1.0, key="sc_svc")
    limit_kind = c[2].radio("Route limit", ["None", "Max shift (hours)", "Max route distance"], key="limit_kind")
    limit_val = 0.0
    if limit_kind == "Max shift (hours)":
        limit_val = c[3].number_input("Max hours per vehicle (driving + service)", 0.5, 48.0, 8.0, 0.5, key="lim_h")
    elif limit_kind == "Max route distance":
        limit_val = c[3].number_input("Max distance per route", 1.0, 1e7, 3000.0, 100.0, key="lim_d")

    st.markdown("##### 🚧 4 · Disruptions: road closures, events and unavailable customers")
    st.caption("Add circular zones on the map. **Closed**: renovation, government works or an event that blocks roads. "
               "Vehicles drive around the circle, and customers inside cannot be served. **Slow**: congestion or a "
               "market/function. Travel inside the zone takes *factor* times longer (counted as extra distance). "
               "Coordinates use the same units as the uploaded file.")
    xs, ys = inst.coords[:, 0], inst.coords[:, 1]
    if "zones_df" not in ss or ss.get("zones_for") != ss.file_hash:
        ss.zones_df = pd.DataFrame([{"Active": False, "Name": "Road works", "Type": "Closed",
                                     "X": float(round(xs.mean())), "Y": float(round(ys.mean())),
                                     "Radius": float(round((xs.max() - xs.min()) * 0.08)), "Slow factor": 2.0}])
        ss.zones_for = ss.file_hash
    zdf = st.data_editor(ss.zones_df, num_rows="dynamic", use_container_width=True, key="zones_editor",
                         column_config={"Type": st.column_config.SelectboxColumn("Type", options=["Closed", "Slow"], required=True),
                                        "Active": st.column_config.CheckboxColumn("Active", default=True),
                                        "Radius": st.column_config.NumberColumn("Radius", min_value=0.0),
                                        "Slow factor": st.column_config.NumberColumn("Slow factor", min_value=1.0, max_value=20.0)})
    zones = []
    for _, r in zdf.iterrows():
        try:
            if bool(r.get("Active")) and float(r["Radius"]) > 0:
                zones.append({"name": str(r.get("Name") or ""), "x": float(r["X"]), "y": float(r["Y"]),
                              "radius": float(r["Radius"]), "kind": "closed" if str(r["Type"]).startswith("C") else "slow",
                              "factor": float(r.get("Slow factor") or 1.0)})
        except (TypeError, ValueError):
            st.warning("A zone row has missing or invalid numbers and is ignored.")
    unavailable = st.multiselect("Customers unavailable or postponed (not served in this scenario)",
                                 inst.node_ids[1:], key="unavail",
                                 help="e.g. shop closed for a function, order postponed, access not possible.")
    in_closed = customers_in_closed_zones(inst, zones)
    excluded = sorted(set(in_closed) | set(int(x) for x in unavailable))
    if zones or unavailable:
        prev = go.Figure()
        prev.add_trace(go.Scatter(x=list(xs[1:]), y=list(ys[1:]), mode="markers", marker=dict(size=4, color="#9e9e9e"),
                                  name="Customers", text=[f"Node {n}" for n in inst.node_ids[1:]], hoverinfo="text"))
        tr = excluded_trace(inst, excluded)
        if tr is not None:
            prev.add_trace(tr)
        prev.add_trace(go.Scatter(x=[xs[0]], y=[ys[0]], mode="markers", name="Depot",
                                  marker=dict(size=16, symbol="star", color="black")))
        prev.update_layout(height=420, shapes=zone_shapes(zones), margin=dict(l=10, r=10, t=30, b=10),
                           title=f"Disruption preview: {len(zones)} active zone(s), {len(excluded)} customer(s) not served")
        zone_labels(prev, zones)
        prev.update_yaxes(scaleanchor="x", scaleratio=1)
        st.plotly_chart(prev, use_container_width=True, key="zone_preview")

    st.markdown("##### 💰 5 · Objective and run")
    c = st.columns([1, 1, 1, 2])
    seed = c[0].number_input("Seed", 0, 10_000_000, DEFAULT_SEED)
    use_fixed = c[1].checkbox("Optimise distance + fixed vehicle cost", value=False,
                              help="Adds (fixed cost ÷ variable cost) per vehicle to the search objective.")
    sc_name = c[2].text_input("Scenario name", value=f"Scenario {len(ss.scenarios) + 1}")
    go_btn = c[3].button("▶ Run scenario", type="primary")

    if go_btn:
        problems = []
        if depot_in_closed_zone(inst, zones):
            problems.append("the depot lies inside a closed zone")
        if len(excluded) >= inst.n_customers:
            problems.append("every customer is excluded")
        sinst = None
        if not problems:
            sinst = scenario_instance(inst, cap_pct, dem_pct, excluded)
            over = [sinst.node_ids[i] for i in range(1, sinst.n_nodes) if sinst.demands[i] > sinst.capacity]
            if over:
                problems.append(f"{len(over)} customer(s) have demand above the new capacity {sinst.capacity} "
                                f"(e.g. {over[:5]}); split deliveries are not allowed")
            if limit_kind == "Max shift (hours)":
                far = [sinst.node_ids[i] for i in range(1, sinst.n_nodes)
                       if 2 * math.dist(sinst.coords[0], sinst.coords[i]) / sc_speed + sc_svc / 60 > limit_val]
                if far:
                    problems.append(f"{len(far)} customer(s) cannot be reached and returned from within {limit_val:g} h "
                                    f"even with a dedicated vehicle (e.g. {far[:5]})")
        if problems:
            st.error("Scenario cannot be solved as specified: " + "; ".join(problems) + ".")
        else:
            w = (fixed_cost / var_cost if var_cost > 0 else fixed_cost) if use_fixed else 0.0
            cfg = SolverConfig(
                time_limit=float(tl), seed=int(seed), max_vehicles=int(fleet_cap) or None,
                max_route_distance=int(limit_val) if limit_kind == "Max route distance" else None,
                max_route_duration=limit_val * sc_speed if limit_kind == "Max shift (hours)" else None,
                service_dist=(sc_svc / 60.0) * sc_speed if limit_kind == "Max shift (hours)" else 0.0,
                vehicle_cost_weight=w, zones=zones)
            res = run_with_progress(sinst, cfg, f"Scenario '{sc_name}'", excluded)
            name = sc_name.strip() or f"Scenario {len(ss.scenarios) + 1}"
            ss.scenarios[name] = {
                "result": res, "instance": sinst, "zones": zones, "speed": sc_speed, "svc_min": sc_svc,
                "params": {"answer time (s)": tl, "capacity %": cap_pct, "demand %": dem_pct,
                           "vehicles available": fleet_cap or "unlimited", "speed (units/h)": sc_speed,
                           "service (min)": sc_svc,
                           "route limit": "none" if limit_kind == "None" else f"{limit_kind}: {limit_val:g}",
                           "zones": len(zones), "unavailable customers": len(unavailable),
                           "customers in closed zones": len(in_closed), "seed": int(seed),
                           "fixed cost in objective": use_fixed},
            }
            while len(ss.scenarios) > MAX_SCENARIOS:
                ss.scenarios.pop(next(iter(ss.scenarios)))
            ss.last_scenario = name

    if ss.scenarios:
        st.divider()
        names = list(ss.scenarios)
        default = names.index(ss.get("last_scenario")) if ss.get("last_scenario") in names else len(names) - 1
        pick = st.selectbox("Scenario result to inspect", names, index=default, key="scen_pick")
        sc = ss.scenarios[pick]
        sres, sinst = sc["result"], sc["instance"]
        st.markdown("**Settings:** " + " · ".join(f"{k} = {v}" for k, v in sc["params"].items()))
        kpi_banner(sinst, sres, fixed_cost, var_cost, f"Scenario '{pick}'", sc["speed"], sc["svc_min"])
        st.plotly_chart(route_map(sinst, sres, None, f"Scenario '{pick}': {sres.vehicles_used} routes",
                                  zones=sc["zones"], base_inst=inst), use_container_width=True, key="scen_map")
        with st.expander("Scenario vehicle table and exports"):
            fleet_section(sinst, sres, "s", sc["speed"], sc["svc_min"])
            downloads(sres, f"{inst.name}_{pick}", "s", sc["speed"], sc["svc_min"])
        if st.button("🗑 Delete this scenario", key="del_scen"):
            ss.scenarios.pop(pick, None)
            st.rerun()

# ----------------------------------------------------------------------------- comparison
with tab_cmp:
    st.subheader("Compare plans side by side")
    if ss.bench is None and not ss.scenarios:
        st.info("Run the benchmark and at least one scenario.")
    else:
        if ss.bench is None:
            st.warning("Run the Default Benchmark to include the baseline.")
        rows = []
        plans = ([("Baseline (benchmark)", ss.bench, inst, base_speed, base_svc)] if ss.bench is not None else []) + \
                [(f"Scenario: {n}", s["result"], s["instance"], s["speed"], s["svc_min"]) for n, s in ss.scenarios.items()]
        for lab, r, ins, spd, svc in plans:
            a, mn, mx = util_stats(r)
            f, v, t = cost_of(r, fixed_cost, var_cost)
            hrs = [route_hours(d, spd, svc) for d in r.route_details] or [0]
            rows.append({"Plan": lab, "Feasible": r.feasible, "Customers served": ins.n_customers,
                         "Not served": len(r.excluded_customers), "Capacity Q": ins.capacity,
                         "Total demand": ins.total_demand, "Total distance": r.total_distance,
                         "Driven distance": r.travel_distance if r.travel_distance is not None else r.total_distance,
                         "Vehicles": r.vehicles_used, "Vehicle LB": r.lower_bound_vehicles,
                         "Avg util %": round(a, 1), "Min util %": round(mn, 1), "Max util %": round(mx, 1),
                         "Longest route h": round(max(hrs), 2), "Vehicle hours": round(sum(hrs), 1),
                         "Fixed cost": round(f), "Variable cost": round(v), "Total cost": round(t),
                         "Answer time (s)": r.config.get("time_limit"), "elapsed_sec": r.elapsed_sec,
                         "best_found_sec": r.best_found_sec})
        comp = pd.DataFrame(rows).set_index("Plan")
        st.dataframe(comp.T.astype(str), use_container_width=True)
        if ss.bench is not None and len(rows) > 1:
            base = rows[0]
            delta = pd.DataFrame([{k: (r[k] - base[k]) for k in ("Total distance", "Driven distance", "Vehicles",
                                                                   "Avg util %", "Vehicle hours", "Total cost")}
                                  for r in rows[1:]], index=[r["Plan"] for r in rows[1:]])
            st.markdown("**Change versus baseline** (scenario − baseline)")
            st.dataframe(delta, use_container_width=True)
        kp = ["Avg util %", "Min util %", "Max util %"]
        fig = go.Figure([go.Bar(name=r["Plan"], x=kp, y=[r[k] for k in kp]) for r in rows])
        fig.update_layout(barmode="group", height=360, title="Capacity utilisation by plan", yaxis_title="%",
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True, key="cmp_util")
        c = st.columns(2)
        for col, kpi in zip(c, ["Driven distance", "Total cost"]):
            f2 = go.Figure(go.Bar(x=[r["Plan"] for r in rows], y=[r[kpi] for r in rows],
                                  marker_color=[color(i) for i in range(len(rows))]))
            f2.update_layout(height=320, title=kpi, margin=dict(l=10, r=10, t=40, b=10))
            col.plotly_chart(f2, use_container_width=True, key=f"cmp_{kpi}")
        st.download_button("⬇ Comparison table (.csv)", comp.to_csv(), file_name=f"{inst.name}_comparison.csv",
                           mime="text/csv")

# ----------------------------------------------------------------------------- about
with tab_about:
    st.markdown("""
**Distance.** Every edge uses `floor(sqrt((xi−xj)² + (yi−yj)²) + 0.5)`. Route and plan distances are sums of these integer
edges, including both depot legs.

**Solver (group-implemented heuristics only).**
1. *Preprocessing (inside the timer):* NumPy integer distance matrix and 30-nearest-neighbour candidate lists.
2. *Construction:* parallel Clarke–Wright savings for λ ∈ {0.7, 0.85, 1.0, 1.15, 1.3} and two polar sweeps with cheapest
   insertion. The best two starts are improved by local search.
3. *Local search (VND):* intra-route 2-opt and Or-opt (chains of 1–3), inter-route relocate, swap and 2-opt* (4 variants),
   all capacity-checked and delta-evaluated on neighbour lists.
4. *Iterated Local Search:* radial or string ruin (8–26 customers) or dissolution of a low-utilisation route, Regret-2
   reinsertion, local search, then simulated-annealing acceptance. The best solution is kept, and every improvement is logged.

**Timing.** `time.monotonic()` starts before the distance matrix. The search stops at 29.75 s for a 30 s budget.
`elapsed_sec` is the actual optimisation time and `best_found_sec` is when the returned solution was found.

**Audit.** After each run, an independent check recomputes coverage, node IDs, depot start and end, loads and integer
distance from the raw parsed file. A result is labelled feasible only if every check passes.

**Scenario features (never mixed with benchmark results).**
* *Answer speed:* 5, 15 or 30 s, or a custom optimisation budget.
* *Fleet, capacity and demand:* vehicles available (fleet cap) and ± % capacity or demand.
* *Delivery speed and shifts:* vehicle speed and service time turn distance into hours. A shift limit is enforced as
  travel + service × stops ≤ hours × speed. A route-distance cap is the alternative.
* *Road closures and slow zones:* for a closed circle, the travel cost of an edge crossing it becomes the shortest path
  around the circle (tangent–arc–tangent), and customers inside it are not served. In a slow circle, the part of an edge
  inside the circle costs *factor* times its length. Overlapping zones are handled one by one (an approximation).
  "Total distance" stays the straight-line EUC_2D sum, and "Driven distance" includes the detours.
* *Unavailable customers:* removed from that scenario and listed as not served.

**Reproducibility.** `python solve_cli.py file.vrp` runs the same solver with the same defaults (seed 42, 30 s). The seed
fixes the random sequence. Because the stopping rule is wall-clock time, the number of iterations depends on machine
speed, so results can differ slightly between machines.
""")
