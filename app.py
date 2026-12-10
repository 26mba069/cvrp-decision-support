"""
Streamlit decision-support application for the single-depot CVRP.

* Uploaded .vrp files are processed in memory and stored only in this browser
  session's st.session_state (no local instance files are needed or written).
* Default Benchmark Mode = original capacity, unrestricted homogeneous fleet,
  integer EUC_2D distance, seed 42, 30 s budget. It calls exactly the same
  solver.solve() with the same SolverConfig() defaults as solve_cli.py.
* What-if scenarios are solved separately and never overwrite benchmark results.
"""
from __future__ import annotations

import hashlib
import io
import json
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from solver import (
    DEFAULT_SEED,
    DEFAULT_TIME_LIMIT,
    SolverConfig,
    VRPParseError,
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

# ----------------------------------------------------------------------------- state
ss = st.session_state
for key, default in (("file_hash", None), ("file_name", None), ("instance", None), ("parse_error", None),
                     ("bench", None), ("scen", None), ("scen_params", None), ("scen_instance", None)):
    if key not in ss:
        ss[key] = default


def color(k: int) -> str:
    return PALETTE[k % len(PALETTE)]


# ----------------------------------------------------------------------------- helpers
def cost_of(res, fixed: float, var: float) -> tuple[float, float, float]:
    f = fixed * res.vehicles_used
    v = var * res.total_distance
    return f, v, f + v


def util_stats(res):
    u = [d["utilization_pct"] for d in res.route_details] or [0.0]
    return sum(u) / len(u), min(u), max(u)


def fleet_df(res) -> pd.DataFrame:
    rows = []
    for d in res.route_details:
        rows.append({
            "Vehicle": d["vehicle"],
            "Stops": d["stops"],
            "Distance": d["distance"],
            "Load": d["load"],
            "Capacity": d["capacity"],
            "Slack": d["slack"],
            "Utilization %": d["utilization_pct"],
            "Feasible": d["feasible"],
            "Visit sequence": " -> ".join(map(str, d["sequence"])),
        })
    return pd.DataFrame(rows)


def run_with_progress(inst, cfg, label):
    bar = st.progress(0.0, text=f"{label}: starting…")

    def cb(elapsed, limit, best, veh):
        bar.progress(min(1.0, elapsed / max(limit, 1e-6)),
                     text=f"{label}: {elapsed:4.1f}s / {limit:.0f}s · best distance {best:,} · {veh} vehicles")

    res = solve(inst, cfg, progress_callback=cb)
    bar.progress(1.0, text=f"{label}: finished in {res.elapsed_sec:.2f}s")
    return res


def route_map(inst, res, focus: list[int] | None = None, title: str = "") -> go.Figure:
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
    fig.add_trace(go.Scatter(x=[xy[depot][0]], y=[xy[depot][1]], mode="markers", name=f"Depot ({depot})",
                             marker=dict(size=18, symbol="star", color="black", line=dict(width=1, color="white")),
                             hovertext=f"Depot node {depot}", hoverinfo="text"))
    fig.update_layout(title=title, height=680, legend=dict(itemsizing="constant", font=dict(size=10)),
                      margin=dict(l=10, r=10, t=40, b=10), hovermode="closest")
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def replay_figure(inst, res, focus: list[int] | None = None) -> go.Figure:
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
        height=640, margin=dict(l=10, r=10, t=40, b=10), title="Vehicle movement replay (all vehicles advance one stop per frame)",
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


def kpi_banner(inst, res, fixed, var, label):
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


def downloads(res, prefix, key):
    c = st.columns(3)
    c[0].download_button("⬇ Routes (.sol)", res.to_sol_text(), file_name=f"{prefix}.sol", mime="text/plain", key=f"sol{key}")
    c[1].download_button("⬇ Vehicle table (.csv)", fleet_df(res).to_csv(index=False), file_name=f"{prefix}_vehicles.csv",
                         mime="text/csv", key=f"csv{key}")
    c[2].download_button("⬇ Full result (.json)", json.dumps(res.to_dict(), indent=2), file_name=f"{prefix}.json",
                         mime="application/json", key=f"json{key}")


def fleet_section(inst, res, key):
    df = fleet_df(res)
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
            ss.bench = ss.scen = ss.scen_params = ss.scen_instance = None
            try:
                ss.instance, ss.parse_error = parse_vrp(data), None
            except VRPParseError as exc:
                ss.instance, ss.parse_error = None, str(exc)
    st.header("2 · Cost model (reporting)")
    fixed_cost = st.number_input("Fixed cost per vehicle dispatched", min_value=0.0, value=500.0, step=50.0)
    var_cost = st.number_input("Variable cost per distance unit", min_value=0.0, value=1.0, step=0.1)
    st.caption("Costs are applied to reported results. The benchmark objective stays total distance.")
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

tab_b, tab_map, tab_conv, tab_fleet, tab_scen, tab_about = st.tabs(
    ["🏁 Benchmark run", "🗺 Route network & replay", "📈 Convergence", "🚛 Fleet diagnostics",
     "🧪 What-if scenario studio", "ℹ Method & rules"])

# ----------------------------------------------------------------------------- benchmark
with tab_b:
    st.subheader("Default Benchmark Mode")
    st.markdown(f"Original capacity **Q = {inst.capacity}** · unrestricted homogeneous fleet · integer EUC_2D distance · "
                f"seed **{DEFAULT_SEED}** · **{DEFAULT_TIME_LIMIT:.0f} s** budget · no optional constraints. "
                "Each click is a fresh run from the uploaded data (no cached solutions or warm starts).")
    if st.button("▶ Run Default Benchmark (30 s)", type="primary"):
        ss.bench = run_with_progress(inst, SolverConfig(), "Benchmark")
    if ss.bench is not None:
        kpi_banner(inst, ss.bench, fixed_cost, var_cost, "Benchmark")
        with st.expander("Construction heuristics (starting solutions, before ILS)"):
            st.dataframe(pd.DataFrame(ss.bench.construction), hide_index=True, use_container_width=True)
        with st.expander("Audit checks"):
            st.json(ss.bench.validation["checks"])
        downloads(ss.bench, f"{inst.name}_benchmark", "b")
    else:
        st.caption("No benchmark result yet for this file.")

# ----------------------------------------------------------------------------- map
with tab_map:
    which = ["Benchmark"] + (["Scenario"] if ss.scen is not None else [])
    src = st.radio("Solution", which, horizontal=True, key="map_src")
    res = ss.bench if src == "Benchmark" else ss.scen
    rinst = inst if src == "Benchmark" else ss.scen_instance
    if res is None:
        st.info("Run the benchmark first.")
    else:
        focus = st.multiselect("Focus on vehicle(s) (empty = all)", [d["vehicle"] for d in res.route_details], key="focus")
        st.plotly_chart(route_map(rinst, res, focus, f"{src}: {res.vehicles_used} routes, distance {res.total_distance:,}"),
                        use_container_width=True, key="mainmap")
        st.caption("Click legend entries to hide/show routes; double-click to isolate one. Hover a stop for node, demand and cumulative load.")
        if st.checkbox("Show animated route playback", key="show_replay"):
            st.plotly_chart(replay_figure(rinst, res, focus), use_container_width=True, key="replay")

# ----------------------------------------------------------------------------- convergence
with tab_conv:
    if ss.bench is None:
        st.info("Run the benchmark first.")
    else:
        fig = convergence_fig(ss.bench, "Benchmark")
        if ss.scen is not None and ss.scen.history:
            h = ss.scen.history
            fig.add_trace(go.Scatter(x=[r["elapsed_sec"] for r in h] + [ss.scen.elapsed_sec],
                                     y=[r["distance"] for r in h] + [h[-1]["distance"]],
                                     mode="lines+markers", line_shape="hv", name="Scenario"))
        st.plotly_chart(fig, use_container_width=True, key="conv")
        st.dataframe(pd.DataFrame(ss.bench.history), hide_index=True, use_container_width=True)

# ----------------------------------------------------------------------------- fleet
with tab_fleet:
    if ss.bench is None:
        st.info("Run the benchmark first.")
    else:
        fleet_section(inst, ss.bench, "b")
        downloads(ss.bench, f"{inst.name}_benchmark", "f")

# ----------------------------------------------------------------------------- scenarios
with tab_scen:
    st.subheader("What-if scenario studio")
    st.caption("Scenarios are solved separately on a modified copy of the data and never replace benchmark results.")
    with st.form("scen_form"):
        c = st.columns(3)
        cap_pct = c[0].slider("Vehicle capacity change (%)", -50, 100, 0, 5, help="e.g. −30 % = smaller urban vans")
        dem_pct = c[1].slider("Customer demand change (%)", -50, 100, 0, 5, help="Demand surge (+) or drop (−); rounded up")
        tl = c[2].slider("Time limit (s)", 5, 30, 30)
        c = st.columns(4)
        fleet_cap = c[0].number_input("Max fleet size (0 = unlimited)", 0, 1000, 0)
        dist_cap = c[1].number_input("Max route distance (0 = none)", 0, 10_000_000, 0)
        seed = c[2].number_input("Seed", 0, 10_000_000, DEFAULT_SEED)
        use_fixed = c[3].checkbox("Optimise distance + fixed vehicle cost", value=False,
                                  help="Adds fixed cost / variable cost per vehicle to the search objective.")
        go_btn = st.form_submit_button("▶ Run scenario", type="primary")
    if go_btn:
        sinst = scenario_instance(inst, cap_pct, dem_pct)
        over = [sinst.node_ids[i] for i in range(1, sinst.n_nodes) if sinst.demands[i] > sinst.capacity]
        if over:
            st.error(f"Scenario impossible: {len(over)} customer(s) have demand above the new capacity {sinst.capacity} "
                     f"(e.g. {over[:5]}). Split deliveries are not allowed.")
        else:
            w = (fixed_cost / var_cost if var_cost > 0 else fixed_cost) if use_fixed else 0.0
            cfg = SolverConfig(time_limit=float(tl), seed=int(seed), max_vehicles=int(fleet_cap) or None,
                               max_route_distance=int(dist_cap) or None, vehicle_cost_weight=w)
            ss.scen = run_with_progress(sinst, cfg, "Scenario")
            ss.scen_instance = sinst
            ss.scen_params = dict(capacity_pct=cap_pct, demand_pct=dem_pct, time_limit=tl, fleet_cap=fleet_cap or "unlimited",
                                  route_distance_cap=dist_cap or "none", seed=int(seed), fixed_cost_in_objective=use_fixed,
                                  capacity=sinst.capacity, total_demand=sinst.total_demand)
    if ss.scen is not None:
        sres, sinst = ss.scen, ss.scen_instance
        st.markdown("**Scenario settings:** " + ", ".join(f"{k} = {v}" for k, v in ss.scen_params.items()))
        kpi_banner(sinst, sres, fixed_cost, var_cost, "Scenario")
        if ss.bench is None:
            st.warning("Run the Default Benchmark to get a side-by-side comparison against the baseline.")
        else:
            b = ss.bench
            rows = []
            for lab, r, ins in (("Baseline (benchmark)", b, inst), ("Scenario", sres, sinst)):
                a, mn, mx = util_stats(r)
                f, v, t = cost_of(r, fixed_cost, var_cost)
                rows.append({"Plan": lab, "Feasible": r.feasible, "Capacity Q": ins.capacity, "Total demand": ins.total_demand,
                             "Total distance": r.total_distance, "Vehicles": r.vehicles_used, "Vehicle LB": r.lower_bound_vehicles,
                             "Avg util %": round(a, 1), "Min util %": round(mn, 1), "Max util %": round(mx, 1),
                             "Fixed cost": round(f), "Variable cost": round(v), "Total cost": round(t),
                             "elapsed_sec": r.elapsed_sec, "best_found_sec": r.best_found_sec})
            comp = pd.DataFrame(rows).set_index("Plan").T
            comp["Δ (scenario − baseline)"] = [
                (s - bb) if isinstance(s, (int, float)) and not isinstance(s, bool) else ""
                for bb, s in zip(comp.iloc[:, 0], comp.iloc[:, 1])]
            st.dataframe(comp.astype(str), use_container_width=True)
            kp = ["Avg util %", "Min util %", "Max util %"]
            fig = go.Figure([go.Bar(name=r["Plan"], x=kp, y=[r[k] for k in kp]) for r in rows])
            fig.update_layout(barmode="group", height=360, title="Capacity utilisation: baseline vs scenario",
                              yaxis_title="%", margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True, key="scenbar")
            kp2 = ["Total distance", "Total cost"]
            fig2 = go.Figure([go.Bar(name=r["Plan"], x=kp2, y=[r[k] for k in kp2]) for r in rows])
            fig2.update_layout(barmode="group", height=340, title="Distance and operating cost: baseline vs scenario",
                               margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig2, use_container_width=True, key="scenbar2")
        with st.expander("Scenario vehicle table and exports"):
            fleet_section(sinst, sres, "s")
            downloads(sres, f"{inst.name}_scenario", "s")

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

**Reproducibility.** `python solve_cli.py file.vrp` runs the same solver with the same defaults (seed 42, 30 s). The seed
fixes the random sequence. Because the stopping rule is wall-clock time, the number of iterations depends on machine
speed, so results can differ slightly between machines.
""")
