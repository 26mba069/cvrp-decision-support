"""
Navigation-style map views for the Streamlit app (added after the reporting cutoff).

* navigation_figure: dark "navigation console" view of ONE vehicle: glowing route,
  moving arrow, start/return depot rings, numbered stops, HUD with live trip stats.
* map3d_figure: tilted 3D map. Customers stand as pillars (height = demand), routes
  run on the ground or rise with the load on board / the clock; one vehicle can be
  highlighted and animated.

Both build plain-dict Plotly figures (fast for many frames). Legs are straight lines;
detours around closed zones are counted in distances but not drawn.
"""
from __future__ import annotations

import math

BG = "#0a1226"          # page / plot background
GRID = "#16264a"        # faint street grid
STREET = "#1f3566"      # other routes drawn as dim streets
ACCENT = "#22d3ee"      # cyan accent (driven part, arrow)
ROUTE = "#f8fafc"       # remaining route (white)
PIN = "#38bdf8"
MUTED = "#7f93b8"
FONT = dict(family="Inter, Segoe UI, Arial, sans-serif", color="#dbe7ff")


def _xy(inst):
    return [(float(inst.coords[k, 0]), float(inst.coords[k, 1])) for k in range(inst.n_nodes)]


def _seq(inst, res, v):
    idx_of = {nid: k for k, nid in enumerate(inst.node_ids)}
    return [0] + [idx_of[n] for n in res.routes[v]] + [0]


def _timeline(xy, seq, speed, svc_h):
    """Per-leg timing: list of (t_depart, t_arrive, a, b) plus service time at each customer."""
    t, legs, arrive = 0.0, [], {}
    for i, (a, b) in enumerate(zip(seq[:-1], seq[1:])):
        d = math.dist(xy[a], xy[b])
        legs.append((t, t + d / speed, a, b, d))
        t += d / speed
        if i < len(seq) - 2:
            arrive[i + 1] = t
            t += svc_h
    return legs, arrive, t


def _bounds(xy, pad=0.06):
    xs, ys = [p[0] for p in xy], [p[1] for p in xy]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    px, py = (x1 - x0) * pad or 1, (y1 - y0) * pad or 1
    return x0 - px, x1 + px, y0 - py, y1 + py


def _grid_shapes(b, n=18):
    x0, x1, y0, y1 = b
    sh = []
    for i in range(n + 1):
        x = x0 + (x1 - x0) * i / n
        y = y0 + (y1 - y0) * i / n
        w = 1.4 if i % 6 == 0 else 0.6
        sh.append(dict(type="line", x0=x, x1=x, y0=y0, y1=y1, line=dict(color=GRID, width=w), layer="below"))
        sh.append(dict(type="line", x0=x0, x1=x1, y0=y, y1=y, line=dict(color=GRID, width=w), layer="below"))
    return sh


def _fmt_h(t):
    return f"{int(t)}h{int(round((t % 1) * 60)) % 60:02d}m"


# ----------------------------------------------------------------------------- 2D navigation view
def navigation_figure(inst, res, vehicle: int, speed: float, svc_min: float,
                      n_frames: int = 120, frame_ms: int = 80, show_others: bool = True) -> dict:
    """vehicle is 1-based. Returns a Plotly figure dict with animation frames."""
    xy = _xy(inst)
    v = vehicle - 1
    seq = _seq(inst, res, v)
    speed = speed if speed > 0 else 1.0
    svc_h = max(0.0, svc_min) / 60.0
    legs, arrive, T = _timeline(xy, seq, speed, svc_h)
    total_d = sum(l[4] for l in legs)
    det = res.route_details[v]
    b = _bounds(xy)
    dem = {k: inst.demands[k] for k in range(inst.n_nodes)}

    data = []
    # other routes as a dim "street" network
    if show_others:
        ox, oy = [], []
        for k in range(len(res.routes)):
            if k == v:
                continue
            s = _seq(inst, res, k)
            ox += [xy[c][0] for c in s] + [None]
            oy += [xy[c][1] for c in s] + [None]
        data.append(dict(type="scatter", x=ox, y=oy, mode="lines", line=dict(color=STREET, width=1.2),
                         hoverinfo="skip", name="Other vehicles' routes", showlegend=True))
    # all customers as faint dots
    data.append(dict(type="scatter", x=[p[0] for p in xy[1:]], y=[p[1] for p in xy[1:]], mode="markers",
                     marker=dict(size=3, color="#2a4170"), hoverinfo="skip", name="Customers", showlegend=False))
    rx, ry = [xy[c][0] for c in seq], [xy[c][1] for c in seq]
    # glow + remaining route
    data.append(dict(type="scatter", x=rx, y=ry, mode="lines", line=dict(color=ACCENT, width=12),
                     opacity=0.12, hoverinfo="skip", showlegend=False))
    data.append(dict(type="scatter", x=rx, y=ry, mode="lines", line=dict(color=ROUTE, width=2.6),
                     hoverinfo="skip", name="Planned route"))
    # numbered stops
    cum, hov = 0, []
    for i, c in enumerate(seq[1:-1], 1):
        cum += dem[c]
        hov.append(f"<b>Stop {i}/{len(seq) - 2}</b><br>Node {inst.node_ids[c]} · demand {dem[c]}"
                   f"<br>Load delivered so far {cum}/{inst.capacity}<br>ETA {_fmt_h(arrive[i])}")
    data.append(dict(type="scatter", x=rx[1:-1], y=ry[1:-1], mode="markers+text",
                     text=[str(i) for i in range(1, len(seq) - 1)], textposition="top center",
                     textfont=dict(size=9, color=MUTED),
                     marker=dict(size=9, color=BG, line=dict(width=2, color=PIN)),
                     hovertext=hov, hoverinfo="text", name="Stops"))
    # depot: start ring + return pin
    dx, dy = xy[0]
    data.append(dict(type="scatter", x=[dx, dx], y=[dy, dy], mode="markers",
                     marker=dict(size=[34, 16], color=["rgba(0,0,0,0)", "rgba(0,0,0,0)"],
                                 line=dict(width=[1.5, 2.5], color=["#e2e8f0", "#e2e8f0"])),
                     hovertext=f"Depot {inst.depot_id} (start and return)", hoverinfo="text", name="Depot"))
    data.append(dict(type="scatter", x=[dx], y=[dy], mode="markers",
                     marker=dict(size=22, symbol="triangle-down", color=PIN, line=dict(width=1, color="#e0f2fe")),
                     hoverinfo="skip", showlegend=False))
    n_static = len(data)

    starts = [l[0] for l in legs]

    def state_at(t):
        """(x, y, heading_deg, driven_x, driven_y, dist_done, stops_done, status)."""
        if t >= T:
            return dx, dy, 0.0, rx, ry, total_d, len(seq) - 2, "returned to depot"
        i = 0
        while i + 1 < len(legs) and starts[i + 1] <= t:
            i += 1
        t0, t1, a, bb, d = legs[i]
        pa, pb = xy[a], xy[bb]
        f = 1.0 if t >= t1 else (0.0 if t1 <= t0 else (t - t0) / (t1 - t0))
        px, py = pa[0] + f * (pb[0] - pa[0]), pa[1] + f * (pb[1] - pa[1])
        head = math.degrees(math.atan2(pb[0] - pa[0], pb[1] - pa[1]))  # clockwise from north
        done = sum(l[4] for l in legs[:i]) + f * d
        status = f"serving stop {i + 1}" if t >= t1 and i < len(legs) - 1 else f"driving to {'depot' if i == len(legs) - 1 else f'stop {i + 1}'}"
        stops = sum(1 for at in arrive.values() if at <= t)
        return px, py, head, rx[: i + 1] + [px], ry[: i + 1] + [py], done, stops, status

    def dyn(t):
        px, py, head, tx, ty, done, stops, status = state_at(t)
        return [
            dict(type="scatter", x=tx, y=ty, mode="lines", line=dict(color=ACCENT, width=4.5),
                 hoverinfo="skip", name="Driven"),
            dict(type="scatter", x=[px], y=[py], mode="markers",
                 marker=dict(size=[44], color="rgba(34,211,238,0.10)", line=dict(width=1, color=ACCENT)),
                 hoverinfo="skip", showlegend=False),
            dict(type="scatter", x=[px], y=[py], mode="markers",
                 marker=dict(size=20, symbol="arrow", angle=head, color=ACCENT, line=dict(width=1.5, color="#ecfeff")),
                 hovertext=f"<b>Vehicle {vehicle}</b><br>{status}", hoverinfo="text", name=f"Vehicle {vehicle}"),
        ], (f"<b>VEHICLE {vehicle} · NAVIGATION</b>   "
            f"<span style='color:{MUTED}'>clock</span> {_fmt_h(t)}   "
            f"<span style='color:{MUTED}'>stops</span> {stops}/{len(seq) - 2}   "
            f"<span style='color:{MUTED}'>driven</span> {done:,.0f} / {total_d:,.0f}   "
            f"<span style='color:{MUTED}'>remaining</span> {total_d - done:,.0f}   "
            f"<span style='color:{ACCENT}'>{status}</span>")

    times = [T * f / (n_frames - 1) for f in range(n_frames)]
    dyn_idx = list(range(n_static, n_static + 3))
    frames = []
    for f, t in enumerate(times):
        tr, title = dyn(t)
        frames.append(dict(data=tr, traces=dyn_idx, name=str(f), layout=dict(title=dict(text=title))))
    tr0, title0 = dyn(0.0)

    hud = (f"LOAD {det['load']}/{inst.capacity} ({100 * det['load'] / inst.capacity:.0f}%)   ·   "
           f"ROUTE DISTANCE {det['distance']:,}   ·   STOPS {len(seq) - 2}   ·   TRIP TIME {_fmt_h(T)}")
    play = dict(frame=dict(duration=frame_ms, redraw=True), fromcurrent=True, transition=dict(duration=0),
                mode="immediate")
    layout = dict(
        height=700, paper_bgcolor=BG, plot_bgcolor=BG, font=FONT,
        title=dict(text=title0, x=0.01, y=0.975, font=dict(size=14)),
        margin=dict(l=10, r=10, t=60, b=10), shapes=_grid_shapes(b), hovermode="closest",
        hoverlabel=dict(bgcolor="#0f1d3d", bordercolor=ACCENT, font=dict(color="#e2e8f0")),
        xaxis=dict(range=[b[0], b[1]], visible=False), yaxis=dict(range=[b[2], b[3]], visible=False,
                                                                 scaleanchor="x", scaleratio=1),
        legend=dict(orientation="h", y=0.01, x=0.99, xanchor="right", bgcolor="rgba(10,18,38,0.7)",
                    font=dict(size=10, color=MUTED)),
        annotations=[dict(text=hud, xref="paper", yref="paper", x=0.01, y=0.995, showarrow=False,
                          xanchor="left", yanchor="bottom", font=dict(size=11, color=ACCENT))],
        updatemenus=[dict(type="buttons", showactive=False, x=0.99, y=1.07, xanchor="right", direction="left",
                          bgcolor="#13244a", bordercolor=ACCENT, font=dict(color="#e2e8f0"),
                          buttons=[dict(label="▶ Drive", method="animate", args=[None, play]),
                                   dict(label="⏸ Pause", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=0, pad=dict(t=8), bgcolor="#13244a", bordercolor=GRID, activebgcolor=ACCENT,
                      font=dict(color=MUTED, size=9), currentvalue=dict(prefix="Clock (h): ", font=dict(color=ACCENT)),
                      steps=[dict(label=f"{t:.1f}", method="animate",
                                  args=[[str(f)], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
                             for f, t in enumerate(times)])],
    )
    return dict(data=data + tr0, layout=layout, frames=frames)


# ----------------------------------------------------------------------------- 3D map
def map3d_figure(inst, res, speed: float, svc_min: float, height_mode: str = "flat",
                 vehicle: int | None = None, palette=None, n_frames: int = 80, frame_ms: int = 90) -> dict:
    """height_mode: 'flat' (routes on the ground), 'load' (z = load still on board),
    'time' (z = clock). vehicle (1-based) highlights and animates one vehicle; None = all."""
    xy = _xy(inst)
    speed = speed if speed > 0 else 1.0
    svc_h = max(0.0, svc_min) / 60.0
    b = _bounds(xy, 0.04)
    span = max(b[1] - b[0], b[3] - b[2])
    dem = {k: inst.demands[k] for k in range(inst.n_nodes)}
    maxd = max(dem[k] for k in range(1, inst.n_nodes)) or 1
    pal = palette or ["#22d3ee"]
    col = lambda k: pal[k % len(pal)]

    routes = {}
    zmax = 1.0
    for k in range(len(res.routes)):
        seq = _seq(inst, res, k)
        legs, arrive, T = _timeline(xy, seq, speed, svc_h)
        if height_mode == "load":
            onboard, z = res.route_details[k]["load"], []
            for i, c in enumerate(seq):
                z.append(onboard)
                onboard -= dem[c] if 0 < i < len(seq) - 1 else 0
            z[-1] = 0
        elif height_mode == "time":
            z = [0.0] + [arrive[i] for i in range(1, len(seq) - 1)] + [T]
        else:
            z = [0.0] * len(seq)
        routes[k] = (seq, z, legs, T)
        zmax = max(zmax, max(z))
    if height_mode == "flat":
        zmax = maxd * 2.0
    pillar_scale = (0.35 * zmax / maxd) if height_mode != "flat" else 1.0

    data = []
    # ground plane
    gx = [b[0], b[1]]
    gy = [b[2], b[3]]
    data.append(dict(type="surface", x=gx, y=gy, z=[[0, 0], [0, 0]], showscale=False, hoverinfo="skip",
                     colorscale=[[0, "#0d1a38"], [1, "#0d1a38"]], opacity=1.0, name="ground"))
    # ground grid
    gxl, gyl, gzl = [], [], []
    for i in range(13):
        x = b[0] + (b[1] - b[0]) * i / 12
        y = b[2] + (b[3] - b[2]) * i / 12
        gxl += [x, x, None, b[0], b[1], None]
        gyl += [b[2], b[3], None, y, y, None]
        gzl += [0, 0, None, 0, 0, None]
    data.append(dict(type="scatter3d", x=gxl, y=gyl, z=gzl, mode="lines", line=dict(color=GRID, width=2),
                     hoverinfo="skip", showlegend=False))
    # demand pillars (one trace with None breaks)
    px_, py_, pz_ = [], [], []
    for k in range(1, inst.n_nodes):
        x, y = xy[k]
        px_ += [x, x, None]
        py_ += [y, y, None]
        pz_ += [0, dem[k] * pillar_scale, None]
    data.append(dict(type="scatter3d", x=px_, y=py_, z=pz_, mode="lines",
                     line=dict(color="#3b5b9a", width=4), hoverinfo="skip", name="Demand pillars"))
    data.append(dict(type="scatter3d", x=[p[0] for p in xy[1:]], y=[p[1] for p in xy[1:]],
                     z=[dem[k] * pillar_scale for k in range(1, inst.n_nodes)], mode="markers",
                     marker=dict(size=2.5, color="#93c5fd"),
                     text=[f"Node {inst.node_ids[k]} · demand {dem[k]}" for k in range(1, inst.n_nodes)],
                     hoverinfo="text", showlegend=False))
    # routes
    for k, (seq, z, legs, T) in routes.items():
        hi = vehicle is None or k == vehicle - 1
        if vehicle is not None and not hi:
            c, w, op = STREET, 2, 0.55
        else:
            c, w, op = col(k), (7 if vehicle is not None else 3.5), 1.0
        zlab = {"load": "on board", "time": "clock h"}.get(height_mode)
        hov = [f"<b>Vehicle {k + 1}</b> · node {inst.node_ids[n]}" + (f"<br>{zlab} {zz:.1f}" if zlab else "")
               for n, zz in zip(seq, z)]
        data.append(dict(type="scatter3d", x=[xy[n][0] for n in seq], y=[xy[n][1] for n in seq], z=z,
                         mode="lines", line=dict(color=c, width=w), opacity=op, text=hov, hoverinfo="text",
                         name=f"V{k + 1}", showlegend=bool(vehicle is None and k < 12) or (vehicle == k + 1)))
    # depot tower
    dx, dy = xy[0]
    data.append(dict(type="scatter3d", x=[dx, dx], y=[dy, dy], z=[0, zmax * 0.9], mode="lines",
                     line=dict(color=ACCENT, width=8), hoverinfo="skip", showlegend=False))
    data.append(dict(type="scatter3d", x=[dx], y=[dy], z=[zmax * 0.9], mode="markers+text",
                     marker=dict(size=7, color=ACCENT, symbol="diamond"), text=["DEPOT"],
                     textfont=dict(color=ACCENT, size=11), textposition="top center",
                     hovertext=f"Depot {inst.depot_id}", hoverinfo="text", name="Depot"))

    zt = {"flat": "", "load": "load on board", "time": "clock (h)"}[height_mode]
    scene = dict(
        xaxis=dict(visible=False, range=[b[0], b[1]]), yaxis=dict(visible=False, range=[b[2], b[3]]),
        zaxis=dict(visible=height_mode != "flat", title=dict(text=zt, font=dict(color=MUTED)),
                   range=[0, zmax * 1.05], color=MUTED, gridcolor=GRID, backgroundcolor=BG, showbackground=False),
        aspectmode="manual", aspectratio=dict(x=(b[1] - b[0]) / span * 1.6, y=(b[3] - b[2]) / span * 1.6, z=0.55),
        camera=dict(eye=dict(x=-1.25, y=-1.75, z=1.05), center=dict(x=0, y=0, z=-0.18), up=dict(x=0, y=0, z=1)), bgcolor=BG)
    title = {"flat": "3D map · pillar height = customer demand",
             "load": "3D map · route height = load still on board (falls at each delivery)",
             "time": "3D map · route height = clock (h): later stops are higher"}[height_mode]
    layout = dict(height=720, paper_bgcolor=BG, font=FONT, scene=scene, margin=dict(l=0, r=0, t=50, b=0),
                  title=dict(text=title, x=0.01, font=dict(size=14)),
                  legend=dict(bgcolor="rgba(10,18,38,0.7)", font=dict(size=10, color=MUTED), x=0.99, xanchor="right"),
                  hoverlabel=dict(bgcolor="#0f1d3d", bordercolor=ACCENT, font=dict(color="#e2e8f0")))
    fig = dict(data=data, layout=layout)

    # animated vehicle (only when one vehicle is selected)
    if vehicle is not None:
        seq, z, legs, T = routes[vehicle - 1]
        starts = [l[0] for l in legs]

        def at(t):
            if t >= T:
                return xy[0][0], xy[0][1], z[-1]
            i = 0
            while i + 1 < len(legs) and starts[i + 1] <= t:
                i += 1
            t0, t1, a, bb, _ = legs[i]
            f = 1.0 if t >= t1 else (0.0 if t1 <= t0 else (t - t0) / (t1 - t0))
            return (xy[a][0] + f * (xy[bb][0] - xy[a][0]), xy[a][1] + f * (xy[bb][1] - xy[a][1]),
                    z[i] + f * (z[i + 1] - z[i]))

        def tr(t):
            x, y, zz = at(t)
            return dict(type="scatter3d", x=[x], y=[y], z=[zz], mode="markers",
                        marker=dict(size=9, color=ACCENT, symbol="circle", line=dict(width=2, color="#ecfeff")),
                        hovertext=f"Vehicle {vehicle} · {_fmt_h(t)}", hoverinfo="text", name=f"Vehicle {vehicle}")

        times = [T * f / (n_frames - 1) for f in range(n_frames)]
        data.append(tr(0.0))
        vid = len(data) - 1
        fig["frames"] = [dict(data=[tr(t)], traces=[vid], name=str(f),
                              layout=dict(title=dict(text=f"{title} · Vehicle {vehicle} · clock {_fmt_h(t)}")))
                         for f, t in enumerate(times)]
        play = dict(frame=dict(duration=frame_ms, redraw=True), fromcurrent=True, transition=dict(duration=0),
                    mode="immediate")
        layout["updatemenus"] = [dict(type="buttons", showactive=False, x=0.01, y=0.02, xanchor="left",
                                      yanchor="bottom", direction="left", bgcolor="#13244a", bordercolor=ACCENT,
                                      font=dict(color="#e2e8f0"),
                                      buttons=[dict(label="▶ Drive", method="animate", args=[None, play]),
                                               dict(label="⏸ Pause", method="animate",
                                                    args=[[None], dict(frame=dict(duration=0, redraw=False),
                                                                       mode="immediate")])])]
    return fig
