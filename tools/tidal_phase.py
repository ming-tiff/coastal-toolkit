# Tidal phases — pick spring flood / spring ebb / neap flood / neap ebb from MIKE dfsu water level
#
# Steps
#  1. Insert one .dfsu (HD result) per monsoon / run  — or a water level CSV (Time, WL_m)
#  2. Choose the point (type lon/lat or click the mesh map) → nearest mesh element
#  3. Water level graph per monsoon → click the graph to set each phase (optionally snapped to mid-tide);
#     "Auto-pick" gives a starting point: spring day = largest daily range, neap day = smallest
#  4. Table with the time step of every phase → CSV; graphs → PNG
#
# Phase definition (same as M5 / A1 notebooks): the moment the water level passes half-way on a rising (flood)
# or falling (ebb) tide.

import hashlib
import io
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

st.title("🌊 Tidal phases — time steps from dfsu")
st.caption("Insert dfsu → choose point → water level graph → click spring/neap flood/ebb → time steps → CSV & PNG")

ss = st.session_state
PHASES = ["Spring_Flood", "Spring_Ebb", "Neap_Flood", "Neap_Ebb"]
LABEL = {p: p.replace("_", " ") for p in PHASES}
STYLE = {"Spring_Flood": ("#257de0", "triangle-up", "^"), "Spring_Ebb": ("#f47230", "triangle-down", "v"),
         "Neap_Flood": ("#00b894", "triangle-up", "^"), "Neap_Ebb": ("#f2a600", "triangle-down", "v")}
NAMES = {"NEM": "Northeast monsoon (NEM)", "IM": "Inter-monsoon (IM)", "SWM": "Southwest monsoon (SWM)"}
INK, MUTED, GRID, LINE_C = "#191919", "#666666", "#e6e6e6", "#4a5a6a"
ss.setdefault("tp_phases", {})     # {season: {phase: Timestamp}}
ss.setdefault("tp_ver", {})        # chart key version per season (resets the click selection)
ss.setdefault("tp_next", {})       # phase to select next per season
ss.setdefault("tp_map_ver", 0)


# ----------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------
def save_upload(up):
    data = up.getvalue()
    path = Path(tempfile.gettempdir()) / f"tp_{hashlib.md5(data).hexdigest()[:12]}_{Path(up.name).name}"
    if not path.exists():
        path.write_bytes(data)
    return str(path)


@st.cache_resource(show_spinner="Opening dfsu…", max_entries=6)
def open_dfsu(path):
    import mikeio
    return mikeio.open(path)


@st.cache_data(show_spinner="Reading mesh…", max_entries=6)
def mesh_info(path):
    hd = open_dfsu(path)
    g = hd.geometry
    return {"xy": np.asarray(g.element_coordinates)[:, :2], "proj": g.projection_string,
            "is_geo": bool(g.is_geo), "items": [i.name for i in hd.items], "n_el": int(g.n_elements),
            "time": pd.DatetimeIndex(hd.time)}


def mesh_crs(info, epsg_override):
    from pyproj import CRS
    if epsg_override:
        return CRS.from_user_input(f"EPSG:{epsg_override}" if str(epsg_override).isdigit() else epsg_override)
    if info["is_geo"]:
        return CRS.from_epsg(4326)
    return CRS.from_wkt(info["proj"])


@st.cache_data(show_spinner="Reading water level at the point…", max_entries=12)
def extract_wl(path, item, x, y):
    hd = open_dfsu(path)
    el = int(np.atleast_1d(hd.geometry.find_index(x=x, y=y))[0])
    ds = hd.read(items=[item], elements=[el])
    s = pd.Series(np.asarray(ds[0].to_numpy(), float).ravel(), index=pd.DatetimeIndex(hd.time), name="WL_m")
    ex, ey = np.asarray(hd.geometry.element_coordinates)[el, :2]
    return s, el, float(ex), float(ey)


@st.cache_data(show_spinner="Reading CSV…")
def read_wl_csv(data: bytes):
    df = pd.read_csv(io.BytesIO(data))
    tcol = next((c for c in df.columns if "time" in c.lower() or "date" in c.lower()), df.columns[0])
    vcol = next((c for c in df.columns if c != tcol and pd.api.types.is_numeric_dtype(df[c])), None)
    if vcol is None:
        raise ValueError("No numeric water level column found.")
    return pd.Series(df[vcol].values.astype(float), index=pd.to_datetime(df[tcol]), name="WL_m").sort_index()


def limbs_of(s):
    """Rising/falling limbs between successive low and high waters: list of (i0, i1)."""
    from scipy.signal import find_peaks
    w = s.values
    prom = max(0.02, 0.05 * float(np.nanmax(w) - np.nanmin(w)))
    hi, _ = find_peaks(w, prominence=prom)
    lo, _ = find_peaks(-w, prominence=prom)
    turns = sorted([(i, "H") for i in hi] + [(i, "L") for i in lo])
    return [(i0, i1) for (i0, k0), (i1, k1) in zip(turns[:-1], turns[1:]) if k0 != k1]


def half_point(s, i0, i1):
    w = s.values
    seg = np.arange(i0, i1 + 1)
    return s.index[seg[np.argmin(np.abs(w[seg] - (w[i0] + w[i1]) / 2))]]


def snap_to_mid_tide(s, t, flood):
    """Half-way point of the rising (flood) or falling (ebb) tide nearest to time t."""
    w = s.values
    limbs = [(i0, i1) for i0, i1 in limbs_of(s) if (w[i1] > w[i0]) == flood]
    if not limbs:
        return t
    gap = lambda l: pd.Timedelta(0) if s.index[l[0]] <= t <= s.index[l[1]] else \
        min(abs(t - s.index[l[0]]), abs(t - s.index[l[1]]))
    i0, i1 = min(limbs, key=gap)
    return half_point(s, i0, i1)


def daily_range(s):
    days = s.groupby(s.index.date)
    rng = days.agg(lambda x: x.max() - x.min())
    full = days.size() >= days.size().max() * 0.9
    return rng, full


def auto_pick(s, warmup_days):
    """Spring day = largest daily range, neap day = smallest (after warm-up); mid-tide on the largest limb."""
    df = s[s.index >= s.index[0] + pd.Timedelta(days=warmup_days)]
    rng, full = daily_range(df)
    rng = rng[full]
    if rng.empty:
        raise ValueError("Not enough full days after the warm-up.")
    spring, neap = rng.idxmax(), rng.idxmin()
    w = df.values
    limbs = limbs_of(df)
    out = {}
    for p in PHASES:
        day = spring if p.startswith("Spring") else neap
        up = p.endswith("Flood")
        c = [(abs(w[i1] - w[i0]), i0, i1) for i0, i1 in limbs
             if (w[i1] > w[i0]) == up and df.index[(i0 + i1) // 2].date() == day]
        if c:
            _, i0, i1 = max(c)
            out[p] = half_point(df, i0, i1)
    return out


def step_of(s, t):
    return int(s.index.get_indexer([t], method="nearest")[0])


def phase_table(season, s, phases, el):
    rng, _ = daily_range(s)
    rows = []
    for p in PHASES:
        if p not in phases:
            continue
        t = phases[p]
        k = step_of(s, t)
        rows.append({"Monsoon": season, "Phase": p, "Time": s.index[k], "Timestep": k,
                     "Hours_from_start": round((s.index[k] - s.index[0]).total_seconds() / 3600, 3),
                     "WL_m": round(float(s.iloc[k]), 3), "Day": s.index[k].date(),
                     "Daily_tidal_range_m": round(float(rng.loc[s.index[k].date()]), 3),
                     "Element": el})
    return pd.DataFrame(rows)


# ---- matplotlib panel (same look as the M5 notebook) ----------------------------------
def mpl_panel(ax, s, t, season, warmup_days):
    rng, _ = daily_range(s)
    days = {}
    for p, tm in t.items():
        days.setdefault(tm.date(), set()).add("Spring" if p.startswith("Spring") else "Neap")
    for day, kinds in sorted(days.items()):
        d0 = pd.Timestamp(day)
        d1 = d0 + pd.Timedelta(days=1)
        ax.axvspan(d0, d1, color="#f3f6fa", zorder=0)
        ax.text(d0 + (d1 - d0) / 2, 0.97, " and ".join(sorted(kinds, reverse=True)) +
                f" phases\n{d0:%d %b}, range {rng.loc[day]:.2f} m", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7.5, color=MUTED)
    ax.plot(s.index, s.values, color=LINE_C, lw=1.2, zorder=2)
    ax.axhline(0, color=MUTED, lw=0.6, ls=(0, (3, 3)), zorder=1)
    if warmup_days > 0:
        ax.axvspan(s.index[0], s.index[0] + pd.Timedelta(days=warmup_days), color="#fafafa", zorder=0)
        ax.text(s.index[0] + pd.Timedelta(days=warmup_days / 2), 0.04, "warm-up", transform=ax.get_xaxis_transform(),
                ha="center", fontsize=7, color=MUTED)
    for p in PHASES:
        if p not in t:
            continue
        c, _, m = STYLE[p]
        k = step_of(s, t[p])
        tm, wl = s.index[k], float(s.iloc[k])
        ax.scatter([tm], [wl], s=62, marker=m, color=c, edgecolor="white", lw=1.4, zorder=5)
        up = p.endswith("Flood")
        dx = (-34 if up else 34) if p.startswith("Spring") else (-34 if up else 34)
        ax.annotate(f"{LABEL[p]}\n{tm:%d %b %H:%M} · step {k}\n{wl:+.2f} m", (tm, wl),
                    xytext=(dx, 30 if up else -30), textcoords="offset points", ha="center", va="center",
                    fontsize=7, color=INK, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=c, lw=0.8),
                    arrowprops=dict(arrowstyle="-", color=c, lw=0.8), zorder=6)
    ax.set_title(NAMES.get(season, season), loc="left", fontsize=10.5, weight="bold", color=INK)
    ax.set_ylabel("Water level (m)", fontsize=8.5, color=INK)
    lim = max(abs(s.min()), abs(s.max())) * 1.5
    ax.set_ylim(-lim, lim)
    ax.set_xlim(s.index[0], s.index[-1])
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.tick_params(labelsize=7.5, colors=MUTED, length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#cccccc")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))


def legend_handles():
    return [Line2D([], [], marker=STYLE[p][2], ls="", markersize=8, markerfacecolor=STYLE[p][0],
                   markeredgecolor="white", label=LABEL[p]) for p in PHASES] + \
           [Line2D([], [], color=LINE_C, lw=1.2, label="Water level at the point")]


def png_of(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


# ----------------------------------------------------------------------------------
# Step 1 — data
# ----------------------------------------------------------------------------------
with st.container(border=True):
    st.markdown("#### ① Insert model results")
    a, b = st.columns([1, 2], gap="large")
    seasons = [x.strip() for x in a.text_input("Monsoons / runs (comma-separated)", "NEM, IM, SWM").split(",")
               if x.strip()]
    source = a.radio("Data source", ["Upload .dfsu", "Local file path", "Water level CSV"],
                     help="Large dfsu files: run the app on your own PC and use 'Local file path'. "
                          "Water level CSV = Time + water level columns (e.g. Water_level_ADCP_NEM.csv from M5).")
    warmup = a.number_input("Warm-up days (ignored by auto-pick, shaded on the graph)", 0.0, 30.0, 3.0, 0.5)
    files, csv_series = {}, {}
    with b:
        cols = st.columns(min(len(seasons), 3) or 1)
        for k, sname in enumerate(seasons):
            with cols[k % len(cols)]:
                if source == "Upload .dfsu":
                    up = st.file_uploader(f"{sname} — .dfsu", type=["dfsu"], key=f"tp_up_{sname}")
                    if up:
                        files[sname] = save_upload(up)
                elif source == "Local file path":
                    pth = st.text_input(f"{sname} — path to .dfsu", key=f"tp_path_{sname}",
                                        placeholder=rf"D:\Mike\Result\{sname}_HD.dfsu").strip().strip('"')
                    if pth:
                        if Path(pth).exists():
                            files[sname] = pth
                        else:
                            st.error("File not found.")
                else:
                    up = st.file_uploader(f"{sname} — water level CSV", type=["csv"], key=f"tp_csv_{sname}")
                    if up:
                        try:
                            csv_series[sname] = read_wl_csv(up.getvalue())
                        except Exception as e:
                            st.error(f"{up.name}: {e}")
    if not files and not csv_series:
        st.info("Insert at least one file to continue. Each monsoon gets its own graph and phases.")
        st.stop()
    if source == "Upload .dfsu":
        st.caption("Uploads are limited by the server memory; for multi-GB HD files run the app locally "
                   "(`streamlit run streamlit_app.py`) and use **Local file path**.")

# ----------------------------------------------------------------------------------
# Step 2 — point
# ----------------------------------------------------------------------------------
series, elements = {}, {}
if files:
    first = files[next(iter(files))]
    try:
        info = mesh_info(first)
    except Exception as e:
        st.error(f"Could not open the dfsu: {e}")
        st.stop()
    with st.container(border=True):
        st.markdown("#### ② Choose the point")
        # apply a map click from the previous run before the number inputs are drawn
        if "tp_pending" in ss:
            ss.tp_lon, ss.tp_lat = ss.pop("tp_pending")
        ss.setdefault("tp_lon", 104.147536)
        ss.setdefault("tp_lat", 2.815948)
        a, b = st.columns([1, 2], gap="large")
        with a:
            lon = st.number_input("Longitude", -180.0, 360.0, key="tp_lon", format="%.6f")
            lat = st.number_input("Latitude", -90.0, 90.0, key="tp_lat", format="%.6f")
            try:
                crs_auto = mesh_crs(info, None)
                crs_txt = crs_auto.name + (f" (EPSG:{crs_auto.to_epsg()})" if crs_auto.to_epsg() else "")
            except Exception:
                crs_auto, crs_txt = None, "not recognised"
            st.caption(f"Mesh coordinate system: **{crs_txt}**")
            override = st.text_input("Override mesh EPSG (only if the above is wrong)", "",
                                     placeholder="e.g. 32648 = UTM 48N, 4326 = lon/lat")
            try:
                crs = mesh_crs(info, override.strip()) if override.strip() else crs_auto
                if crs is None:
                    raise ValueError("enter the mesh EPSG code")
            except Exception as e:
                st.error(f"Mesh coordinate system: {e}")
                st.stop()
            from pyproj import Transformer
            to_mesh = Transformer.from_crs(4326, crs, always_xy=True)
            to_ll = Transformer.from_crs(crs, 4326, always_xy=True)
            px, py = to_mesh.transform(lon, lat)
            item_opts = info["items"]
            default_item = next((i for i, n in enumerate(item_opts)
                                 if any(k in n.lower() for k in ("surface elevation", "water level"))), 0)
            item = st.selectbox("Water level item", item_opts, index=default_item)
        with b:
            xy = info["xy"]
            sel = xy if len(xy) <= 25000 else xy[np.random.default_rng(0).choice(len(xy), 25000, replace=False)]
            mlon, mlat = to_ll.transform(sel[:, 0], sel[:, 1])
            fig = go.Figure()
            fig.add_trace(go.Scattermap(lon=mlon, lat=mlat, mode="markers", name="Mesh elements",
                                        marker=dict(size=4, color="#2878B5", opacity=0.45),
                                        hovertemplate="%{lat:.5f}, %{lon:.5f}<extra>click to select</extra>"))
            fig.add_trace(go.Scattermap(lon=[lon], lat=[lat], mode="markers", name="Selected point",
                                        marker=dict(size=16, color="#e6194b"), hoverinfo="skip"))
            fig.update_layout(map=dict(style="open-street-map", center=dict(lon=lon, lat=lat), zoom=10),
                              height=380, margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
            ev = st.plotly_chart(fig, on_select="rerun", selection_mode="points", width="stretch",
                                 key=f"tp_map_{ss.tp_map_ver}")
            if ev and ev.selection and ev.selection.points:
                pnt = ev.selection.points[0]
                if pnt.get("curve_number", 0) == 0:
                    ss.tp_pending = (float(pnt["lon"]), float(pnt["lat"]))
                    ss.tp_map_ver += 1
                    st.rerun()
            st.caption("Click a mesh element on the map to use it, or type the coordinates.")

        for sname, path in files.items():
            try:
                s, el, ex, ey = extract_wl(path, item, float(px), float(py))
            except Exception as e:
                st.error(f"{sname}: could not read the water level at this point ({e}). Is the point inside the mesh?")
                continue
            series[sname], elements[sname] = s, el
            elon, elat = to_ll.transform(ex, ey)
            dist = float(np.hypot(ex - px, ey - py)) if not crs.is_geographic else float("nan")
            st.caption(f"**{sname}**: element {el} at {elat:.5f}°N, {elon:.5f}°E"
                       + (f" ({dist:.0f} m from the point)" if np.isfinite(dist) else "")
                       + f" · {len(s):,} time steps, {s.index[0]:%d %b %Y %H:%M} → {s.index[-1]:%d %b %Y %H:%M}")
for sname, s in csv_series.items():
    series[sname], elements[sname] = s, ""

if not series:
    st.stop()

# ----------------------------------------------------------------------------------
# Step 3 — pick the phases on the graph
# ----------------------------------------------------------------------------------
with st.container(border=True):
    st.markdown("#### ③ Choose the four tidal phases")
    a, b = st.columns([2, 1])
    a.markdown("Choose the phase on the left, then **click the water level line** at that moment. "
               "The next phase is selected automatically.")
    snap = b.checkbox("Snap the click to mid-tide", True,
                      help="Moves the click to the half-way point of the nearest rising tide (flood) or falling "
                           "tide (ebb), as in the M5/A1 method. Untick to use the exact time step you click.")
    tabs = st.tabs([f"{NAMES.get(sn, sn)}" for sn in series])
    for tab, (sname, s) in zip(tabs, series.items()):
        with tab:
            ph = ss.tp_phases.setdefault(sname, {})
            ss.tp_ver.setdefault(sname, 0)
            rkey = f"tp_radio_{sname}"
            if sname in ss.tp_next:
                ss[rkey] = ss.tp_next.pop(sname)
            left, right = st.columns([1, 4], gap="medium")
            with left:
                fmt = lambda p, ph=ph: f"{LABEL[p]}  ✓" if p in ph else LABEL[p]
                current = st.radio("Phase to set", PHASES, key=rkey, format_func=fmt)
                if st.button("✨ Auto-pick all four", key=f"tp_auto_{sname}", width="stretch",
                             help="Spring day = largest daily range, neap day = smallest (after the warm-up); "
                                  "each phase = mid-tide of the largest rising/falling tide of that day."):
                    try:
                        ph.update(auto_pick(s, warmup))
                        ss.tp_ver[sname] += 1
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))
                if st.button("↺ Clear phases", key=f"tp_clear_{sname}", width="stretch"):
                    ss.tp_phases[sname] = {}
                    ss.tp_next[sname] = PHASES[0]
                    ss.tp_ver[sname] += 1
                    st.rerun()
                if ph:
                    for p in PHASES:
                        if p in ph:
                            k = step_of(s, ph[p])
                            st.markdown(f"<span style='color:{STYLE[p][0]}'>●</span> **{LABEL[p]}**  \n"
                                        f"{s.index[k]:%d %b %Y %H:%M} · step **{k}**", unsafe_allow_html=True)
            with right:
                rng, _ = daily_range(s)
                fig = go.Figure()
                steps = np.arange(len(s))
                fig.add_trace(go.Scatter(
                    x=s.index, y=s.values, mode="lines+markers", name="Water level",
                    line=dict(color=LINE_C, width=1.3), marker=dict(size=4, color=LINE_C, opacity=0.35),
                    customdata=np.stack([steps, [rng.loc[d] for d in s.index.date]], axis=1),
                    hovertemplate="%{x|%d %b %Y %H:%M}<br>step %{customdata[0]}<br>WL %{y:.3f} m"
                                  "<br>daily range %{customdata[1]:.2f} m<extra>click to set " + LABEL[current] + "</extra>"))
                for p in PHASES:
                    if p in ph:
                        k = step_of(s, ph[p])
                        c, msym, _ = STYLE[p]
                        fig.add_trace(go.Scatter(x=[s.index[k]], y=[s.iloc[k]], mode="markers+text", name=LABEL[p],
                                                 marker=dict(size=15, symbol=msym, color=c, line=dict(color="white", width=1.5)),
                                                 text=[LABEL[p]], textposition="top center" if p.endswith("Flood") else "bottom center",
                                                 textfont=dict(color=c, size=11), hoverinfo="skip"))
                        fig.add_vrect(x0=pd.Timestamp(s.index[k].date()), x1=pd.Timestamp(s.index[k].date()) + pd.Timedelta(days=1),
                                      fillcolor="#eef3fa", opacity=0.6, line_width=0, layer="below")
                if warmup > 0:
                    fig.add_vrect(x0=s.index[0], x1=s.index[0] + pd.Timedelta(days=warmup), fillcolor="#f2f2f2",
                                  opacity=0.6, line_width=0, layer="below", annotation_text="warm-up",
                                  annotation_position="bottom left")
                fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), hovermode="closest",
                                  yaxis_title="Water level (m)", legend=dict(orientation="h", y=1.08),
                                  clickmode="event+select")
                fig.update_xaxes(rangeslider_visible=True, rangeslider_thickness=0.07)
                ev = st.plotly_chart(fig, on_select="rerun", selection_mode="points", width="stretch",
                                     key=f"tp_chart_{sname}_{ss.tp_ver[sname]}")
                if ev and ev.selection and ev.selection.points:
                    pnt = next((q for q in ev.selection.points if q.get("curve_number", 0) == 0), ev.selection.points[0])
                    t_click = pd.Timestamp(pnt["x"])
                    t_set = snap_to_mid_tide(s, t_click, current.endswith("Flood")) if snap else t_click
                    ph[current] = s.index[step_of(s, t_set)]
                    todo = [p for p in PHASES if p not in ph]
                    ss.tp_next[sname] = todo[0] if todo else current
                    ss.tp_ver[sname] += 1
                    st.rerun()

# ----------------------------------------------------------------------------------
# Step 4 — results & export
# ----------------------------------------------------------------------------------
with st.container(border=True):
    st.markdown("#### ④ Time steps & export")
    tables = [phase_table(sn, s, ss.tp_phases.get(sn, {}), elements[sn]) for sn, s in series.items()]
    tab_all = pd.concat([t for t in tables if len(t)], ignore_index=True) if any(len(t) for t in tables) else pd.DataFrame()
    if tab_all.empty:
        st.info("No phases chosen yet — click the graph or use ✨ Auto-pick.")
        st.stop()
    st.dataframe(tab_all, width="stretch", hide_index=True,
                 column_config={"Time": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm"),
                                "Timestep": st.column_config.NumberColumn(help="0-based index of the dfsu time step")})
    missing = [f"{sn}: {', '.join(LABEL[p] for p in PHASES if p not in ss.tp_phases.get(sn, {}))}"
               for sn in series if len(ss.tp_phases.get(sn, {})) < 4]
    if missing:
        st.caption("Still to choose — " + " · ".join(missing))

    wl_all = pd.concat([s.rename("WL_m").to_frame().assign(Monsoon=sn, Timestep=np.arange(len(s)))
                        for sn, s in series.items()]).reset_index(names="Time")[["Monsoon", "Time", "Timestep", "WL_m"]]
    with st.spinner("Drawing figures…"):
        have = [sn for sn in series if ss.tp_phases.get(sn)]
        fig, axs = plt.subplots(len(have), 1, figsize=(12, 3.7 * len(have)), constrained_layout=True, squeeze=False)
        for ax, sn in zip(axs[:, 0], have):
            mpl_panel(ax, series[sn], ss.tp_phases[sn], sn, warmup)
        fig.legend(handles=legend_handles(), loc="lower center", ncol=5, fontsize=8.5, frameon=False,
                   bbox_to_anchor=(0.5, -0.03 if len(have) > 1 else -0.1))
        fig.suptitle("Water level at the point and the four tidal phases", fontsize=12.5, weight="bold", color=INK)
        combined = png_of(fig)
        singles = {}
        for sn in have:
            f1, ax = plt.subplots(figsize=(12, 4.2), constrained_layout=True)
            mpl_panel(ax, series[sn], ss.tp_phases[sn], sn, warmup)
            f1.legend(handles=legend_handles(), loc="lower center", ncol=5, fontsize=8.5, frameon=False,
                      bbox_to_anchor=(0.5, -0.1))
            singles[sn] = png_of(f1)

    c = st.columns(3)
    c[0].download_button("📄 Phase time steps (CSV)", tab_all.to_csv(index=False).encode(), "Tidal_phase_times.csv",
                         "text/csv", type="primary", width="stretch")
    c[1].download_button("🖼️ Graph — all monsoons (PNG)", combined, "Tidal_phases_water_level.png", "image/png",
                         type="primary", width="stretch")
    c[2].download_button("📈 Water level series (CSV)", wl_all.to_csv(index=False).encode(),
                         "Water_level_at_point.csv", "text/csv", width="stretch")
    pcols = st.columns(len(singles) or 1)
    for col, (sn, png) in zip(pcols, singles.items()):
        col.download_button(f"🖼️ {sn} graph (PNG)", png, f"Tidal_phases_water_level_{sn}.png", "image/png",
                            width="stretch", key=f"tp_png_{sn}")
    with st.expander("Preview of the exported figure", expanded=True):
        st.image(combined, width="stretch")
