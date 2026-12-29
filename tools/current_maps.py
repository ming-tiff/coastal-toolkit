# Current maps — current speed + direction vectors for every tidal phase and monsoon
#
# Steps
#  1. Insert the Currents_<MONSOON>_<PHASE>.csv files (made on your PC with scripts/extract_currents.py:
#     Lon, Lat, U, V [, Speed, Direction]; first line "# Monsoon=…; Phase=…; Time=…; Timestep=…")
#  2. Map settings (area, basemap, colours, arrows, title)
#  3. Generate maps → one map per file, titled "<phase> — <monsoon>" + overview of all maps → PNG / ZIP

import hashlib
import io
import re
import zipfile

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

st.title("🌀 Current maps — speed & direction per tidal phase")
st.caption("Insert current CSVs (one per monsoon and tidal phase) → map settings → generate maps → export PNG")

ss = st.session_state
PHASES = ["Spring_Flood", "Spring_Ebb", "Neap_Flood", "Neap_Ebb"]
MONSOON_NAMES = {"NEM": "Northeast Monsoon (NEM)", "IM": "Inter-Monsoon (IM)", "SWM": "Southwest Monsoon (SWM)"}
R_EARTH = 6378137.0
BASEMAPS = {
    "Esri Light Gray": ("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
                        "Basemap © Esri, HERE, Garmin, OpenStreetMap contributors"),
    "Esri Ocean": ("https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{z}/{y}/{x}",
                   "© Esri, GEBCO, NOAA, Garmin"),
    "Esri Satellite": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                       "Imagery © Esri, Maxar, Earthstar Geographics"),
    "OpenStreetMap": ("https://tile.openstreetmap.org/{z}/{x}/{y}.png", "© OpenStreetMap contributors"),
    "None (plain)": (None, ""),
}


# ----------------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------------
@st.cache_data(show_spinner="Reading current CSV…", max_entries=64)
def read_current_csv(data: bytes, name: str):
    first = data[:400].decode("latin-1").splitlines()[0] if data else ""
    meta = {}
    if first.startswith("#"):
        for part in first[1:].split(";"):
            if "=" in part:
                k, v = part.split("=", 1)
                meta[k.strip().lower()] = v.strip()
    if "monsoon" not in meta or "phase" not in meta:   # fall back on the file name Currents_NEM_Spring_Flood.csv
        m = re.search(r"(?i)currents?_(.+?)_((?:spring|neap)_(?:flood|ebb))", name)
        if m:
            meta.setdefault("monsoon", m.group(1))
            meta.setdefault("phase", "_".join(w.capitalize() for w in m.group(2).split("_")))
    df = pd.read_csv(io.BytesIO(data), comment="#", sep=None, engine="python")
    low = {c.lower().strip(): c for c in df.columns}
    pick = lambda *keys: next((low[k] for k in keys if k in low), None)
    lon, lat = pick("lon", "longitude", "x"), pick("lat", "latitude", "y")
    u, v = pick("u", "u velocity", "u_velocity"), pick("v", "v velocity", "v_velocity")
    spd, dirc = pick("speed", "current speed"), pick("direction", "current direction", "dir")
    if lon is None or lat is None:
        raise ValueError("needs Lon and Lat columns")
    out = pd.DataFrame({"Lon": df[lon].astype(float), "Lat": df[lat].astype(float)})
    if u is not None and v is not None:
        out["U"], out["V"] = df[u].astype(float), df[v].astype(float)
    elif spd is not None and dirc is not None:          # direction = towards, clockwise from north
        out["U"] = df[spd] * np.sin(np.radians(df[dirc]))
        out["V"] = df[spd] * np.cos(np.radians(df[dirc]))
    else:
        raise ValueError("needs U and V (or Speed and Direction) columns")
    out = out.dropna()
    out["Speed"] = np.hypot(out["U"], out["V"])
    return out, meta


# ----------------------------------------------------------------------------------
# Map helpers
# ----------------------------------------------------------------------------------
def merc(lat, lon):
    lat = np.clip(np.asarray(lat, float), -85.0, 85.0)
    return R_EARTH * np.radians(lon), R_EARTH * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def inv_merc(x, y):
    return np.degrees(2 * np.arctan(np.exp(np.asarray(y) / R_EARTH)) - np.pi / 2), np.degrees(np.asarray(x) / R_EARTH)


@st.cache_data(show_spinner=False, ttl=7 * 24 * 3600)
def fetch_tile(url):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "Coastal-Data-Prep/1.0 (streamlit)"})
    with urllib.request.urlopen(req, timeout=6) as resp:
        return resp.read()


def basemap_mosaic(style, xmin, xmax, ymin, ymax, target_px=1400):
    from PIL import Image
    url = BASEMAPS[style][0]
    if url is None:
        return None
    world = 2 * np.pi * R_EARTH
    z = int(np.clip(np.floor(np.log2(world / (xmax - xmin) * target_px / 256)), 1, 17))
    while True:
        n = 2 ** z
        tx0, tx1 = int((xmin + world / 2) / world * n), int((xmax + world / 2) / world * n)
        ty0, ty1 = int((world / 2 - ymax) / world * n), int((world / 2 - ymin) / world * n)
        if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) <= 48 or z <= 1:
            break
        z -= 1
    img = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256), (235, 238, 242))
    ok = 0
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            try:
                img.paste(Image.open(io.BytesIO(fetch_tile(url.format(z=z, x=tx, y=ty)))).convert("RGB"),
                          ((tx - tx0) * 256, (ty - ty0) * 256))
                ok += 1
            except Exception:
                if ok == 0:
                    return None
    step = world / n
    return np.asarray(img), (-world / 2 + tx0 * step, -world / 2 + (tx1 + 1) * step,
                             world / 2 - (ty1 + 1) * step, world / 2 - ty0 * step)


def nice(v):
    if v <= 0:
        return 1
    p = 10 ** np.floor(np.log10(v))
    return next(m * p for m in (5, 2, 1, 0.5) if m * p <= v)


def fmt_deg(v, pos, neg, dms, dec):
    h = pos if v >= 0 else neg
    a = abs(v)
    if not dms:
        return f"{a:.{dec}f}°{h}"
    d = int(a)
    m = (a - d) * 60
    s = round((m - int(m)) * 60)
    m = int(m)
    if s == 60:
        s, m = 0, m + 1
    if m == 60:
        m, d = 0, d + 1
    return f"{d}°{m:02d}'{s:02d}\"{h}"


@st.cache_data(show_spinner=False, max_entries=64)
def triangulate(digest, lon, lat, edge_factor):
    """Delaunay triangulation of the mesh points; triangles much longer than the local spacing (land) are masked."""
    from matplotlib.tri import Triangulation
    from scipy.spatial import cKDTree
    x, y = merc(lat, lon)
    tri = Triangulation(x, y)
    d, _ = cKDTree(np.column_stack([x, y])).query(np.column_stack([x, y]), k=2)
    spacing = d[:, 1]
    T = tri.triangles
    P = np.column_stack([x, y])[T]
    edges = np.linalg.norm(P - np.roll(P, 1, axis=1), axis=2).max(axis=1)
    local = spacing[T].max(axis=1)
    return x, y, T, edges > edge_factor * np.maximum(local, 1e-9)


def draw_map(ax, fig, df, digest, extent, o, title, subtitle):
    from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
    from matplotlib.tri import LinearTriInterpolator, Triangulation
    lat0, lat1, lon0, lon1 = extent
    xmin, ymin = merc(lat0, lon0)
    xmax, ymax = merc(lat1, lon1)
    pad = 0.15 * max(lon1 - lon0, lat1 - lat0)
    sub = df[(df.Lon >= lon0 - pad) & (df.Lon <= lon1 + pad) & (df.Lat >= lat0 - pad) & (df.Lat <= lat1 + pad)]
    x, y, T, mask = triangulate(digest + f"{extent}", sub.Lon.values, sub.Lat.values, o["edge_factor"])
    tri = Triangulation(x, y, T)
    tri.set_mask(mask)

    bm = basemap_mosaic(o["basemap"], xmin, xmax, ymin, ymax)
    if bm is not None:
        ax.imshow(bm[0], extent=bm[1], origin="upper", interpolation="bilinear", zorder=0)
    else:
        ax.set_facecolor("#e9e5dc" if o["basemap"] != "None (plain)" else "#efefef")
    levels = np.linspace(0, o["vmax"], o["n_levels"] + 1)
    cf = ax.tricontourf(tri, np.clip(sub.Speed.values, 0, None), levels=levels, cmap=o["cmap"], extend="max",
                        alpha=o["alpha"], zorder=2)

    # vectors on a regular grid (interpolated inside the mesh only)
    nx = o["n_arrows"]
    gx = np.linspace(xmin, xmax, nx + 2)[1:-1]
    ny = max(2, int(round(nx * (ymax - ymin) / (xmax - xmin))))
    gy = np.linspace(ymin, ymax, ny + 2)[1:-1]
    GX, GY = np.meshgrid(gx, gy)
    GU = LinearTriInterpolator(tri, sub.U.values)(GX, GY)
    GV = LinearTriInterpolator(tri, sub.V.values)(GX, GY)
    ok = ~np.ma.getmaskarray(GU) & ~np.ma.getmaskarray(GV)
    GU, GV = np.ma.filled(GU, 0), np.ma.filled(GV, 0)
    sp = np.hypot(GU, GV)
    ok &= sp >= o["min_arrow"]
    spacing = gx[1] - gx[0] if len(gx) > 1 else (xmax - xmin) / 4
    if o["uniform"]:
        GU, GV = np.where(sp > 0, GU / np.maximum(sp, 1e-9), 0), np.where(sp > 0, GV / np.maximum(sp, 1e-9), 0)
        scale = 1 / (0.75 * spacing)
    else:
        scale = o["vmax"] / (0.95 * spacing * o["arrow_len"])   # fastest current ≈ one grid spacing
    q = ax.quiver(GX[ok], GY[ok], GU[ok], GV[ok], angles="xy", scale_units="xy", scale=scale, color=o["arrow_color"],
                  width=0.0022 * o["arrow_width"], headwidth=4, headlength=4.5, headaxislength=4, zorder=4)
    if not o["uniform"]:
        ax.add_patch(FancyBboxPatch((0.74, 0.015), 0.245, 0.06, boxstyle="round,pad=0.005", transform=ax.transAxes,
                                    fc="white", ec="#888", lw=0.6, alpha=0.9, zorder=5))
        ax.quiverkey(q, 0.77, 0.045, o["ref"], f"{o['ref']:g} m/s", labelpos="E", coordinates="axes",
                     fontproperties={"size": 8 if o["title_size"] > 11 else 6.5},
                     color=o["arrow_color"]).set_zorder(6)

    # point of interest
    for p in o["points"]:
        px, py = merc(p["lat"], p["lon"])
        ax.plot(px, py, marker="*", ms=13, color="#e6194b", mec="black", mew=0.8, zorder=7)
        if p["label"]:
            ax.annotate(p["label"], (px, py), xytext=(7, 6), textcoords="offset points", fontsize=8.5,
                        weight="bold", zorder=7,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    loc = matplotlib.ticker.MaxNLocator(4, steps=[1, 2, 2.5, 5, 10])
    lon_t = [v for v in loc.tick_values(lon0, lon1) if lon0 <= v <= lon1]
    lat_t = [v for v in loc.tick_values(lat0, lat1) if lat0 <= v <= lat1]
    dec = max(0, int(-np.floor(np.log10(max(np.diff(lon_t).min() if len(lon_t) > 1 else 1, 1e-3)))))
    ax.set_xticks(merc(0, np.array(lon_t))[0])
    ax.set_xticklabels([fmt_deg(v, "E", "W", o["dms"], dec) for v in lon_t])
    ax.set_yticks(merc(np.array(lat_t), 0)[1])
    ax.set_yticklabels([fmt_deg(v, "N", "S", o["dms"], dec) for v in lat_t], rotation=90, va="center")
    ax.tick_params(labelsize=7.5, length=3)
    ax.grid(color="#777", alpha=0.25, lw=0.5, ls="--")

    # north arrow (top right)
    bb = ax.get_position()
    ratio = (bb.height * fig.get_figheight()) / (bb.width * fig.get_figwidth())
    nx_, ny_, h = 0.94, 0.86, 0.08
    w = h * 0.5 * ratio
    ax.add_patch(Polygon([(nx_, ny_ + h / 2), (nx_ - w / 2, ny_ - h / 2), (nx_, ny_ - h * 0.2)],
                         transform=ax.transAxes, fc="black", ec="black", lw=0.7, zorder=8))
    ax.add_patch(Polygon([(nx_, ny_ + h / 2), (nx_ + w / 2, ny_ - h / 2), (nx_, ny_ - h * 0.2)],
                         transform=ax.transAxes, fc="white", ec="black", lw=0.7, zorder=8))
    ax.text(nx_, ny_ + h / 2 + 0.008, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=10,
            weight="bold", zorder=8)

    # scale bar (bottom left)
    latc = (lat0 + lat1) / 2
    L = nice((xmax - xmin) / 1000 * np.cos(np.radians(latc)) * 0.22)
    Lm = L * 1000 / np.cos(np.radians(latc))
    sx, sy, sh = xmin + 0.04 * (xmax - xmin), ymin + 0.06 * (ymax - ymin), 0.012 * (ymax - ymin)
    ax.add_patch(Rectangle((sx - 0.015 * (xmax - xmin), sy - 2.6 * sh), Lm + 0.06 * (xmax - xmin), 5.6 * sh,
                           fc="white", ec="none", alpha=0.85, zorder=8))
    for k in range(4):
        ax.add_patch(Rectangle((sx + k * Lm / 4, sy), Lm / 4, sh, fc="black" if k % 2 == 0 else "white",
                               ec="black", lw=0.6, zorder=9))
    for f in (0, 0.5, 1):
        ax.text(sx + f * Lm, sy - 0.4 * sh, f"{L * f:g}" + (" km" if f == 1 else ""), ha="center", va="top",
                fontsize=7, zorder=9)

    ax.set_title(title, fontsize=o["title_size"], weight="bold", loc="center", pad=18 if subtitle else 8)
    if subtitle:
        ax.text(0.5, 1.012, subtitle, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, color="#555")
    return cf


def render_single(df, digest, extent, o, title, subtitle):
    lat0, lat1, lon0, lon1 = extent
    x0, y0 = merc(lat0, lon0)
    x1, y1 = merc(lat1, lon1)
    ar = (y1 - y0) / (x1 - x0)
    w = o["fig_width"]
    fig = plt.figure(figsize=(w, w * 0.82 * ar + 1.6))
    ax = fig.add_axes([0.08, 1.0 / (w * 0.82 * ar + 1.6), 0.8, 0.82 * w * ar / (w * 0.82 * ar + 1.6)])
    cf = draw_map(ax, fig, df, digest, extent, o, title, subtitle)
    cax = fig.add_axes([0.9, ax.get_position().y0, 0.018, ax.get_position().height])
    cb = fig.colorbar(cf, cax=cax)
    cb.set_label("Current speed (m/s)", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    att = BASEMAPS[o["basemap"]][1]
    if att:
        fig.text(0.88, ax.get_position().y0 - 0.045, att, ha="right", fontsize=6.5, color="#666")
    return fig


def fig_png(fig, dpi):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


# ----------------------------------------------------------------------------------
# Step 1 — files
# ----------------------------------------------------------------------------------
with st.container(border=True):
    st.markdown("#### ① Insert current CSV files")
    st.caption("One CSV per monsoon and tidal phase, made on your PC with **scripts/extract_currents.py** "
               "(e.g. `Currents_NEM_Spring_Flood.csv`). Columns `Lon, Lat, U, V` — monsoon and phase are read "
               "from the first line or the file name.")
    ups = st.file_uploader("Current CSV files (select several at once)", type=["csv", "txt"],
                           accept_multiple_files=True)
    if not ups:
        st.info("Select all Currents_*.csv files at once (Ctrl+A in the file window).")
        st.stop()
    data = {}
    rows = []
    for up in ups:
        raw = up.getvalue()
        try:
            df, meta = read_current_csv(raw, up.name)
        except Exception as e:
            st.error(f"{up.name}: {e}")
            continue
        dg = hashlib.md5(raw).hexdigest()
        data[up.name] = (df, dg)
        ph = meta.get("phase", "")
        rows.append({"File": up.name, "Monsoon": meta.get("monsoon", ""),
                     "Phase": ph if ph in PHASES else (PHASES[0] if not ph else ph),
                     "Time": meta.get("time", ""), "Timestep": meta.get("timestep", ""),
                     "Points": len(df), "Max speed (m/s)": round(float(df.Speed.max()), 3)})
    if not rows:
        st.stop()
    order = {p: k for k, p in enumerate(PHASES)}
    known = list(MONSOON_NAMES)
    mons = sorted(dict.fromkeys(r["Monsoon"] for r in rows),
                  key=lambda m: (known.index(m) if m in known else len(known), m))
    rows.sort(key=lambda r: (mons.index(r["Monsoon"]), order.get(r["Phase"], 9)))
    st.caption("Check the monsoon and phase of each file (edit if needed):")
    table = st.data_editor(pd.DataFrame(rows), hide_index=True, width="stretch", key=f"cm_tab_{len(rows)}",
                           disabled=["File", "Points", "Max speed (m/s)"],
                           column_config={"Phase": st.column_config.SelectboxColumn(options=PHASES)})

all_df = pd.concat([d for d, _ in data.values()])
vmax_auto = float(np.nanpercentile(all_df.Speed, 99.5))

# ----------------------------------------------------------------------------------
# Step 2 — settings
# ----------------------------------------------------------------------------------
with st.container(border=True):
    st.markdown("#### ② Map settings")
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        st.markdown("**Area & background**")
        ext_mode = st.radio("Area", ["Whole data", "Manual"], horizontal=True)
        if ext_mode == "Manual":
            a, b = st.columns(2)
            lon0 = a.number_input("West", value=round(float(all_df.Lon.min()), 3), format="%.3f")
            lon1 = b.number_input("East", value=round(float(all_df.Lon.max()), 3), format="%.3f")
            lat0 = a.number_input("South", value=round(float(all_df.Lat.min()), 3), format="%.3f")
            lat1 = b.number_input("North", value=round(float(all_df.Lat.max()), 3), format="%.3f")
            extent = (min(lat0, lat1), max(lat0, lat1), min(lon0, lon1), max(lon0, lon1))
        else:
            extent = (float(all_df.Lat.min()), float(all_df.Lat.max()), float(all_df.Lon.min()), float(all_df.Lon.max()))
        basemap = st.selectbox("Basemap", list(BASEMAPS), index=0)
        dms = st.radio("Coordinates", ["DMS", "Decimal"], horizontal=True) == "DMS"
    with c2:
        st.markdown("**Current speed colours**")
        cmap = st.selectbox("Colour map", ["turbo", "jet", "viridis", "plasma", "YlGnBu", "Blues", "rainbow"])
        vmax = st.number_input("Maximum speed on the colour bar (m/s)", 0.05, 10.0,
                               float(np.ceil(vmax_auto * 10) / 10), step=0.1,
                               help="Same for all maps so they can be compared.")
        n_levels = st.slider("Colour steps", 5, 30, 10)
        alpha = st.slider("Colour opacity", 0.4, 1.0, 0.9, 0.05)
        edge_factor = st.slider("Land masking", 2.0, 10.0, 5.0, 0.5,
                                help="Lower = cuts more triangles over land/islands; raise it if holes appear at sea.")
    with c3:
        st.markdown("**Direction vectors**")
        n_arrows = st.slider("Arrows across the map", 8, 60, 25)
        uniform = st.radio("Arrow length", ["∝ speed", "Same length (direction only)"]) != "∝ speed"
        ref = st.number_input("Reference arrow (m/s)", 0.05, 5.0, float(nice(vmax / 2)), step=0.05,
                              disabled=uniform)
        arrow_len = st.slider("Arrow size", 0.3, 3.0, 1.0, 0.1)
        arrow_width = st.slider("Arrow thickness", 0.5, 3.0, 1.0, 0.1)
        arrow_color = st.selectbox("Arrow colour", ["black", "white", "#333333", "#1f3b73"])
        min_arrow = st.number_input("Hide arrows slower than (m/s)", 0.0, 1.0, 0.0, step=0.01)
    with c4:
        st.markdown("**Titles & export**")
        st.caption("Monsoon names in the titles:")
        names = {}
        for m in mons:
            names[m] = st.text_input(m, MONSOON_NAMES.get(m, m), key=f"cm_name_{m}")
        title_tpl = st.text_input("Title", "{phase} — {monsoon}",
                                  help="Use {phase}, {monsoon}, {time}, {step}")
        sub_tpl = st.text_input("Subtitle", "{time} · time step {step}")
        mark = st.checkbox("Mark a point (e.g. ADCP)", False)
        points = []
        if mark:
            a, b = st.columns(2)
            plon = a.number_input("Lon", value=104.147536, format="%.6f")
            plat = b.number_input("Lat", value=2.815948, format="%.6f")
            points = [{"lon": plon, "lat": plat, "label": st.text_input("Label", "ADCP")}]
        fig_width = st.slider("Map width (inches)", 6.0, 14.0, 9.0, 0.5)
        dpi = st.select_slider("Resolution (dpi)", [150, 200, 300], value=200)

o = dict(basemap=basemap, dms=dms, cmap=cmap, vmax=vmax, n_levels=n_levels, alpha=alpha, edge_factor=edge_factor,
         n_arrows=n_arrows, uniform=uniform, ref=ref, arrow_len=arrow_len, arrow_width=arrow_width,
         arrow_color=arrow_color, min_arrow=min_arrow, points=points, fig_width=fig_width, title_size=13)


def titles_for(r):
    vals = {"phase": r["Phase"].replace("_", " "), "monsoon": names.get(r["Monsoon"], r["Monsoon"]),
            "time": "", "step": r["Timestep"]}
    try:
        vals["time"] = f"{pd.Timestamp(r['Time']):%d %b %Y %H:%M}" if r["Time"] else ""
    except Exception:
        vals["time"] = str(r["Time"])
    sub = sub_tpl.format(**vals) if (r["Time"] or r["Timestep"]) else ""
    return title_tpl.format(**vals), sub.strip(" ·")


# ----------------------------------------------------------------------------------
# Step 3 — generate & export
# ----------------------------------------------------------------------------------
with st.container(border=True):
    st.markdown("#### ③ Generate maps & export")
    sig = hashlib.md5(repr((sorted(o.items(), key=str), extent, table.to_csv(), title_tpl, sub_tpl, dpi,
                            sorted(names.items()))).encode()).hexdigest()
    a, b = st.columns([1, 3])
    go_btn = a.button("🗺️ Generate maps", type="primary", width="stretch")
    if ss.get("cm_sig") and ss.cm_sig != sig:
        b.warning("Settings changed — click **Generate maps** again to update.")
    if go_btn:
        out = {}
        prog = st.progress(0.0, "Drawing maps…")
        recs = table.to_dict("records")
        for k, r in enumerate(recs):
            df, dg = data[r["File"]]
            t, sub = titles_for(r)
            fig = render_single(df, dg, extent, o, t, sub)
            out[r["File"]] = (r, t, fig_png(fig, dpi))
            prog.progress((k + 1) / (len(recs) + 1), f"Drawing maps… {k + 1}/{len(recs)}")
        # overview: rows = monsoons, columns = phases
        mlist = [m for m in mons if any(r["Monsoon"] == m for r in recs)] + \
            [m for m in dict.fromkeys(r["Monsoon"] for r in recs) if m not in mons]
        plist = [p for p in PHASES if any(r["Phase"] == p for r in recs)]
        x0, y0 = merc(extent[0], extent[2])
        x1, y1 = merc(extent[1], extent[3])
        ar = (y1 - y0) / (x1 - x0)
        cw = 4.2
        fig, axs = plt.subplots(len(mlist), len(plist), figsize=(cw * len(plist) + 1.2, (cw * ar + 0.7) * len(mlist)),
                                squeeze=False)
        o2 = dict(o, n_arrows=max(8, int(n_arrows * 0.6)), title_size=10)
        cf = None
        for i, m in enumerate(mlist):
            for j, p in enumerate(plist):
                ax = axs[i, j]
                r = next((r for r in recs if r["Monsoon"] == m and r["Phase"] == p), None)
                if r is None:
                    ax.axis("off")
                    continue
                df, dg = data[r["File"]]
                t, sub = titles_for(r)
                cf = draw_map(ax, fig, df, dg, extent, o2, t, "")
        fig.subplots_adjust(left=0.05, right=0.9, wspace=0.18, hspace=0.25)
        if cf is not None:
            cb = fig.colorbar(cf, cax=fig.add_axes([0.92, 0.2, 0.012, 0.6]))
            cb.set_label("Current speed (m/s)")
        overview = fig_png(fig, dpi)
        prog.progress(1.0, "Done")
        ss.cm_out, ss.cm_overview, ss.cm_sig = out, overview, sig
        st.rerun()

    if ss.get("cm_out"):
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
            for fname, (r, t, png) in ss.cm_out.items():
                z.writestr(f"Current_{r['Monsoon']}_{r['Phase']}.png", png)
            z.writestr("Current_maps_overview.png", ss.cm_overview)
        e1, e2 = st.columns(2)
        e1.download_button("📦 All maps (ZIP)", zbuf.getvalue(), "Current_maps.zip", "application/zip",
                           type="primary", width="stretch")
        e2.download_button("🖼️ Overview — all monsoons & phases (PNG)", ss.cm_overview, "Current_maps_overview.png",
                           "image/png", width="stretch")
        tabs = st.tabs(["Overview"] + list(dict.fromkeys(r["Monsoon"] for r, _, _ in ss.cm_out.values())))
        with tabs[0]:
            st.image(ss.cm_overview, width="stretch")
        for tab, m in zip(tabs[1:], list(dict.fromkeys(r["Monsoon"] for r, _, _ in ss.cm_out.values()))):
            with tab:
                items = [(f, v) for f, v in ss.cm_out.items() if v[0]["Monsoon"] == m]
                cols = st.columns(2)
                for k, (fname, (r, t, png)) in enumerate(items):
                    with cols[k % 2]:
                        st.image(png, width="stretch")
                        st.download_button(f"⬇️ {t} (PNG)", png, f"Current_{r['Monsoon']}_{r['Phase']}.png",
                                           "image/png", key=f"cm_dl_{fname}", width="stretch")
