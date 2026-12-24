# Bathymetry — ESRI ASCII grid (.asc) → points → coordinates → remove positive (land) values → CSV
#
# Steps
#  1. Insert ASCII grid (.asc / .txt, or a .zip with .asc + .prj)
#  2. Raster → points (one point per cell centre, NoData removed, optional thinning)
#  3. Coordinates: X/Y in the grid's CRS, optionally converted to another CRS (e.g. WGS84 lon/lat or UTM)
#  4. Filter: remove positive depth values (land / above datum), optional crop to an area
#  5. Export CSV (delimiter, decimals, column names, header)

import hashlib
import io
import zipfile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.title("🗺️ Bathymetry — ASCII grid to CSV points")
st.caption("Insert ASCII grid → raster to points → add coordinates → remove positive depths → export CSV")

ss = st.session_state
BATHY_SCALE = [[0.0, "#08306b"], [0.25, "#2171b5"], [0.45, "#9ecae1"], [0.5, "#f7f7f7"],
               [0.55, "#d9c38c"], [0.8, "#a0703a"], [1.0, "#5b3a1a"]]


# ----------------------------------------------------------------------------------
# Reading the ASCII grid
# ----------------------------------------------------------------------------------
HEADER_KEYS = {"ncols", "nrows", "xllcorner", "xllcenter", "yllcorner", "yllcenter", "cellsize", "dx", "dy",
               "nodata_value", "nodata", "xllcenter", "byteorder"}


@st.cache_resource(show_spinner="Reading ASCII grid…", max_entries=2)
def read_ascii_grid(digest: str, _data: bytes):
    """Parse an ESRI ASCII grid. Returns (grid float32 with NaN for NoData, info dict)."""
    data = _data
    hdr, offset = {}, 0
    # header = leading lines that start with a known keyword
    while True:
        end = data.find(b"\n", offset)
        line = data[offset:end if end != -1 else None].decode("latin-1").strip()
        parts = line.split()
        if len(parts) == 2 and parts[0].lower() in HEADER_KEYS:
            hdr[parts[0].lower()] = parts[1]
            offset = end + 1
            continue
        if not line and end != -1 and not hdr:
            offset = end + 1
            continue
        break
    for k in ("ncols", "nrows"):
        if k not in hdr:
            raise ValueError(f"Header keyword '{k}' not found — is this an ESRI ASCII grid?")
    ncols, nrows = int(hdr["ncols"]), int(hdr["nrows"])
    dx = float(hdr.get("cellsize", hdr.get("dx", "nan")))
    dy = float(hdr.get("cellsize", hdr.get("dy", "nan")))
    if not np.isfinite(dx) or not np.isfinite(dy):
        raise ValueError("Header has no 'cellsize' (or 'dx'/'dy').")
    if "xllcenter" in hdr:
        x0 = float(hdr["xllcenter"])
    else:
        x0 = float(hdr["xllcorner"]) + dx / 2
    if "yllcenter" in hdr:
        y_bottom = float(hdr["yllcenter"])
    else:
        y_bottom = float(hdr["yllcorner"]) + dy / 2
    nodata = float(hdr.get("nodata_value", hdr.get("nodata", "-9999")))

    values = np.fromstring(data[offset:].decode("latin-1"), dtype=np.float64, sep=" ")
    if values.size != nrows * ncols:
        raise ValueError(f"Expected {nrows} × {ncols} = {nrows * ncols:,} values but found {values.size:,}.")
    grid = values.reshape(nrows, ncols).astype(np.float32)
    grid[np.isclose(grid, nodata)] = np.nan
    info = {"ncols": ncols, "nrows": nrows, "dx": dx, "dy": dy, "nodata": nodata,
            "x0": x0, "y_top": y_bottom + (nrows - 1) * dy,  # cell-centre coordinates
            "xmin": x0 - dx / 2, "xmax": x0 + (ncols - 0.5) * dx,
            "ymin": y_bottom - dy / 2, "ymax": y_bottom + (nrows - 0.5) * dy,
            "header": hdr}
    return grid, info


def unpack_upload(up):
    """Return (asc_bytes, prj_text or None, name) from an .asc/.txt or a .zip containing them."""
    data = up.getvalue()
    if up.name.lower().endswith(".zip"):
        z = zipfile.ZipFile(io.BytesIO(data))
        asc = next((n for n in z.namelist() if n.lower().endswith((".asc", ".txt", ".grd"))), None)
        if asc is None:
            raise ValueError("No .asc / .txt file inside the zip.")
        prj = next((n for n in z.namelist() if n.lower().endswith(".prj")), None)
        return z.read(asc), (z.read(prj).decode("latin-1") if prj else None), asc
    return data, None, up.name


def crs_from(prj_text, epsg_text):
    from pyproj import CRS
    if prj_text:
        return CRS.from_wkt(prj_text)
    if epsg_text:
        return CRS.from_user_input(epsg_text if ":" in epsg_text else f"EPSG:{epsg_text}")
    return None


def utm_epsg(lon, lat):
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def looks_geographic(info):
    return -180 <= info["xmin"] and info["xmax"] <= 360 and -90 <= info["ymin"] and info["ymax"] <= 90


# ----------------------------------------------------------------------------------
# Step 1 — Insert ASCII grid
# ----------------------------------------------------------------------------------
with st.container(border=True):
    st.markdown("#### ① Insert ASCII grid")
    c1, c2 = st.columns([1.3, 1])
    up = c1.file_uploader("ESRI ASCII grid (.asc / .txt) — or a .zip with the .asc and its .prj",
                          type=["asc", "txt", "grd", "zip"])
    prj_up = c2.file_uploader("Projection file (.prj) — optional", type=["prj"])
    if up is None:
        st.info("The file starts with a header such as `ncols`, `nrows`, `xllcorner`, `yllcorner`, `cellsize`, "
                "`NODATA_value`, followed by the depth values.")
        st.stop()
    try:
        asc_bytes, prj_text, asc_name = unpack_upload(up)
        if prj_up is not None:
            prj_text = prj_up.getvalue().decode("latin-1")
        grid, info = read_ascii_grid(hashlib.md5(asc_bytes).hexdigest(), asc_bytes)
    except Exception as e:
        st.error(f"Could not read the grid: {e}")
        st.stop()

    valid = np.isfinite(grid)
    zmin, zmax = float(np.nanmin(grid)), float(np.nanmax(grid))
    m = st.columns(6)
    m[0].metric("Columns × rows", f"{info['ncols']:,} × {info['nrows']:,}")
    m[1].metric("Cell size", f"{info['dx']:g}" + ("" if info["dx"] == info["dy"] else f" × {info['dy']:g}"))
    m[2].metric("Valid cells", f"{int(valid.sum()):,}")
    m[3].metric("NoData cells", f"{int((~valid).sum()):,}")
    m[4].metric("Min value", f"{zmin:.2f}")
    m[5].metric("Max value", f"{zmax:.2f}")

    pc, hc = st.columns([2, 1])
    with pc:
        s = max(1, int(np.ceil(max(info["nrows"], info["ncols"]) / 600)))
        sub = grid[::s, ::s]
        xs = info["x0"] + np.arange(sub.shape[1]) * info["dx"] * s
        ys = info["y_top"] - np.arange(sub.shape[0]) * info["dy"] * s
        span = max(abs(zmin), abs(zmax), 1e-6)
        fig = go.Figure(go.Heatmap(z=sub, x=xs, y=ys, colorscale=BATHY_SCALE, zmid=0, zmin=-span, zmax=span,
                                   colorbar=dict(title="Value"), hovertemplate="X %{x}<br>Y %{y}<br>Z %{z:.2f}<extra></extra>"))
        fig.update_layout(height=430, margin=dict(l=10, r=10, t=30, b=10), title="Raster preview"
                          + (f" (every {s}th cell)" if s > 1 else ""))
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
        st.plotly_chart(fig, width="stretch")
    with hc:
        st.markdown("**Header**")
        st.dataframe(pd.DataFrame({"value": info["header"]}), width="stretch")
        st.caption(f"File: {asc_name}  \nExtent X {info['xmin']:g} → {info['xmax']:g}  \n"
                   f"Extent Y {info['ymin']:g} → {info['ymax']:g}")

# ----------------------------------------------------------------------------------
# Step 2 — Raster to points
# ----------------------------------------------------------------------------------
with st.container(border=True):
    st.markdown("#### ② Convert raster to points")
    a, b = st.columns([1, 2])
    stride = a.number_input("Keep every n-th cell (thinning)", 1, 100, 1,
                            help="1 = every cell. 2 = every 2nd row and column (¼ of the points), etc.")
    n_pts_all = int(np.isfinite(grid[::stride, ::stride]).sum())
    b.markdown(f"<div style='padding-top:30px'>Each valid cell becomes one point at the <b>cell centre</b> → "
               f"<b>{n_pts_all:,}</b> points (NoData cells skipped).</div>", unsafe_allow_html=True)
    if n_pts_all > 5_000_000:
        st.warning("More than 5 million points — the CSV will be very large. Consider thinning (n = 2 or more).")

# ----------------------------------------------------------------------------------
# Step 3 — Coordinates
# ----------------------------------------------------------------------------------
with st.container(border=True):
    st.markdown("#### ③ Add coordinates")
    geo_guess = looks_geographic(info)
    a, b = st.columns(2)
    with a:
        src_crs = None
        if prj_text:
            try:
                src_crs = crs_from(prj_text, None)
                st.success(f"Coordinate system from .prj: **{src_crs.name}**"
                           + (f" (EPSG:{src_crs.to_epsg()})" if src_crs.to_epsg() else ""))
            except Exception as e:
                st.warning(f"Could not read the .prj ({e}). Enter the EPSG code instead.")
        if src_crs is None:
            src_epsg = st.text_input("Grid coordinate system (EPSG code)", "4326" if geo_guess else "",
                                     help="4326 = WGS84 lon/lat · 32647/32648 = WGS84 UTM 47N/48N · "
                                          "3375/3376 = Malaysia RSO (GDM2000)")
            if not geo_guess and not src_epsg:
                st.info("The coordinates look projected (metres). Enter the EPSG code to convert them, "
                        "or leave empty to keep X/Y only.")
            try:
                src_crs = crs_from(None, src_epsg.strip()) if src_epsg.strip() else None
                if src_crs is not None:
                    st.caption(f"Grid CRS: {src_crs.name}")
            except Exception as e:
                st.error(f"Unknown EPSG code: {e}")
                src_crs = None
        src_geo = bool(src_crs.is_geographic) if src_crs is not None else geo_guess
        name_x = st.text_input("Name of X column", "Lon" if src_geo else "X")
        name_y = st.text_input("Name of Y column", "Lat" if src_geo else "Y")
    with b:
        dst_crs = None
        add_conv = st.checkbox("Also add coordinates in another system", False, disabled=src_crs is None,
                               help="e.g. add UTM easting/northing to a lon/lat grid, or lon/lat to a UTM grid.")
        if add_conv and src_crs is not None:
            cx = (info["xmin"] + info["xmax"]) / 2
            cy = (info["ymin"] + info["ymax"]) / 2
            default_dst = str(utm_epsg(cx, cy)) if src_geo else "4326"
            dst_epsg = st.text_input("Target EPSG code", default_dst,
                                     help="Suggested: the UTM zone of the grid centre (from lon/lat), or 4326 (lon/lat).")
            try:
                dst_crs = crs_from(None, dst_epsg.strip())
                st.caption(f"Target CRS: {dst_crs.name}")
            except Exception as e:
                st.error(f"Unknown EPSG code: {e}")
        dst_geo = bool(dst_crs.is_geographic) if dst_crs is not None else False
        name_x2 = st.text_input("Name of converted X column", "Lon" if dst_geo else "Easting", disabled=dst_crs is None)
        name_y2 = st.text_input("Name of converted Y column", "Lat" if dst_geo else "Northing", disabled=dst_crs is None)
        name_z = st.text_input("Name of depth column", "Z")

# ----------------------------------------------------------------------------------
# Step 4 — Filter
# ----------------------------------------------------------------------------------
with st.container(border=True):
    st.markdown("#### ④ Filter depth values")
    a, b, c = st.columns(3)
    remove_pos = a.checkbox("Remove positive values (land / above datum)", True)
    threshold = a.number_input("…values greater than", value=0.0, step=0.5, disabled=not remove_pos,
                               help="Points with depth > this value are removed. 0 keeps everything at or below datum.")
    drop_zero = a.checkbox("Also remove exactly 0", False, disabled=not remove_pos)
    use_min = b.checkbox("Remove points deeper than…", False)
    deep_lim = b.number_input("Deepest value to keep", value=-100.0, step=5.0, disabled=not use_min)
    flip = b.radio("Depth sign in the CSV", ["Keep as in file", "Positive downwards (× −1)"],
                   help="Some models (e.g. Delft3D) want depth positive downwards.")
    crop = c.checkbox("Crop to an area (grid coordinates)", False)
    if crop:
        c1, c2 = c.columns(2)
        cx0 = c1.number_input("X min", value=float(info["xmin"]), format="%.6f")
        cx1 = c2.number_input("X max", value=float(info["xmax"]), format="%.6f")
        cy0 = c1.number_input("Y min", value=float(info["ymin"]), format="%.6f")
        cy1 = c2.number_input("Y max", value=float(info["ymax"]), format="%.6f")


# Build points (filtering on the grid first is much faster and gives the same result)
@st.cache_data(show_spinner="Converting raster to points…", max_entries=4)
def build_points(digest, _g, _inf, stride, remove_pos, threshold, drop_zero, use_min, deep_lim, crop_box):
    g, inf = _g, _inf  # cached by file digest + settings (the arrays themselves are not hashed)
    sub = g[::stride, ::stride]
    mask = np.isfinite(sub)
    n_valid = int(mask.sum())
    removed = {}
    if remove_pos:
        bad = (sub > threshold) | ((sub == 0) if drop_zero else False)
        removed["positive / land"] = int((mask & bad).sum())
        mask &= ~bad
    if use_min:
        bad = sub < deep_lim
        removed["deeper than limit"] = int((mask & bad).sum())
        mask &= ~bad
    ii, jj = np.nonzero(mask)
    x = inf["x0"] + jj * inf["dx"] * stride
    y = inf["y_top"] - ii * inf["dy"] * stride
    z = sub[ii, jj].astype(np.float64)
    if crop_box is not None:
        x0, x1, y0, y1 = crop_box
        keep = (x >= min(x0, x1)) & (x <= max(x0, x1)) & (y >= min(y0, y1)) & (y <= max(y0, y1))
        removed["outside crop area"] = int((~keep).sum())
        x, y, z = x[keep], y[keep], z[keep]
    return x, y, z, n_valid, removed


digest = hashlib.md5(asc_bytes).hexdigest()
x, y, z, n_valid, removed = build_points(digest, grid, info, int(stride), remove_pos, float(threshold), drop_zero, use_min,
                                         float(deep_lim), (cx0, cx1, cy0, cy1) if crop else None)
if flip.startswith("Positive"):
    z = -z

cols = {name_x: x, name_y: y}
if dst_crs is not None and len(x):
    from pyproj import Transformer
    tr = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    x2, y2 = tr.transform(x, y)
    cols[name_x2 if name_x2 not in cols else name_x2 + "_2"] = np.asarray(x2)
    cols[name_y2 if name_y2 not in cols else name_y2 + "_2"] = np.asarray(y2)
cols[name_z] = z
df = pd.DataFrame(cols)

with st.container(border=True):
    st.markdown("#### Result")
    m = st.columns(4)
    m[0].metric("Points kept", f"{len(df):,}")
    m[1].metric("Points removed", f"{n_valid - len(df):,}",
                help=" · ".join(f"{k}: {v:,}" for k, v in removed.items()) or None)
    if len(df):
        m[2].metric(f"{name_z} min", f"{df[name_z].min():.2f}")
        m[3].metric(f"{name_z} max", f"{df[name_z].max():.2f}")
    if removed:
        st.caption("Removed: " + " · ".join(f"{k} {v:,}" for k, v in removed.items()))
    if len(df) == 0:
        st.warning("No points left after filtering — check the depth sign and the threshold.")
        st.stop()

    pc, hc = st.columns([2, 1])
    samp = df.sample(min(len(df), 60_000), random_state=0) if len(df) > 60_000 else df
    lon_col = next((c for c in (name_x, name_x2) if c in df and
                    ((c == name_x and src_geo) or (c == name_x2 and dst_geo))), None)
    with pc:
        if lon_col is not None:
            lat_col = name_y if lon_col == name_x else name_y2
            fig = go.Figure(go.Scattermap(lat=samp[lat_col], lon=samp[lon_col], mode="markers",
                                          marker=dict(size=4, color=samp[name_z], colorscale="Blues_r",
                                                      colorbar=dict(title=name_z)),
                                          hovertemplate=f"{name_z} %{{marker.color:.2f}}<extra></extra>"))
            fig.update_layout(map=dict(style="open-street-map", center=dict(lat=float(samp[lat_col].mean()),
                                                                             lon=float(samp[lon_col].mean())),
                                       zoom=8), height=460, margin=dict(l=0, r=0, t=30, b=0),
                              title="Points kept" + (f" (sample of {len(samp):,})" if len(samp) < len(df) else ""))
        else:
            fig = go.Figure(go.Scattergl(x=samp[name_x], y=samp[name_y], mode="markers",
                                         marker=dict(size=3, color=samp[name_z], colorscale="Blues_r",
                                                     colorbar=dict(title=name_z))))
            fig.update_yaxes(scaleanchor="x", scaleratio=1)
            fig.update_layout(height=460, margin=dict(l=10, r=10, t=30, b=10),
                              title="Points kept" + (f" (sample of {len(samp):,})" if len(samp) < len(df) else ""))
        st.plotly_chart(fig, width="stretch")
    with hc:
        h = go.Figure(go.Histogram(x=samp[name_z], nbinsx=50, marker_color="#2171b5"))
        h.update_layout(height=250, margin=dict(l=10, r=10, t=30, b=10), title=f"{name_z} distribution",
                        bargap=0.05)
        st.plotly_chart(h, width="stretch")
        st.dataframe(df.head(8), width="stretch", hide_index=True)

# ----------------------------------------------------------------------------------
# Step 5 — Export
# ----------------------------------------------------------------------------------
with st.container(border=True):
    st.markdown("#### ⑤ Export CSV")
    a, b, c, d = st.columns(4)
    delim_name = a.selectbox("Delimiter", ["Comma (,)", "Space", "Tab", "Semicolon (;)"])
    delim = {"Comma (,)": ",", "Space": " ", "Tab": "\t", "Semicolon (;)": ";"}[delim_name]
    dec_deg = b.number_input("Decimals — degrees (lon/lat)", 0, 10, 6)
    dec_m = b.number_input("Decimals — metres (X/Y, E/N)", 0, 6, 2)
    dec_z = b.number_input("Decimals — depth", 0, 6, 3)
    deg_cols = ({name_x, name_y} if src_geo else set()) | \
               ({c for c in df.columns if c.startswith((name_x2, name_y2))} if dst_crs is not None and dst_geo else set())
    header = c.checkbox("Include header row", True)
    out_cols = c.multiselect("Columns (in this order)", list(df.columns), default=list(df.columns))
    ext = ".xyz" if delim == " " and d.checkbox("Save as .xyz", False) else ".csv"
    fname = d.text_input("File name", asc_name.rsplit(".", 1)[0] + "_points") + ext

    sig = (digest, len(df), tuple(out_cols), delim, dec_deg, dec_m, dec_z, header, flip, float(df[name_z].sum()))
    if st.button("⚙️ Generate file", type="primary"):
        with st.spinner(f"Writing {len(df):,} points…"):
            out = df[out_cols].copy()
            for col in out_cols:
                out[col] = out[col].round(dec_z if col == name_z else (dec_deg if col in deg_cols else dec_m))
            ss.bathy_csv = (sig, out.to_csv(sep=delim, index=False, header=header).encode())
    if ss.get("bathy_csv") and ss.bathy_csv[0] == sig:
        size = len(ss.bathy_csv[1]) / 1e6
        st.download_button(f"⬇️ Download {fname} ({size:.1f} MB)", ss.bathy_csv[1], fname, "text/csv",
                           type="primary")
    else:
        st.caption("Click **Generate file**, then download. Change any setting and generate again.")
