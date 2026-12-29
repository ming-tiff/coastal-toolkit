# Sediment fractions — lab report (TSS, grab samples, sieve curves) → Delft3D-FLOW sediment inputs
#
# Same method as sediment_fractions.py (Soilpro L26328, Port Dickson):
#  1. TSS per station (mg/L → kg/m3) and silt/clay split from the bed samples
#  2. Sand-only D50 from the sieve curves + fine / coarse sand split at a chosen sieve
#  3. Gravel D50 where gravel is significant
#  4. Initial sediment layer thickness per fraction (with and without gravel)
#  5. Outputs: Excel, QUICKIN .xyz (UTM + WGS84), shapefiles (points + nearest-sample areas), map PNG

import io
import math
import os
import re
import tempfile
import zipfile

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Wedge  # noqa: E402
from matplotlib.patches import Polygon as MplPolygon  # noqa: E402

st.title("🪨 Sediment fractions — lab data to Delft3D inputs")
st.caption("TSS + grab samples + sieve curves → D50 per fraction → initial layer thickness → Excel, QUICKIN .xyz, "
           "shapefiles & map")

ss = st.session_state
COLORS = {"Clay": "#9B6FD0", "Silt": "#4FA3D9", "Sand": "#F2C14E", "Gravel": "#9A9A8C"}

# ----------------------------------------------------------------------------------
# Example data: Soilpro report L26328 (Port Dickson cooling-water intake)
# ----------------------------------------------------------------------------------
EX_TSS = {"S01": [14, 12, 12], "S02": [61, 18, 23], "S03": [15, 42, 23], "S04": [67, 31, 19],
          "S05": [25, 53, 36], "S06": [18, 26, 4], "S07": [10, 21, 15], "S08": [13, 10, 11],
          "S09": [10, 14, 16], "S10": [20, 25, 17]}
EX_GRAB = {"GS1": ("2 31 48.81", "101 47 7.25", 11, 16, 40, 33), "GS2": ("2 31 48.65", "101 47 13.83", 7, 11, 30, 52),
           "GS3": ("2 31 48.63", "101 47 18.10", 7, 12, 35, 46), "GS4": ("2 31 42.22", "101 47 18.98", 6, 59, 29, 6),
           "GS5": ("2 31 42.37", "101 47 11.86", 17, 51, 31, 1), "GS6": ("2 31 54.93", "101 47 16.53", 18, 58, 23, 1),
           "GS7": ("2 31 54.81", "101 47 9.18", 28, 47, 24, 1), "GS8": ("2 31 46.69", "101 47 0.97", 28, 37, 26, 9),
           "GS9": ("2 31 33.24", "101 47 17.00", 25, 51, 24, 0), "GS10": ("2 31 35.73", "101 46 56.88", 19, 24, 43, 14)}
EX_SAND_SIEVES = [2.0, 1.18, 0.600, 0.425, 0.300, 0.212, 0.150, 0.063]
EX_SAND = {"GS1": [66.7, 55.0, 46.2, 40.8, 36.1, 31.3, 28.9, 27.1], "GS2": [48.0, 36.9, 29.0, 26.6, 23.6, 20.8, 19.8, 18.5],
           "GS3": [53.9, 42.2, 31.8, 28.7, 25.2, 21.8, 20.3, 19.2], "GS4": [93.8, 92.6, 91.2, 89.8, 87.1, 82.6, 77.9, 64.6],
           "GS5": [99.0, 98.4, 97.2, 96.4, 95.0, 92.6, 88.0, 68.5], "GS6": [99.5, 98.7, 98.2, 98.0, 97.3, 95.4, 90.0, 75.8],
           "GS7": [99.4, 98.9, 98.3, 97.8, 97.2, 96.1, 92.0, 74.8], "GS8": [90.6, 89.3, 87.3, 86.4, 84.9, 83.2, 81.0, 65.4],
           "GS9": [99.6, 99.4, 98.9, 98.9, 98.5, 97.4, 93.6, 76.2], "GS10": [85.9, 82.7, 79.0, 75.7, 67.3, 58.8, 53.2, 43.1]}
EX_GRAVEL_SIEVES = [20.0, 14.0, 10.0, 6.3, 5.0, 3.35, 2.0]
EX_GRAVEL = {"GS1": [100, 100, 100, 100, 89.0, 79.3, 66.7], "GS2": [100, 84.6, 82.4, 79.8, 72.2, 60.8, 48.0],
             "GS3": [100, 95.5, 87.8, 87.2, 81.3, 70.3, 53.9], "GS10": [100, 100, 100, 100, 91.5, 89.4, 85.9]}


def sieve_col(mm):
    return f"{mm:g} mm"


def example_tables():
    tss = pd.DataFrame([{"Station": k, "0.2D": v[0], "0.5D": v[1], "0.8D": v[2]} for k, v in EX_TSS.items()])
    grab = pd.DataFrame([{"Sample": k, "Lat": v[0], "Lon": v[1], "Clay_%": v[2], "Silt_%": v[3], "Sand_%": v[4],
                          "Gravel_%": v[5]} for k, v in EX_GRAB.items()])
    sand = pd.DataFrame([{"Sample": k, **{sieve_col(s): p for s, p in zip(EX_SAND_SIEVES, v)}} for k, v in EX_SAND.items()])
    grav = pd.DataFrame([{"Sample": k, **{sieve_col(s): p for s, p in zip(EX_GRAVEL_SIEVES, v)}}
                         for k, v in EX_GRAVEL.items()])
    return {"tss": tss, "grab": grab, "sand": sand, "gravel": grav}


def empty_tables():
    return {"tss": pd.DataFrame({"Station": pd.Series(dtype=str), "0.2D": pd.Series(dtype=float),
                                 "0.5D": pd.Series(dtype=float), "0.8D": pd.Series(dtype=float)}),
            "grab": pd.DataFrame({c: pd.Series(dtype=str if c in ("Sample", "Lat", "Lon") else float)
                                  for c in ("Sample", "Lat", "Lon", "Clay_%", "Silt_%", "Sand_%", "Gravel_%")}),
            "sand": pd.DataFrame({"Sample": pd.Series(dtype=str), **{sieve_col(s): pd.Series(dtype=float) for s in EX_SAND_SIEVES}}),
            "gravel": pd.DataFrame({"Sample": pd.Series(dtype=str), **{sieve_col(s): pd.Series(dtype=float) for s in EX_GRAVEL_SIEVES}})}


ss.setdefault("sed_tables", example_tables())
ss.setdefault("sed_ver", 0)
ss.setdefault("sed_loaded", None)


# ----------------------------------------------------------------------------------
# Calculations (same formulas as sediment_fractions.py)
# ----------------------------------------------------------------------------------
def parse_coord(v):
    """'2 31 48.81', '2°31'48.81"', '2:31:48.81' or '2.5302' → decimal degrees (S/W → negative)."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return np.nan
    if isinstance(v, (int, float, np.number)):
        return float(v)
    s = str(v).strip()
    neg = bool(re.search(r"[SsWw]$", s)) or s.startswith("-")
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
    if not nums:
        return np.nan
    deg = nums[0] + (nums[1] / 60 if len(nums) > 1 else 0) + (nums[2] / 3600 if len(nums) > 2 else 0)
    return -deg if neg else deg


def sieves_of(df):
    out = []
    for c in df.columns:
        if c == "Sample":
            continue
        m = re.match(r"\s*([\d.]+)", str(c))
        if m:
            out.append((float(m.group(1)), c))
    return sorted(out, key=lambda t: -t[0])          # coarse → fine


def size_at_percent(sieves, passing, target):
    """Grain size where the curve reaches 'target' % passing (log-linear interpolation between sieves)."""
    p = np.array(passing, float)[::-1]
    logd = np.log(np.array(sieves, float))[::-1]
    return float(np.exp(np.interp(target, p, logd)))


def median_between(sieves, passing, p_low, p_high):
    return size_at_percent(sieves, passing, p_low + 0.5 * (p_high - p_low))


def layer_thickness(mass_fractions, rho_dry, total_thickness):
    s = sum(f / rho_dry[k] for k, f in mass_fractions.items())
    M = total_thickness / s
    return {k: f * M / rho_dry[k] for k, f in mass_fractions.items()}, M


def dominant(clay, silt, sand, gravel):
    d = {"Clay": clay, "Silt": silt, "Sand": sand, "Gravel": gravel}
    return max(d, key=d.get)


def utm_epsg(lon, lat):
    return (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1


def build_tss(tss, grab, P):
    num = [c for c in tss.columns if c != "Station"]
    t = tss.dropna(subset=["Station"]).copy()
    t = t[t[num].notna().any(axis=1)]
    if t.empty:
        return None, {}
    vals = t[num].astype(float)
    df = pd.DataFrame({"Station": t["Station"].astype(str)})
    for c in num:
        df[f"TSS_{c}_mgL"] = vals[c].values
    df["TSS_mean_mgL"] = vals.mean(axis=1).values
    df["c_mean_kgm3"] = df["TSS_mean_mgL"] / 1000
    silt_avg, clay_avg = float(grab["Silt_%"].mean()), float(grab["Clay_%"].mean())
    silt_share = silt_avg / (silt_avg + clay_avg) if (silt_avg + clay_avg) > 0 else 0.5
    df["c_silt_kgm3"] = df["c_mean_kgm3"] * silt_share
    df["c_clay_kgm3"] = df["c_mean_kgm3"] * (1 - silt_share)
    all_vals = vals.values[np.isfinite(vals.values)]
    c_mud = float(np.mean(all_vals)) / 1000
    summary = {f"TSS average all {all_vals.size} samples (mg/L)": float(np.mean(all_vals)),
               "c mud = TSS/1000 (kg/m3)": c_mud, "Bed silt average (%)": silt_avg, "Bed clay average (%)": clay_avg,
               "Silt share of mud": silt_share, "Clay share of mud": 1 - silt_share,
               "c silt (kg/m3)": c_mud * silt_share, "c clay (kg/m3)": c_mud * (1 - silt_share),
               "Density effect dRho = c(1-rho_w/rho_s) (kg/m3)": c_mud * (1 - P["rho_w"] / P["rho_s"])}
    return df, summary


def build_grab(grab, sand, gravel, P):
    from pyproj import Transformer
    to_utm = Transformer.from_crs(4326, P["epsg_utm"], always_xy=True)
    s_sv = sieves_of(sand)
    g_sv = sieves_of(gravel)
    s_sizes = [s for s, _ in s_sv]
    cut_idx = s_sizes.index(P["cut"])
    sand_rows = {str(r["Sample"]): [r[c] for _, c in s_sv] for _, r in sand.iterrows()}
    grav_rows = {str(r["Sample"]): [r[c] for _, c in g_sv] for _, r in gravel.iterrows()}
    rows, problems = [], []
    for _, g in grab.iterrows():
        gs = str(g["Sample"])
        lat, lon = g["Lat_deg"], g["Lon_deg"]
        clay, silt, sandp, grav = (float(g[c]) if pd.notna(g[c]) else 0.0 for c in ("Clay_%", "Silt_%", "Sand_%", "Gravel_%"))
        E, N = to_utm.transform(lon, lat)
        p = sand_rows.get(gs)
        if p is None or any(pd.isna(x) for x in p):
            problems.append(f"{gs}: no complete sand sieve curve")
            continue
        p = [float(x) for x in p]
        p2, pcut, p63 = p[0], p[cut_idx], p[-1]
        fine_share = (pcut - p63) / (p2 - p63) if p2 != p63 else 0.5
        d50_sand = median_between(s_sizes, p, p63, p2) * 1000
        d50_fine = median_between(s_sizes, p, p63, pcut) * 1000
        d50_coarse = median_between(s_sizes, p, pcut, p2) * 1000
        d50_gravel = np.nan
        gp = grav_rows.get(gs)
        if gp is not None and grav >= P["gravel_min"] and not any(pd.isna(x) for x in gp):
            gp = [float(x) for x in gp]
            d50_gravel = median_between([s for s, _ in g_sv], gp, gp[-1], 100.0)
        tot = clay + silt + sandp + grav
        f_g = {"mud": (clay + silt) / tot, "sand_fine": sandp * fine_share / tot,
               "sand_coarse": sandp * (1 - fine_share) / tot, "gravel": grav / tot}
        th_g, M_g = layer_thickness(f_g, P["rho_dry"], P["t_total"])
        tot_ng = clay + silt + sandp
        f_ng = {"mud": (clay + silt) / tot_ng, "sand_fine": sandp * fine_share / tot_ng,
                "sand_coarse": sandp * (1 - fine_share) / tot_ng}
        th_ng, M_ng = layer_thickness(f_ng, P["rho_dry"], P["t_total"])
        rows.append({"Sample": gs, "Lat": lat, "Lon": lon, "UTM_E": E, "UTM_N": N,
                     "Clay_%": clay, "Silt_%": silt, "Sand_%": sandp, "Gravel_%": grav,
                     "Dominant": dominant(clay, silt, sandp, grav), "FineShare_%": fine_share * 100,
                     "D50_sand_um": d50_sand, "D50_fine_um": d50_fine, "D50_coarse_um": d50_coarse,
                     "D50_gravel_mm": d50_gravel, "M_with_gravel_kgm2": M_g,
                     "Th_mud_G": th_g["mud"], "Th_sandfine_G": th_g["sand_fine"],
                     "Th_sandcoarse_G": th_g["sand_coarse"], "Th_gravel_G": th_g["gravel"],
                     "M_no_gravel_kgm2": M_ng, "Th_mud_NG": th_ng["mud"], "Th_sandfine_NG": th_ng["sand_fine"],
                     "Th_sandcoarse_NG": th_ng["sand_coarse"]})
    df = pd.DataFrame(rows)
    if df.empty:
        return df, {}, problems
    w_f = df["Sand_%"] * df["FineShare_%"] / 100
    w_c = df["Sand_%"] * (1 - df["FineShare_%"] / 100)
    key = df["Sample"].isin(P["key"]) if P["key"] else df["Sample"].notna()
    kname = ", ".join(P["key"]) if P["key"] else "all"
    reps = {"Sand_Fine D50, all samples (um)": float(np.exp((np.log(df["D50_fine_um"]) * w_f).sum() / w_f.sum())),
            "Sand_Coarse D50, all samples (um)": float(np.exp((np.log(df["D50_coarse_um"]) * w_c).sum() / w_c.sum())),
            f"Sand_Coarse D50, key area {kname} (um)": float(np.exp(np.log(df.loc[key, "D50_coarse_um"]).mean())),
            f"Gravel D50, key area {kname} (mm)": float(df.loc[key, "D50_gravel_mm"].mean())}
    return df, reps, problems


def delft_table(tss_sum, reps, P):
    rv = list(reps.values())
    return pd.DataFrame([
        ["Sediment_Mud", "mud", "ws 0.4 mm/s, tcr,e 0.2-0.25 N/m2", P["rho_s"], P["rho_dry"]["mud"],
         round(tss_sum.get("c mud = TSS/1000 (kg/m3)", 0.0), 4)],
        ["Sand_Fine", "sand", f"D50 {rv[0]:.0f} um", P["rho_s"], P["rho_dry"]["sand_fine"], 0],
        ["Sand_Coarse", "sand", f"D50 {rv[2]:.0f} um", P["rho_s"], P["rho_dry"]["sand_coarse"], 0],
        ["Gravel", "bedload (.sed edit)", f"D50 {rv[3]:.1f} mm" if np.isfinite(rv[3]) else "D50 –", P["rho_s"],
         P["rho_dry"]["gravel"], 0],
    ], columns=["Fraction", "Type", "D50 / settling", "Specific density", "Dry bed density",
                "Initial & boundary c (kg/m3)"])


# ----------------------------------------------------------------------------------
# Output writers
# ----------------------------------------------------------------------------------
def excel_bytes(tss_df, tss_sum, grab_df, reps, settings):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        if tss_df is not None:
            tss_df.round(4).to_excel(xw, sheet_name="TSS", index=False)
            pd.DataFrame(list(tss_sum.items()), columns=["Item", "Value"]).to_excel(xw, sheet_name="TSS summary", index=False)
        grab_df.round(4).to_excel(xw, sheet_name="Grab samples & thickness", index=False)
        pd.DataFrame(list(reps.items()), columns=["Item", "Value"]).round(1).to_excel(xw, sheet_name="Representative D50", index=False)
        settings.to_excel(xw, sheet_name="Delft3D fractions", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                w = max((len(str(c.value)) for c in col if c.value is not None), default=8)
                ws.column_dimensions[col[0].column_letter].width = min(max(w + 2, 9), 60)
    return buf.getvalue()


def xyz_files(grab_df, utm_name):
    sets = {"with_gravel": {"mud": "Th_mud_G", "sand_fine": "Th_sandfine_G", "sand_coarse": "Th_sandcoarse_G",
                            "gravel": "Th_gravel_G"},
            "without_gravel": {"mud": "Th_mud_NG", "sand_fine": "Th_sandfine_NG", "sand_coarse": "Th_sandcoarse_NG"}}
    out = {}
    for case, cols in sets.items():
        for crs, (xc, yc, fmt) in {utm_name: ("UTM_E", "UTM_N", "{:.2f} {:.2f} {:.3f}\n"),
                                   "WGS84_lonlat": ("Lon", "Lat", "{:.7f} {:.7f} {:.3f}\n")}.items():
            for frac, col in cols.items():
                out[f"xyz/{case}/{crs}/{frac}_thick_samples.xyz"] = "".join(
                    fmt.format(r[xc], r[yc], r[col]) for _, r in grab_df.iterrows())
    return out


SHP_FIELDS = [("SAMPLE", "Sample", "C", 8, 0), ("LAT", "Lat", "N", 14, 7), ("LON", "Lon", "N", 14, 7),
              ("UTM_E", "UTM_E", "N", 12, 2), ("UTM_N", "UTM_N", "N", 12, 2),
              ("CLAY_P", "Clay_%", "N", 6, 1), ("SILT_P", "Silt_%", "N", 6, 1),
              ("SAND_P", "Sand_%", "N", 6, 1), ("GRAVEL_P", "Gravel_%", "N", 6, 1),
              ("DOMINANT", "Dominant", "C", 8, 0), ("FINESH_P", "FineShare_%", "N", 6, 1),
              ("D50_SAND", "D50_sand_um", "N", 8, 0), ("D50_FINE", "D50_fine_um", "N", 8, 0),
              ("D50_COARS", "D50_coarse_um", "N", 8, 0), ("D50_GRAVmm", "D50_gravel_mm", "N", 6, 1),
              ("TH_MUD_G", "Th_mud_G", "N", 8, 3), ("TH_SF_G", "Th_sandfine_G", "N", 8, 3),
              ("TH_SC_G", "Th_sandcoarse_G", "N", 8, 3), ("TH_GRAV_G", "Th_gravel_G", "N", 8, 3),
              ("TH_MUD_NG", "Th_mud_NG", "N", 8, 3), ("TH_SF_NG", "Th_sandfine_NG", "N", 8, 3),
              ("TH_SC_NG", "Th_sandcoarse_NG", "N", 8, 3)]


def voronoi_cells(grab_df, buffer_m):
    from shapely.geometry import MultiPoint, Point, box
    from shapely.ops import voronoi_diagram
    pts = [Point(e, n) for e, n in zip(grab_df["UTM_E"], grab_df["UTM_N"])]
    mp = MultiPoint(pts)
    minx, miny, maxx, maxy = mp.bounds
    env = box(minx - buffer_m, miny - buffer_m, maxx + buffer_m, maxy + buffer_m)
    if len(pts) == 1:
        return [env]
    vor = voronoi_diagram(mp, envelope=env)
    return [next(g for g in vor.geoms if g.contains(p)).intersection(env) for p in pts]


def shapefile_files(grab_df, cells_utm, epsg_utm, utm_name):
    import shapefile
    import shapely
    from pyproj import CRS, Transformer
    from shapely.geometry import LinearRing
    to_geo = Transformer.from_crs(epsg_utm, 4326, always_xy=True)
    prj = {"WGS84": CRS.from_epsg(4326).to_wkt("WKT1_ESRI"), utm_name: CRS.from_epsg(epsg_utm).to_wkt("WKT1_ESRI")}

    def record(r):
        return [0 if (t == "N" and (r[col] is None or (isinstance(r[col], float) and math.isnan(r[col])))) else r[col]
                for _, col, t, _, _ in SHP_FIELDS]

    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for crs in ("WGS84", utm_name):
            for kind in ("points", "areas"):
                base = os.path.join(tmp, f"GS_sediment_{kind}_{crs}")
                w = shapefile.Writer(base, shapeType=shapefile.POINT if kind == "points" else shapefile.POLYGON)
                for name, _, t, size, dec in SHP_FIELDS:
                    w.field(name, t, size, dec)
                for (_, r), cell in zip(grab_df.iterrows(), cells_utm):
                    if kind == "points":
                        w.point(*((r["Lon"], r["Lat"]) if crs == "WGS84" else (r["UTM_E"], r["UTM_N"])))
                    else:
                        geom = shapely.transform(cell, lambda xy: np.column_stack(to_geo.transform(xy[:, 0], xy[:, 1]))) \
                            if crs == "WGS84" else cell
                        ring = list(geom.exterior.coords)
                        if LinearRing(ring).is_ccw:
                            ring = ring[::-1]
                        w.poly([ring])
                    w.record(*record(r))
                w.close()
                with open(base + ".prj", "w") as fh:
                    fh.write(prj[crs])
                with open(base + ".cpg", "w") as fh:
                    fh.write("UTF-8")
                for ext in (".shp", ".shx", ".dbf", ".prj", ".cpg"):
                    with open(base + ext, "rb") as fh:
                        out[f"shapefiles/{crs}/{os.path.basename(base)}{ext}"] = fh.read()
    return out


def map_png(grab_df, cells_utm, utm_name, pie_r, label_d50, dpi=150):
    fig, ax = plt.subplots(figsize=(11, 9), dpi=dpi)
    for (_, r), cell in zip(grab_df.iterrows(), cells_utm):
        ax.add_patch(MplPolygon(list(cell.exterior.coords), closed=True, fc=COLORS[r["Dominant"]], alpha=0.35,
                                ec="#22304A", lw=1.2))
    for _, r in grab_df.iterrows():
        vals = [r["Clay_%"], r["Silt_%"], r["Sand_%"], r["Gravel_%"]]
        start = 90.0
        for v, name in zip(vals, ["Clay", "Silt", "Sand", "Gravel"]):
            if v <= 0:
                continue
            ang = v / sum(vals) * 360
            ax.add_patch(Wedge((r["UTM_E"], r["UTM_N"]), pie_r, start, start + ang, fc=COLORS[name], ec="white", lw=0.8))
            start += ang
        lab = r["Sample"] + (f'\nsand D50 {r["D50_sand_um"]:.0f} µm' if label_d50 else "")
        ax.text(r["UTM_E"], r["UTM_N"] - pie_r * 1.45, lab, ha="center", va="top", fontsize=8.5, fontweight="bold",
                color="#22304A")
    minx = min(c.bounds[0] for c in cells_utm)
    miny = min(c.bounds[1] for c in cells_utm)
    maxx = max(c.bounds[2] for c in cells_utm)
    maxy = max(c.bounds[3] for c in cells_utm)
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_aspect("equal")
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.set_xlabel(f"{utm_name} Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.set_title("Grab samples: bed composition (pies) and nearest-sample areas (colour = dominant fraction)",
                 fontsize=11)
    ax.legend(handles=[Patch(fc=c, label=k) for k, c in COLORS.items()], loc="upper left", fontsize=9)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    return buf.getvalue()


def template_bytes(tables):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        tables["grab"].to_excel(xw, sheet_name="Grab", index=False)
        tables["sand"].to_excel(xw, sheet_name="Sand_sieve", index=False)
        tables["gravel"].to_excel(xw, sheet_name="Gravel_sieve", index=False)
        tables["tss"].to_excel(xw, sheet_name="TSS", index=False)
        pd.DataFrame({"How to fill this file": [
            "Grab: one row per grab sample. Lat/Lon as decimal degrees (2.53) or DMS text ('2 31 48.81'). "
            "Clay/Silt/Sand/Gravel in % of the whole sample.",
            "Sand_sieve: % passing per sand sieve; column headers = sieve size in mm (e.g. '2 mm' … '0.063 mm'). "
            "Largest sieve = top of the sand range, smallest = bottom (0.063 mm).",
            "Gravel_sieve: % passing per gravel sieve (only samples with gravel data). The last column must be the 2 mm sieve.",
            "TSS: one row per station, one column per depth (mg/L). Any number of depth columns.",
            "Sample names must match between sheets."]}).to_excel(xw, sheet_name="README", index=False)
    return buf.getvalue()


def read_template(data):
    x = pd.ExcelFile(io.BytesIO(data))
    get = lambda *names: next((pd.read_excel(x, n) for n in x.sheet_names if n.lower().replace(" ", "_") in names), None)
    t = {"grab": get("grab", "grab_samples"), "sand": get("sand_sieve", "sand"), "gravel": get("gravel_sieve", "gravel"),
         "tss": get("tss")}
    base = empty_tables()
    for k, v in t.items():
        if v is not None:
            v.columns = [str(c) for c in v.columns]
            if k in ("sand", "gravel"):
                v = v.rename(columns={c: sieve_col(float(re.match(r"\s*([\d.]+)", c).group(1)))
                                      for c in v.columns if c != "Sample" and re.match(r"\s*[\d.]+", c)})
            if k == "grab":
                v["Lat"], v["Lon"] = v["Lat"].astype(str), v["Lon"].astype(str)
            base[k] = v
    return base


# ----------------------------------------------------------------------------------
# Step 1 — lab data
# ----------------------------------------------------------------------------------
T = ss.sed_tables
v = ss.sed_ver
with st.container(border=True):
    st.markdown("#### ① Lab data")
    a, b, c, d = st.columns([1.3, 1, 1, 1])
    a.caption("Tables start with the **Soilpro L26328** example. Edit cells directly, paste from Excel "
              "(Ctrl+V into a cell), or load your own lab report with the template.")
    b.download_button("⬇️ Excel template (current data)", template_bytes(T), "sediment_lab_data_template.xlsx",
                      width="stretch")
    up = c.file_uploader("Load lab data (Excel template)", type=["xlsx"], label_visibility="collapsed")
    if up is not None and ss.sed_loaded != (up.name, up.size):
        try:
            ss.sed_tables = read_template(up.getvalue())
            ss.sed_loaded = (up.name, up.size)
            ss.sed_ver += 1
            st.rerun()
        except Exception as e:
            c.error(f"Could not read {up.name}: {e}")
    if d.button("↺ Reset to example", width="stretch"):
        ss.sed_tables, ss.sed_loaded = example_tables(), None
        ss.sed_ver += 1
        st.rerun()

    t1, t2, t3, t4 = st.tabs(["Grab samples", "Sand sieve curves", "Gravel sieve curves", "TSS"])
    with t1:
        st.caption("Coordinates WGS84: decimal (2.5302) or DMS (2 31 48.81). Composition in %.")
        grab_in = st.data_editor(T["grab"], num_rows="dynamic", hide_index=True, width="stretch", key=f"sed_grab_{v}")
    with t2:
        st.caption("% passing. Columns = sieves in mm, from the top of the sand range (2 mm) down to 0.063 mm.")
        sand_in = st.data_editor(T["sand"], num_rows="dynamic", hide_index=True, width="stretch", key=f"sed_sand_{v}")
    with t3:
        st.caption("% passing for the gravel sieves; the last column must be the 2 mm sieve. Only samples with gravel data.")
        grav_in = st.data_editor(T["gravel"], num_rows="dynamic", hide_index=True, width="stretch", key=f"sed_grav_{v}")
    with t4:
        st.caption("TSS (mg/L) per station; one column per depth.")
        tss_in = st.data_editor(T["tss"], num_rows="dynamic", hide_index=True, width="stretch", key=f"sed_tss_{v}")

grab = grab_in.dropna(subset=["Sample"]).copy()
grab = grab[grab["Sample"].astype(str).str.strip() != ""]
grab["Lat_deg"] = grab["Lat"].map(parse_coord)
grab["Lon_deg"] = grab["Lon"].map(parse_coord)
bad = grab[grab["Lat_deg"].isna() | grab["Lon_deg"].isna()]["Sample"].tolist()
if bad:
    st.error(f"Coordinates not understood for: {', '.join(map(str, bad))}")
    st.stop()
if grab.empty:
    st.info("Enter at least one grab sample.")
    st.stop()
sand_sizes = [s for s, _ in sieves_of(sand_in)]
if len(sand_sizes) < 3:
    st.error("The sand sieve table needs at least 3 sieve columns.")
    st.stop()

# ----------------------------------------------------------------------------------
# Step 2 — settings
# ----------------------------------------------------------------------------------
with st.container(border=True):
    st.markdown("#### ② Settings")
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        st.markdown("**Layer & sand split**")
        t_total = st.number_input("Total loose sediment thickness above hard layer (m)", 0.01, 100.0, 2.0, 0.1)
        cut = st.selectbox("Sieve that splits Sand_Fine / Sand_Coarse (mm)", sand_sizes[1:-1],
                           index=sand_sizes[1:-1].index(0.3) if 0.3 in sand_sizes[1:-1] else 0)
        gravel_min = st.number_input("Report gravel D50 only where gravel ≥ (%)", 0.0, 100.0, 10.0, 1.0)
    with c2:
        st.markdown("**Dry bed density (kg/m³)**")
        rho_dry = {"mud": st.number_input("Mud", 100.0, 3000.0, 500.0, 50.0),
                   "sand_fine": st.number_input("Sand fine", 100.0, 3000.0, 1600.0, 50.0),
                   "sand_coarse": st.number_input("Sand coarse", 100.0, 3000.0, 1600.0, 50.0),
                   "gravel": st.number_input("Gravel", 100.0, 3000.0, 1800.0, 50.0)}
    with c3:
        st.markdown("**Densities & key area**")
        rho_w = st.number_input("Seawater density (kg/m³)", 900.0, 1100.0, 1025.0, 1.0)
        rho_s = st.number_input("Grain (specific) density (kg/m³)", 1000.0, 4000.0, 2650.0, 10.0)
        samples = grab["Sample"].astype(str).tolist()
        key = st.multiselect("Key-area samples (representative coarse sand & gravel D50)", samples,
                             default=[s for s in ("GS1", "GS2", "GS3") if s in samples])
    with c4:
        st.markdown("**Coordinates & outputs**")
        auto = utm_epsg(float(grab["Lon_deg"].mean()), float(grab["Lat_deg"].mean()))
        epsg_utm = st.number_input("Projected EPSG (auto = UTM zone of the samples)", 2000, 99999, auto, 1)
        try:
            from pyproj import CRS
            crs_u = CRS.from_epsg(int(epsg_utm))
            st.caption(crs_u.name)
            zone = re.search(r"UTM zone (\d+[NS])", crs_u.name)
            utm_name = f"UTM{zone.group(1)}" if zone else f"EPSG{int(epsg_utm)}"
        except Exception:
            st.error("Unknown EPSG code")
            st.stop()
        buffer_m = st.number_input("Nearest-sample areas extend past the samples (m)", 0.0, 100000.0, 250.0, 50.0)
        pie_r = st.number_input("Pie size on the map (m)", 1.0, 10000.0, 38.0, 2.0)
        label_d50 = st.checkbox("Show sand D50 under each sample", True)

P = dict(t_total=t_total, cut=float(cut), rho_dry=rho_dry, rho_w=rho_w, rho_s=rho_s, epsg_utm=int(epsg_utm),
         gravel_min=gravel_min, key=key)

# ----------------------------------------------------------------------------------
# Step 3 — results
# ----------------------------------------------------------------------------------
try:
    grab_df, reps, problems = build_grab(grab, sand_in, grav_in, P)
    tss_df, tss_sum = build_tss(tss_in, grab, P)
except Exception as e:
    st.error(f"Calculation failed: {e}")
    st.stop()
for pmsg in problems:
    st.warning(pmsg)
if grab_df.empty:
    st.stop()
settings = delft_table(tss_sum, reps, P)

with st.container(border=True):
    st.markdown("#### ③ Results")
    m = st.columns(4)
    for col, (k, val) in zip(m, reps.items()):
        col.metric(k.replace(" (um)", "").replace(" (mm)", ""),
                   "–" if not np.isfinite(val) else (f"{val:.0f} µm" if "(um)" in k else f"{val:.1f} mm"))
    r1, r2, r3, r4 = st.tabs(["Delft3D fractions", "Layer thickness", "Grab samples & D50", "TSS"])
    with r1:
        st.dataframe(settings, hide_index=True, width="stretch")
        st.caption(f"Representative D50 = mass-weighted geometric mean. Key area: {', '.join(key) or 'all samples'}.")
    with r2:
        th = grab_df[["Sample", "Dominant", "M_with_gravel_kgm2", "Th_mud_G", "Th_sandfine_G", "Th_sandcoarse_G",
                      "Th_gravel_G", "M_no_gravel_kgm2", "Th_mud_NG", "Th_sandfine_NG", "Th_sandcoarse_NG"]]
        st.dataframe(th.round(3), hide_index=True, width="stretch")
        st.caption(f"Thickness (m) per fraction; each row adds up to {t_total:g} m. _G = with gravel, _NG = without "
                   "gravel (renormalised). M = dry mass per m² (kg/m²).")
    with r3:
        st.dataframe(grab_df.drop(columns=[c for c in grab_df.columns if c.startswith(("Th_", "M_"))]).round(4),
                     hide_index=True, width="stretch")
    with r4:
        if tss_df is None:
            st.info("No TSS data entered.")
        else:
            st.dataframe(tss_df.round(4), hide_index=True, width="stretch")
            st.dataframe(pd.DataFrame(list(tss_sum.items()), columns=["Item", "Value"]).round(4), hide_index=True,
                         width="stretch")

# ----------------------------------------------------------------------------------
# Step 4 — map & export
# ----------------------------------------------------------------------------------
with st.container(border=True):
    st.markdown("#### ④ Map & export")
    with st.spinner("Building map, shapefiles and files…"):
        cells = voronoi_cells(grab_df, buffer_m)
        png = map_png(grab_df, cells, utm_name, pie_r, label_d50)
        xlsx = excel_bytes(tss_df, tss_sum, grab_df, reps, settings)
        xyz = xyz_files(grab_df, utm_name)
        shp = shapefile_files(grab_df, cells, int(epsg_utm), utm_name)

    def zip_of(files):
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
            for name, data in files.items():
                z.writestr(name, data)
        return b.getvalue()

    everything = {"sediment_tables.xlsx": xlsx, "GS_sediment_fractions_map.png": png, **xyz, **shp}
    e = st.columns(5)
    e[0].download_button("📦 All outputs (ZIP)", zip_of(everything), "sediment_outputs.zip", "application/zip",
                         type="primary", width="stretch")
    e[1].download_button("📊 Excel tables", xlsx, "sediment_tables.xlsx",
                         "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
    e[2].download_button("📍 QUICKIN .xyz (ZIP)", zip_of(xyz), "sediment_xyz.zip", "application/zip", width="stretch")
    e[3].download_button("🗺️ Shapefiles (ZIP)", zip_of(shp), "sediment_shapefiles.zip", "application/zip",
                         width="stretch")
    e[4].download_button("🖼️ Map PNG", png, "GS_sediment_fractions_map.png", "image/png", width="stretch")
    st.caption(f".xyz: thickness per fraction, with and without gravel, in {utm_name} and WGS84 lon/lat. "
               "Shapefiles: sample points + nearest-sample (Voronoi) areas, in WGS84 and "
               f"{utm_name}.")
    st.image(png, width="stretch")
