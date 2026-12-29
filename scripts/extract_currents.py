# Extract the current field (U, V, speed, direction) of every tidal phase time step from MIKE .dfsu files
#
# Run it on the computer that holds the MIKE results:
#     pip install mikeio pyproj pandas numpy
#     python extract_currents.py
#
# Input : Tidal_phase_times.csv exported by the web app (Tidal phases tool) – columns Monsoon, Phase, Time, Timestep
#         and the HD .dfsu of each monsoon (found in DFSU_DIR by its name: HD-NEM.dfsu, NEM_HD.dfsu …)
# Output: one CSV per monsoon and phase, e.g. Currents_NEM_Spring_Flood.csv, with columns
#         Lon, Lat, U, V, Speed, Direction   (direction = where the current flows TO, degrees clockwise from north)
#         The first line holds the monsoon, phase, time and time step.
# Then, in the web app: Current maps → upload all Currents_*.csv files.

import glob
import os
import re

import numpy as np
import pandas as pd

# ============================================================ SETTINGS – change only this part
DFSU_DIR = r"D:\Mike\Result"                    # folder with the HD .dfsu files
PHASE_CSV = r"D:\Mike\Result\Tidal_phase_times.csv"   # exported by the web app (Tidal phases → Phase time steps CSV)
MESH_EPSG = None                                # None = read from the dfsu; or e.g. 32648 (UTM 48N), 4326 (lon/lat)
LAYER = "top"                                   # 3D results only: "top", "bottom" or a layer number; ignored for 2D
CROP = None                                     # None = whole mesh, or (lon_min, lon_max, lat_min, lat_max) to cut the area
DECIMALS = 4                                    # decimals for U, V, speed (m/s)
OUT_DIR = os.path.join(DFSU_DIR, "Currents_csv")
# =============================================================================================


def find_file(season):
    for f in glob.glob(os.path.join(DFSU_DIR, "*.dfsu")):
        tokens = [t.lower() for t in re.split(r"[^A-Za-z0-9]+", os.path.splitext(os.path.basename(f))[0]) if t]
        if season.lower() in tokens:
            return f
    return None


def pick_item(items, *keys):
    for k in keys:
        for name in items:
            if k in name.lower():
                return name
    return None


def main():
    import mikeio
    from pyproj import CRS, Transformer
    phases = pd.read_csv(PHASE_CSV, parse_dates=["Time"])
    os.makedirs(OUT_DIR, exist_ok=True)
    for season, rows in phases.groupby("Monsoon", sort=False):
        f = find_file(str(season))
        if f is None:
            print(f"{season}: no .dfsu with '{season}' in its name in {DFSU_DIR} – skipped")
            continue
        hd = mikeio.open(f)
        names = [i.name for i in hd.items]
        u_item, v_item = pick_item(names, "u velocity", "u-velocity"), pick_item(names, "v velocity", "v-velocity")
        sp_item, dir_item = pick_item(names, "current speed"), pick_item(names, "current direction")
        if not (u_item and v_item) and not (sp_item and dir_item):
            print(f"{season}: no U/V velocity or current speed/direction items in {os.path.basename(f)}: {names}")
            continue
        items = [u_item, v_item] if u_item and v_item else [sp_item, dir_item]
        layered = hasattr(hd, "n_layers") and getattr(hd, "n_layers", 0)
        g0 = hd.geometry
        crs = CRS.from_epsg(MESH_EPSG) if MESH_EPSG else (CRS.from_epsg(4326) if g0.is_geo else CRS.from_wkt(g0.projection_string))
        to_ll = Transformer.from_crs(crs, 4326, always_xy=True)
        print(f"{season}: {os.path.basename(f)}  items {items}" + (f"  layer {LAYER}" if layered else ""))
        for _, r in rows.iterrows():
            step = int(r["Timestep"])
            kw = dict(items=items, time=step)
            if layered:
                kw["layers"] = LAYER
            ds = hd.read(**kw)
            a = np.asarray(ds[0].to_numpy(), float).ravel()
            b = np.asarray(ds[1].to_numpy(), float).ravel()
            if u_item and v_item:
                u, v = a, b
            else:                                   # MIKE current direction: towards, clockwise from north
                u, v = a * np.sin(np.radians(b)), a * np.cos(np.radians(b))
            xy = np.asarray(ds.geometry.element_coordinates)[:, :2]
            lon, lat = to_ll.transform(xy[:, 0], xy[:, 1])
            df = pd.DataFrame({"Lon": np.round(lon, 6), "Lat": np.round(lat, 6),
                               "U": np.round(u, DECIMALS), "V": np.round(v, DECIMALS)})
            df["Speed"] = np.round(np.hypot(df["U"], df["V"]), DECIMALS)
            df["Direction"] = np.round((np.degrees(np.arctan2(df["U"], df["V"])) + 360) % 360, 1)
            if CROP:
                x0, x1, y0, y1 = CROP
                df = df[(df.Lon >= x0) & (df.Lon <= x1) & (df.Lat >= y0) & (df.Lat <= y1)]
            t_file = pd.Timestamp(hd.time[step])
            if abs(t_file - pd.Timestamp(r["Time"])) > pd.Timedelta(minutes=1):
                print(f"   ! {r['Phase']}: time step {step} is {t_file} in the dfsu but {r['Time']} in the CSV")
            out = os.path.join(OUT_DIR, f"Currents_{season}_{r['Phase']}.csv")
            with open(out, "w", newline="") as fh:
                fh.write(f"# Monsoon={season}; Phase={r['Phase']}; Time={t_file:%Y-%m-%d %H:%M}; Timestep={step}\n")
                df.to_csv(fh, index=False)
            print(f"   {r['Phase']:<13} step {step:>6}  {t_file:%Y-%m-%d %H:%M}  "
                  f"max {df['Speed'].max():.2f} m/s  → {os.path.basename(out)} ({os.path.getsize(out) / 1e6:.1f} MB)")
    print("Saved in", os.path.abspath(OUT_DIR))


if __name__ == "__main__":
    main()
