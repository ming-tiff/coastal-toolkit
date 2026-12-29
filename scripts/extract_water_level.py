# Extract the water level at one point from big MIKE .dfsu files → small CSV files for the web app
#
# Use this when the .dfsu files are too big to upload (Streamlit Cloud has ~2.7 GB memory).
# Run it on the computer that holds the MIKE results:
#     pip install mikeio pyproj pandas numpy
#     python extract_water_level.py
# Then, in the app: Tidal phases (dfsu) → Data source "Water level CSV" → upload Water_level_<MONSOON>.csv
# The Timestep column is the dfsu time step (0 = first step), used later by scripts/extract_currents.py.

import glob
import os
import re

import numpy as np
import pandas as pd

# ============================================================ SETTINGS – change only this part
DFSU_DIR = r"D:\Mike\Result"                    # folder with the HD .dfsu files
SEASONS = ["NEM", "IM", "SWM"]                  # one file per monsoon, found by name (HD-NEM.dfsu, NEM_HD.dfsu …)
REF_LON, REF_LAT = 104.147536, 2.815948         # point (lon/lat WGS84) – ADCP off Kampung Tekek
MESH_EPSG = None                                # None = read from the dfsu; or e.g. 32648 (UTM 48N), 4326 (lon/lat)
OUT_DIR = DFSU_DIR                              # where the CSV files are written
# =============================================================================================


def find_file(season):
    files = glob.glob(os.path.join(DFSU_DIR, "*.dfsu"))
    for f in files:
        tokens = [t.lower() for t in re.split(r"[^A-Za-z0-9]+", os.path.splitext(os.path.basename(f))[0]) if t]
        if season.lower() in tokens:
            return f
    return None


def main():
    import mikeio
    from pyproj import CRS, Transformer
    os.makedirs(OUT_DIR, exist_ok=True)
    for season in SEASONS:
        f = find_file(season)
        if f is None:
            print(f"{season}: no .dfsu with '{season}' in its name in {DFSU_DIR} – skipped")
            continue
        hd = mikeio.open(f)
        g = hd.geometry
        crs = CRS.from_epsg(MESH_EPSG) if MESH_EPSG else (CRS.from_epsg(4326) if g.is_geo else CRS.from_wkt(g.projection_string))
        x, y = Transformer.from_crs(4326, crs, always_xy=True).transform(REF_LON, REF_LAT)
        el = int(np.atleast_1d(g.find_index(x=x, y=y))[0])
        item = next((i.name for i in hd.items if any(k in i.name.lower() for k in ("surface elevation", "water level"))),
                    None)
        if item is None:
            print(f"{season}: no water level item in {f}: {[i.name for i in hd.items]}")
            continue
        print(f"{season}: reading '{item}' at element {el} from {os.path.basename(f)} "
              f"({os.path.getsize(f) / 1e9:.2f} GB, {hd.n_timesteps} time steps) …")
        ds = hd.read(items=[item], elements=[el])
        s = pd.Series(np.asarray(ds[0].to_numpy(), float).ravel(), index=pd.DatetimeIndex(hd.time), name="WL_m")
        out = os.path.join(OUT_DIR, f"Water_level_{season}.csv")
        s.to_frame().assign(Timestep=np.arange(len(s)))[["Timestep", "WL_m"]].to_csv(out, index_label="Time")
        print(f"   → {out}  ({os.path.getsize(out) / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
