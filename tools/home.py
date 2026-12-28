import streamlit as st

st.title("🌊 Coastal Modelling — Data Processing")
st.markdown("Pre-processing tools that turn raw data into model-ready inputs. "
            "Pick a tool below or from the menu on the left.")

# One card per tool: (page file, icon, title, description, steps)
TOOLS = [
    ("tools/wind_wave.py", "🌬️", "Wind & wave data",
     "Extract wind and wave time series from NetCDF (ERA5, CMEMS…) at selected points.",
     "NetCDF → select points → U/V to speed & direction → time series & roses → Excel & maps"),
    ("tools/bathymetry.py", "🗺️", "Bathymetry: ASCII grid → CSV",
     "Turn an ESRI ASCII grid into a clean point file for model mesh / grid generation.",
     "ASCII grid → raster to points → coordinates → remove positive depths → CSV"),
    ("tools/tidal_phase.py", "🌊", "Tidal phases (dfsu)",
     "Find the time steps of spring/neap flood and ebb for each monsoon run.",
     "dfsu → point → water level graph → click 4 phases → time steps CSV & PNG"),
]

# Card style: square, soft rounded corners, light shadow (only on this page)
st.markdown("""
<style>
[class*="st-key-card"] {
    aspect-ratio: 1 / 1;          /* square: width = height */
    border-radius: 22px;          /* soft corners: bigger number = rounder */
    border: 1px solid #e6e9ef;
    background: #ffffff;
    box-shadow: 0 4px 14px rgba(16, 24, 40, 0.06);
    padding: 22px 22px 16px 22px;
    transition: transform .15s ease, box-shadow .15s ease;
}
[class*="st-key-card"]:hover {    /* small lift when the mouse is over a card */
    transform: translateY(-3px);
    box-shadow: 0 10px 24px rgba(16, 24, 40, 0.10);
}
[class*="st-key-card"] > div:last-child { margin-top: auto; }   /* "Open tool" stays at the bottom */
</style>
""", unsafe_allow_html=True)

N_COLS = 4   # cards per row: more columns = smaller squares
cols = st.columns(N_COLS, gap="medium")
for k, (page, icon, title, desc, steps) in enumerate(TOOLS):
    with cols[k % N_COLS].container(border=True, key=f"card_{k}"):
        st.markdown(f"### {icon} {title}")
        st.write(desc)
        st.caption(steps)
        st.page_link(page, label="Open tool", icon=":material/arrow_forward:")

with cols[len(TOOLS) % N_COLS].container(border=True, key="card_more"):
    st.markdown("### 🚧 More coming")
    st.write("New pre-processing tools will be added here step by step.")
    st.caption("Ideas: tide data, river discharge, coastline / boundary preparation, model output post-processing")
