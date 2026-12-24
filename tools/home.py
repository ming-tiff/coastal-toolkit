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
]

cols = st.columns(3)
for k, (page, icon, title, desc, steps) in enumerate(TOOLS):
    with cols[k % 3].container(border=True):
        st.markdown(f"### {icon} {title}")
        st.write(desc)
        st.caption(steps)
        st.page_link(page, label="Open tool", icon=":material/arrow_forward:")

with cols[len(TOOLS) % 3].container(border=True):
    st.markdown("### 🚧 More coming")
    st.write("New pre-processing tools will be added here step by step.")
    st.caption("Ideas: tide data, river discharge, coastline / boundary preparation, model output post-processing")
