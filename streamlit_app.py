# Coastal Modelling — Data Processing web app (entry point)
#
# The sidebar is only the menu. Every tool is one file in the "tools" folder.
# To add a new tool:
#   1. create tools/<your_tool>.py (write it like a normal Streamlit script, without st.set_page_config)
#   2. add one st.Page(...) line to PAGES below, in the section where it belongs
#   3. (optional) add it to the TOOLS list in tools/home.py so it gets a card on the Home page

import streamlit as st

st.set_page_config(page_title="Coastal Modelling · Data Processing", page_icon="🌊", layout="wide")

PAGES = {
    "": [
        st.Page("tools/home.py", title="Home", icon=":material/home:", default=True),
    ],
    "Metocean": [
        st.Page("tools/wind_wave.py", title="Wind & wave data", icon=":material/air:"),
    ],
    "Bathymetry": [
        st.Page("tools/bathymetry.py", title="ASCII grid → CSV", icon=":material/water:"),
    ],
    "Sediment": [
        st.Page("tools/sediment.py", title="Sediment fractions", icon=":material/grain:"),
    ],
    "Hydrodynamics": [
        st.Page("tools/tidal_phase.py", title="Tidal phases", icon=":material/waves:"),
        st.Page("tools/current_maps.py", title="Current maps", icon=":material/cyclone:"),
    ],
    # "Coming next": [
    #     st.Page("tools/tide.py", title="Tide data", icon=":material/tsunami:"),
    # ],
}

st.logo("assets/logo.png", icon_image="assets/icon.png", size="large")

# Light, rounded sidebar menu
st.markdown("""
<style>
[data-testid="stSidebar"] { background: #f6f8fb; border-right: 1px solid #e6e9ef; }
[data-testid="stSidebarNav"] a { border-radius: 10px; padding: 6px 10px; margin: 1px 6px; }
[data-testid="stSidebarNav"] a:hover { background: #eaf0fb; }
[data-testid="stSidebarNav"] a[aria-current="page"] { background: #dfe9fb; }
[data-testid="stSidebarNav"] a[aria-current="page"] span { color: #1a56db; font-weight: 600; }
[data-testid="stNavSectionHeader"] { font-size: 0.72rem; letter-spacing: .08em; text-transform: uppercase;
                                     color: #8a94a6; margin-top: 10px; }
</style>
""", unsafe_allow_html=True)

page = st.navigation(PAGES, position="sidebar", expanded=True)

with st.sidebar:
    st.caption("🌊 Coastal Modelling · Data Processing  \nPre-processing tools for coastal & ocean models")

page.run()
