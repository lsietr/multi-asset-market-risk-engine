"""Streamlit dashboard entry point.

Run with:  streamlit run app.py

Phase 0 placeholder. The dashboard is built in Phase 4 and will only ever
display results computed by the engine from real (or explicitly labelled
synthetic) data.
"""

import streamlit as st

st.set_page_config(page_title="Market Risk Engine", layout="wide")
st.title("Multi-Asset Portfolio Market Risk Engine")
st.info(
    "Phase 0: project skeleton only. No risk figures are computed yet, "
    "so none are displayed."
)
