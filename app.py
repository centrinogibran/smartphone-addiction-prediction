"""Smartphone Usage & Addiction Prediction - Streamlit entry point."""

import streamlit as st

from utils.artifacts import artifacts_available, load_metadata
from utils.config import PROJECT_TITLE, ROOT_DIR
from utils.ui import inject_css, render_footer, render_sidebar_brand

st.set_page_config(
    page_title=PROJECT_TITLE,
    page_icon=str(ROOT_DIR / "assets" / "logo.png"),
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()
st.logo(str(ROOT_DIR / "assets" / "logo.png"), size="large")

if not artifacts_available():
    st.error(
        "The trained model artifacts are missing. Run `python train.py` from the "
        "project root, then reload this page."
    )
    st.stop()

metadata = load_metadata()
render_sidebar_brand(metadata)

pages = {
    "Overview": [
        st.Page(
            "views/home.py",
            title="Dashboard",
            icon=":material/space_dashboard:",
            default=True,
        ),
    ],
    "Prediction": [
        st.Page(
            "views/prediction.py",
            title="Single Prediction",
            icon=":material/online_prediction:",
        ),
    ],
    "Evaluation": [
        st.Page(
            "views/model_performance.py",
            title="Model Performance",
            icon=":material/query_stats:",
        ),
    ],
    "Exploration": [
        st.Page(
            "views/data_analysis.py",
            title="Data Analysis",
            icon=":material/bar_chart:",
        ),
    ],
    "Project": [
        st.Page(
            "views/about.py",
            title="About Project",
            icon=":material/info:",
        ),
    ],
}

page = st.navigation(pages)
page.run()
render_footer()
