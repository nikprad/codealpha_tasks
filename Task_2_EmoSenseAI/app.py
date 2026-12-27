"""EmoSense AI Streamlit entry point."""

import streamlit as st

st.set_page_config(
    page_title="EmoSense AI",
    page_icon=":material/graphic_eq:",
    layout="wide",
)

pages = {
    "Overview": [
        st.Page(
            "app_pages/_dashboard.py",
            title="Executive Dashboard",
            icon=":material/dashboard:",
            url_path="dashboard",
            default=True,
        ),
        st.Page(
            "app_pages/_prediction.py",
            title="Emotion Prediction",
            icon=":material/psychology:",
            url_path="prediction",
        ),
    ],
    "Explore": [
        st.Page(
            "app_pages/_dataset.py",
            title="Dataset Explorer",
            icon=":material/database:",
            url_path="dataset",
        ),
        st.Page(
            "app_pages/_laboratory.py",
            title="Model Laboratory",
            icon=":material/science:",
            url_path="model-lab",
        ),
        st.Page(
            "app_pages/_performance.py",
            title="Model Performance",
            icon=":material/analytics:",
            url_path="performance",
        ),
        st.Page(
            "app_pages/_features.py",
            title="Audio Features",
            icon=":material/tune:",
            url_path="features",
        ),
    ],
    "Information": [
        st.Page(
            "app_pages/_about.py",
            title="About Project",
            icon=":material/info:",
            url_path="about",
        ),
    ],
}

page = st.navigation(pages, position="sidebar")
st.sidebar.title("EmoSense AI")
st.sidebar.caption("Speech Emotion Intelligence")
page.run()
