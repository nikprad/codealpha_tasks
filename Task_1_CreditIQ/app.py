"""CreditIQ Streamlit application entry point."""

from __future__ import annotations

import streamlit as st
from src.config import APP_SUBTITLE
from src.ui import inject_global_css

st.set_page_config(
    page_title="CreditIQ — Intelligent Credit Scoring",
    page_icon=":material/monitoring:",
    layout="wide",
)

pages = {
    "Analytics": [
        st.Page(
            "app_pages/1_Executive_Overview.py",
            title="Executive Overview",
            icon=":material/dashboard:",
            url_path="overview",
        ),
        st.Page(
            "app_pages/2_Credit_Risk_Assessment.py",
            title="Credit Risk Assessment",
            icon=":material/analytics:",
            url_path="assessment",
        ),
        st.Page(
            "app_pages/3_Dataset_Intelligence.py",
            title="Dataset Intelligence",
            icon=":material/table_view:",
            url_path="dataset-intelligence",
        ),
    ],
    "Model Governance": [
        st.Page(
            "app_pages/4_Model_Laboratory.py",
            title="Model Laboratory",
            icon=":material/monitoring:",
            url_path="model-laboratory",
        ),
        st.Page(
            "app_pages/5_Explainable_AI.py",
            title="Explainable AI",
            icon=":material/insights:",
            url_path="explainable-ai",
        ),
        st.Page(
            "app_pages/6_Risk_Analytics.py",
            title="Risk Analytics",
            icon=":material/monitoring:",
            url_path="risk-analytics",
        ),
        st.Page(
            "app_pages/7_Reports_Documentation.py",
            title="Reports & Documentation",
            icon=":material/info:",
            url_path="reports-documentation",
        ),
    ],
}

inject_global_css()
st.logo("assets/creditiq_logo.svg", size="medium")

navigation = st.navigation(pages, position="sidebar")

with st.sidebar:
    st.markdown(
        '<div class="creditiq-brand-subtitle">Intelligent Credit Risk Analytics</div>',
        unsafe_allow_html=True,
    )
    st.divider(gap="small")
    st.caption("Project 1.0.0")
    st.badge("Educational use", icon=":material/school:", color="orange")

page_titles = {
    "Executive Overview": (
        "Credit Risk Overview",
        "A consolidated view of the UCI credit dataset and measured model performance.",
    ),
    "Credit Risk Assessment": (
        "Credit Risk Assessment",
        "Build a validated customer profile and generate an educational model assessment.",
    ),
    "Dataset Intelligence": (
        "Dataset Intelligence",
        "Explore the authentic UCI German Credit dataset, distributions and relationships.",
    ),
    "Model Laboratory": (
        "Model Laboratory",
        "Compare actual holdout performance and inspect model error behavior.",
    ),
    "Explainable AI": (
        "Explainable AI",
        "Review aggregate feature importance and transparent local contribution outputs.",
    ),
    "Risk Analytics": (
        "Risk Analytics",
        "Analyze actual holdout misses, false alarms and source-documented cost units.",
    ),
    "Reports & Documentation": (
        "Reports & Documentation",
        "Download evaluation artifacts and review project methodology.",
    ),
}
title, subtitle = page_titles.get(
    navigation.title,
    (navigation.title, "Educational UCI German Credit analytics"),
)
st.html(
    f"""
    <div class="creditiq-header">
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """
)

navigation.run()
