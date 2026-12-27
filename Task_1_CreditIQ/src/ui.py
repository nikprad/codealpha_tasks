"""Centralized presentation helpers for the CreditIQ Streamlit application."""

from __future__ import annotations

from collections.abc import Iterable

import plotly.graph_objects as go
import streamlit as st

PRIMARY = "#2563EB"
SECONDARY = "#3B82F6"
BACKGROUND = "#F3F6FC"
CARD = "#FFFFFF"
TEXT = "#172033"
SECONDARY_TEXT = "#64748B"
SUCCESS = "#16A34A"
WARNING = "#F59E0B"
DANGER = "#DC2626"
BORDER = "#E5EAF2"
NAVY = "#101B33"


def inject_global_css() -> None:
    st.html(
        f"""
        <style>
        :root {{
            --creditiq-primary: {PRIMARY};
            --creditiq-navy: {NAVY};
            --creditiq-bg: {BACKGROUND};
            --creditiq-card: {CARD};
            --creditiq-text: {TEXT};
            --creditiq-muted: {SECONDARY_TEXT};
            --creditiq-border: {BORDER};
        }}

        [data-testid="stAppViewContainer"] {{
            background: {BACKGROUND};
        }}

        [data-testid="stHeader"] {{
            background: rgba(243, 246, 252, 0.96);
            border-bottom: 1px solid {BORDER};
        }}

        [data-testid="stSidebar"] {{
            background: {NAVY};
            border-right: 1px solid rgba(255, 255, 255, 0.06);
        }}

        [data-testid="stSidebar"] * {{
            color: #E7EDF7;
        }}

        [data-testid="stSidebar"] [data-testid="stSidebarNav"] {{
            padding-top: 0.25rem;
        }}

        [data-testid="stSidebar"] [data-testid="stSidebarNav"] a {{
            border-radius: 10px;
            margin: 3px 8px;
            padding: 8px 10px;
            min-height: 42px;
            transition: background 160ms ease, color 160ms ease;
        }}

        [data-testid="stSidebar"] [data-testid="stSidebarNav"] a:hover {{
            background: rgba(37, 99, 235, 0.16);
        }}

        [data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] {{
            background: {PRIMARY};
            box-shadow: 0 8px 18px rgba(37, 99, 235, 0.24);
        }}

        [data-testid="stMetric"] {{
            background: {CARD};
            border: 1px solid {BORDER};
            border-radius: 14px;
            box-shadow: 0 6px 18px rgba(23, 32, 51, 0.055);
            padding: 18px 20px;
            min-height: 118px;
        }}

        [data-testid="stMetricLabel"] {{
            color: {SECONDARY_TEXT};
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            text-transform: uppercase;
        }}

        [data-testid="stMetricValue"] {{
            color: {TEXT};
            font-size: 2rem;
            font-weight: 750;
        }}

        [data-testid="stMetricDelta"] {{
            font-weight: 700;
        }}

        [data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"] {{
            border-radius: 14px;
        }}

        [data-testid="stDataFrame"] {{
            border: 1px solid {BORDER};
            border-radius: 12px;
            overflow: hidden;
        }}

        [data-testid="stDataFrame"] thead tr {{
            background: #F8FAFD;
        }}

        [data-testid="stTabs"] [role="tablist"] {{
            border-bottom: 1px solid {BORDER};
            gap: 8px;
        }}

        [data-testid="stTabs"] [role="tab"][aria-selected="true"] {{
            color: {PRIMARY};
            border-bottom-color: {PRIMARY};
        }}

        .creditiq-header {{
            margin-bottom: 18px;
        }}

        .creditiq-header h1 {{
            color: {TEXT};
            font-size: 2rem;
            line-height: 1.15;
            margin: 0 0 6px 0;
            letter-spacing: -0.025em;
        }}

        .creditiq-header p {{
            color: {SECONDARY_TEXT};
            margin: 0;
            font-size: 0.98rem;
        }}

        .creditiq-brand {{
            padding: 10px 10px 4px 10px;
        }}

        .creditiq-brand-subtitle {{
            color: #AFC0DC !important;
            font-size: 0.76rem;
            letter-spacing: 0.02em;
            margin: 6px 8px 14px 8px;
        }}

        .creditiq-section-card {{
            background: {CARD};
            border: 1px solid {BORDER};
            border-radius: 14px;
            box-shadow: 0 6px 18px rgba(23, 32, 51, 0.055);
            padding: 18px 20px;
        }}

        .creditiq-page-badge {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: #EAF2FF;
            color: {PRIMARY};
            border: 1px solid #CFE0FF;
            border-radius: 999px;
            padding: 6px 10px;
            font-size: 0.75rem;
            font-weight: 700;
        }}

        .creditiq-result-card {{
            border: 1px solid {BORDER};
            border-left: 5px solid {PRIMARY};
            border-radius: 14px;
            background: {CARD};
            box-shadow: 0 8px 22px rgba(23, 32, 51, 0.06);
            padding: 18px 20px;
        }}

        .creditiq-result-card.danger {{
            border-left-color: {DANGER};
        }}

        .stButton > button, .stDownloadButton > button {{
            border-radius: 10px;
            min-height: 44px;
            font-weight: 700;
            transition: transform 150ms ease, box-shadow 150ms ease;
        }}

        .stButton > button[kind="primary"] {{
            box-shadow: 0 8px 18px rgba(37, 99, 235, 0.18);
        }}

        .stButton > button:hover, .stDownloadButton > button:hover {{
            transform: translateY(-1px);
        }}

        [data-testid="stExpander"] {{
            border: 1px solid {BORDER};
            border-radius: 12px;
            background: {CARD};
        }}
        </style>
        """
    )


def page_header(
    title: str,
    subtitle: str,
    badge: str = "Educational analysis",
) -> None:
    left, right = st.columns([5, 1], vertical_alignment="bottom")
    with left:
        st.html(
            f"""
            <div class="creditiq-header">
                <h1>{title}</h1>
                <p>{subtitle}</p>
            </div>
            """
        )
    with right:
        st.html(
            f"""
            <div style="text-align:right;">
                <span class="creditiq-page-badge">
                    :material/verified: {badge}
                </span>
            </div>
            """
        )


def section_header(title: str, icon: str = "analytics", subtitle: str | None = None) -> None:
    st.subheader(title, icon=f":material/{icon}:")
    if subtitle:
        st.caption(subtitle)


def style_plotly_figure(
    figure: go.Figure,
    *,
    height: int = 360,
    title: str | None = None,
) -> go.Figure:
    figure.update_layout(
        title={
            "text": title or figure.layout.title.text or "",
            "x": 0,
            "xanchor": "left",
            "font": {"size": 16, "color": TEXT},
        },
        height=height,
        margin={"l": 24, "r": 24, "t": 52, "b": 36},
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        font={"family": "Inter, Plus Jakarta Sans, sans-serif", "color": TEXT},
        hoverlabel={
            "bgcolor": NAVY,
            "font": {"color": "#FFFFFF"},
            "bordercolor": NAVY,
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
    )
    figure.update_xaxes(showgrid=False, linecolor=BORDER, tickfont={"color": SECONDARY_TEXT})
    figure.update_yaxes(gridcolor=BORDER, linecolor=BORDER, tickfont={"color": SECONDARY_TEXT})
    return figure


def metric_row(items: Iterable[tuple[str, str]]) -> None:
    values = list(items)
    columns = st.columns(len(values), border=True)
    for column, (label, value) in zip(columns, values, strict=True):
        with column:
            st.metric(label, value)
