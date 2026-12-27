import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import streamlit as st
from src.ui import inject_global_css, style_plotly_figure

from src.data_loader import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    DatasetDownloadError,
    load_dataset,
)


@st.cache_data
def get_data() -> pd.DataFrame:
    return load_dataset()

inject_global_css()

try:
    data = get_data()
except (DatasetDownloadError, FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
    st.error(f"Dataset could not be loaded: {exc}")
    st.stop()

missing = int(data[FEATURE_COLUMNS].isna().sum().sum())
with st.container(horizontal=True):
    st.metric("Records", f"{len(data):,}", border=True)
    st.metric("Columns", str(len(data.columns)), border=True)
    st.metric("Raw predictors", str(len(FEATURE_COLUMNS)), border=True)
    st.metric("Model inputs", str(len(MODEL_FEATURES)), border=True)
    st.metric("Missing values", f"{missing:,}", border=True)

with st.card("Dataset preview", icon=":material/database:", caption="Validated UCI source records"):
    st.dataframe(
        data,
        hide_index=True,
        height=320,
        alt="Validated UCI German Credit dataset preview",
    )

tab_preview, tab_statistics, tab_distribution = st.tabs(
    ["Data types", "Statistical summary", "Interactive distributions"]
)
with tab_preview:
    data_types = pd.DataFrame(
        {
            "Column": data.columns,
            "Data type": [str(dtype) for dtype in data.dtypes],
            "Missing": [int(data[column].isna().sum()) for column in data.columns],
        }
    )
    st.dataframe(
        data_types,
        hide_index=True,
        alt="Dataset column types and missing-value counts",
    )
with tab_statistics:
    st.dataframe(data.describe(include="all").transpose(), height=360)
with tab_distribution:
    left, right = st.columns(2)
    with left:
        counts = data[TARGET_COLUMN].value_counts().rename_axis("Credit risk").reset_index(name="Records")
        pie = style_plotly_figure(
            px.pie(
                counts,
                names="Credit risk",
                values="Records",
                hole=0.58,
                color="Credit risk",
                color_discrete_map={"Good Credit Risk": "#2563EB", "Bad Credit Risk": "#DC2626"},
            ),
            height=330,
            title="Credit-risk class balance",
        )
        with st.card("Class balance", icon=":material/donut_large:", caption="Source label distribution"):
            st.plotly_chart(pie, width="stretch", alt="Good and bad credit class balance")
    with right:
        correlations = data[NUMERIC_FEATURES].corr(numeric_only=True)
        figure = go.Figure(
            go.Heatmap(
                z=correlations,
                x=correlations.columns,
                y=correlations.index,
                colorscale="RdBu",
                zmin=-1,
                zmax=1,
            )
        )
        figure.update_layout(title="Numerical correlations")
        figure = style_plotly_figure(figure, height=330, title="Numerical correlations")
        with st.card("Correlation matrix", icon=":material/grid_view:", caption="Numerical predictor relationships"):
            st.plotly_chart(
                figure,
                width="stretch",
                alt="Correlation matrix among numerical credit predictors",
            )

feature = st.selectbox("Feature to inspect", FEATURE_COLUMNS)
if feature in NUMERIC_FEATURES:
    figure = px.histogram(
        data,
        x=feature,
        color=TARGET_COLUMN,
        marginal="box",
        title=f"{feature.replace('_', ' ').title()} by risk",
    )
else:
    grouped = data.groupby([feature, TARGET_COLUMN], observed=True).size().reset_index(name="Records")
    figure = px.bar(
        grouped,
        x=feature,
        y="Records",
        color=TARGET_COLUMN,
        barmode="group",
        title=f"{feature.replace('_', ' ').title()} by risk",
    )
figure = style_plotly_figure(
    figure,
    height=390,
    title=f"{feature.replace('_', ' ').title()} by risk",
)
with st.card("Feature distribution", icon=":material/insights:", caption="Source feature grouped by actual credit label"):
    st.plotly_chart(
        figure,
        width="stretch",
        alt=f"Distribution of {feature} grouped by credit risk",
    )
