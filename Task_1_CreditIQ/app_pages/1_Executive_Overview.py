import pandas as pd
import plotly.express as px
import streamlit as st
from src.ui import inject_global_css, style_plotly_figure

from src.data_loader import (
    BAD_RISK,
    GOOD_RISK,
    TARGET_COLUMN,
    DatasetDownloadError,
    load_dataset,
)
from src.utils import MODELS_DIR, REPORTS_DIR, best_model_name


@st.cache_data
def get_dataset() -> pd.DataFrame:
    return load_dataset()


@st.cache_data
def get_comparison() -> pd.DataFrame | None:
    path = REPORTS_DIR / "model_comparison.csv"
    return pd.read_csv(path) if path.exists() else None


inject_global_css()

try:
    data = get_dataset()
except (DatasetDownloadError, FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
    st.error(f"Dataset could not be loaded: {exc}")
    st.stop()

comparison = get_comparison()
good_count = int(data[TARGET_COLUMN].eq(GOOD_RISK).sum())
bad_count = int(data[TARGET_COLUMN].eq(BAD_RISK).sum())

if comparison is not None:
    best = comparison.sort_values("cv_roc_auc_mean", ascending=False).iloc[0]
    roc_auc = f"{float(best['roc_auc']):.2%}"
    bad_risk_recall = f"{float(best['recall']):.2%}"
else:
    roc_auc = "Not trained"
    bad_risk_recall = "Not trained"
baseline_accuracy = max(good_count, bad_count) / len(data)

with st.container(horizontal=True):
    st.metric("Total customers", f"{len(data):,}", border=True)
    st.metric("Good credit", f"{good_count:,}", border=True)
    st.metric("Bad credit", f"{bad_count:,}", border=True)
    st.metric("Best model ROC-AUC", roc_auc, border=True)
    st.metric("Bad-risk recall", bad_risk_recall, border=True)
    st.metric("70% baseline accuracy", f"{baseline_accuracy:.2%}", border=True)

left, right = st.columns([1.25, 1])
with left:
    class_counts = (
        data[TARGET_COLUMN]
        .value_counts()
        .rename_axis("Credit risk")
        .reset_index(name="Records")
    )
    figure = style_plotly_figure(
        px.bar(
        class_counts,
        x="Credit risk",
        y="Records",
        color="Credit risk",
        title="Credit-risk distribution",
        color_discrete_map={GOOD_RISK: "#3B82F6", BAD_RISK: "#DC2626"},
        ),
        height=330,
        title="Credit-risk distribution",
    )
    with st.card("Risk distribution", icon=":material/donut_large:", caption="Actual historical class balance"):
        st.plotly_chart(figure, width="stretch", alt="Good and bad credit record counts")

with right:
    model_ready = (MODELS_DIR / "best_model.pkl").exists()
    data_ready = (len(data) == 1000)
    with st.card("Platform status", icon=":material/verified:", caption="Validated artifact status"):
        st.success("Dataset ready" if data_ready else "Dataset validation warning")
        st.success("Model ready" if model_ready else "Run python train.py")
        st.caption(f"Best model: {best_model_name()}")
        st.caption("Selection: highest training CV ROC-AUC.")

with st.card("Customer data preview", icon=":material/table_view:", caption="First 12 validated records"):
    st.dataframe(
        data.head(12),
        hide_index=True,
        height=330,
        alt="Preview of 12 validated UCI German Credit records",
    )

recent = st.session_state.get("recent_predictions", [])
if recent:
    with st.card("Recent analysis", icon=":material/history:", caption="Most recent session predictions"):
        st.dataframe(
            pd.DataFrame(recent).drop(columns=["profile", "probabilities", "contributions"], errors="ignore"),
            hide_index=True,
            alt="Recent credit-risk assessment results in this session",
        )
