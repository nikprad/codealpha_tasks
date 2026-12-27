import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

from src.data_loader import BAD_RISK
from src.utils import REPORTS_DIR
from src.ui import inject_global_css, style_plotly_figure

inject_global_css()

comparison_path = REPORTS_DIR / "model_comparison.csv"
predictions_path = REPORTS_DIR / "test_predictions.csv"

if not comparison_path.exists() or not predictions_path.exists():
    st.warning("Training reports are missing. Run `python train.py`.")
    st.stop()

comparison = pd.read_csv(comparison_path)
predictions = pd.read_csv(predictions_path)

st.caption(
    "Holdout metrics from the same stratified test split. Standard metrics use "
    "each model's training-only cost-selected threshold; *_at_0_50 columns show "
    "the same metrics at the conventional 0.50 threshold."
)
metric_columns = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
chart_data = comparison.melt(
    id_vars="model",
    value_vars=metric_columns,
    var_name="Metric",
    value_name="Score",
)
comparison_figure = style_plotly_figure(
    px.bar(
        chart_data,
        x="model",
        y="Score",
        color="Metric",
        barmode="group",
        range_y=[0, 1],
        title="Three-model holdout comparison",
    ),
    height=390,
    title="Three-model holdout comparison",
)
with st.card("Performance comparison", icon=":material/bar_chart:", caption="Holdout metrics and cross-validation context"):
    st.plotly_chart(comparison_figure, width="stretch", alt="Three-model holdout metric comparison")

with st.card("Evaluation table", icon=":material/table_chart:", caption="Measured results; no values are hardcoded"):
    st.dataframe(
        comparison,
        hide_index=True,
        column_config={
            column: st.column_config.NumberColumn(format="percent")
            for column in metric_columns
            + [f"{metric}_at_0_50" for metric in metric_columns]
            + ["cv_roc_auc_mean", "cv_roc_auc_std", "threshold"]
        },
        alt="Holdout and cross-validation metrics for all three models",
    )

comparison_csv = comparison.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download model comparison CSV",
    data=comparison_csv,
    file_name="creditiq_model_comparison.csv",
    mime="text/csv",
    icon=":material/download:",
)

model_names = comparison["model"].tolist()
selected_model = st.selectbox("Confusion matrix model", model_names)
selected = predictions.loc[predictions["model"] == selected_model]
matrix = pd.crosstab(
    pd.Categorical(selected["actual"], categories=["Good Credit Risk", "Bad Credit Risk"]),
    pd.Categorical(selected["predicted"], categories=["Good Credit Risk", "Bad Credit Risk"]),
)

left, right = st.columns(2)
with left:
    figure = style_plotly_figure(
        go.Figure(
            go.Heatmap(
                z=matrix.to_numpy(),
                x=["Predicted good", "Predicted bad"],
                y=["Actual good", "Actual bad"],
                text=matrix.to_numpy(),
                texttemplate="%{text}",
                colorscale=[[0, "#EEF4FF"], [1, "#2563EB"]],
                showscale=False,
            )
        ),
        height=360,
        title=f"{selected_model} confusion matrix",
    )
    with st.card("Confusion matrix", icon=":material/grid_on:", caption="Actual rows by predicted columns"):
        st.plotly_chart(
            figure,
            width="stretch",
            alt=f"Confusion matrix for {selected_model}",
        )

with right:
    figure = go.Figure()
    for model_name in model_names:
        rows = predictions.loc[predictions["model"] == model_name]
        fpr, tpr, _ = roc_curve(rows["actual"].eq(BAD_RISK), rows["bad_risk_score"])
        auc = float(comparison.loc[comparison["model"] == model_name, "roc_auc"].iloc[0])
        figure.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{model_name} ({auc:.3f})"))
    figure.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash"}, name="Chance"))
    figure = style_plotly_figure(
        figure,
        height=360,
        title="ROC curves",
    )
    figure.update_layout(
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
        xaxis_range=[0, 1],
        yaxis_range=[0, 1.02],
    )
    with st.card("ROC curves", icon=":material/ssid_chart:", caption="Bad-risk-positive sensitivity trade-off"):
        st.plotly_chart(
            figure,
            width="stretch",
            alt="ROC curves for the three holdout model predictions",
        )

with st.expander("Classification reports"):
    report_path = REPORTS_DIR / "classification_reports.json"
    if report_path.exists():
        reports = json.loads(report_path.read_text(encoding="utf-8"))
        st.code(reports[selected_model], language="text")
