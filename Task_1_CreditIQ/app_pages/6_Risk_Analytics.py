import pandas as pd
import plotly.express as px
import streamlit as st
from src.ui import inject_global_css, style_plotly_figure

inject_global_css()

from src.data_loader import BAD_RISK, GOOD_RISK, TARGET_COLUMN, load_dataset
from src.utils import REPORTS_DIR

try:
    data = load_dataset()
except Exception as exc:
    st.error(f"Risk analytics could not load the validated dataset: {exc}")
    st.stop()

predictions_path = REPORTS_DIR / "test_predictions.csv"
comparison_path = REPORTS_DIR / "model_comparison.csv"

st.caption("Historical class distribution and actual holdout error patterns.")
if predictions_path.exists() and comparison_path.exists():
    predictions = pd.read_csv(predictions_path)
    comparison = pd.read_csv(comparison_path)
    model_names = comparison["model"].tolist()
    selected = st.selectbox("Risk model", model_names)
    selected_predictions = predictions.loc[predictions["model"] == selected]
else:
    selected_predictions = None

left, right = st.columns(2)
with left:
    counts = data[TARGET_COLUMN].value_counts().rename_axis("Risk").reset_index(name="Customers")
    figure = style_plotly_figure(
        px.bar(
            counts,
            x="Risk",
            y="Customers",
            color="Risk",
            title="Historical risk distribution",
            color_discrete_map={GOOD_RISK: "#3B82F6", BAD_RISK: "#DC2626"},
        ),
        height=350,
        title="Historical risk distribution",
    )
    with st.card("Historical distribution", icon=":material/pie_chart:", caption="Validated source records"):
        st.plotly_chart(
            figure,
            width="stretch",
            alt="Historical good and bad credit record distribution",
        )

with right:
    if selected_predictions is not None:
        actual_bad = selected_predictions["actual"].eq(BAD_RISK)
        bad_rows = selected_predictions.loc[actual_bad]
        outcome = pd.DataFrame(
            {
                "Outcome": ["Correctly detected", "Missed bad-risk cases"],
                "Count": [
                    int(bad_rows["predicted"].eq(BAD_RISK).sum()),
                    int(bad_rows["predicted"].eq(GOOD_RISK).sum()),
                ],
            }
        )
        figure = style_plotly_figure(
            px.bar(
                outcome,
                x="Outcome",
                y="Count",
                color="Outcome",
                title=f"Bad-risk outcomes — {selected}",
            ),
            height=350,
            title="Bad-risk outcome",
        )
        with st.card("Bad-risk outcomes", icon=":material/error_outline:", caption=f"Selected model: {selected}"):
            st.plotly_chart(
                figure,
                width="stretch",
                alt=f"Correct detections and missed bad-risk cases for {selected}",
            )
    else:
        st.info("Run training to generate holdout predictions.")

if selected_predictions is not None:
    rows = selected_predictions

    false_negatives = int(
        (rows["actual"].eq(BAD_RISK) & rows["predicted"].eq(GOOD_RISK)).sum()
    )
    false_positives = int(
        (rows["actual"].eq(GOOD_RISK) & rows["predicted"].eq(BAD_RISK)).sum()
    )
    source_cost = false_negatives * 5 + false_positives

    with st.container(horizontal=True):
        st.metric("Bad-risk misses", false_negatives, border=True)
        st.metric("Good-risk false alarms", false_positives, border=True)
        st.metric("UCI cost units", source_cost, border=True)

    st.caption(
        "UCI cost units use the source asymmetric matrix: a bad-risk applicant "
        "classified as good costs 5; the reverse costs 1."
    )
