import pandas as pd
import plotly.express as px
import joblib
import streamlit as st
from src.ui import inject_global_css, style_plotly_figure

from src.explainability import calculate_prediction_contributions
from src.utils import MODELS_DIR, REPORTS_DIR, best_model_name

inject_global_css()

importance_path = REPORTS_DIR / "feature_importance.csv"
if not importance_path.exists():
    st.warning("Run `python train.py` to generate model insights.")
    st.stop()

importance = pd.read_csv(importance_path)
model_names = importance["model"].drop_duplicates().tolist()
try:
    default_index = model_names.index(best_model_name())
except ValueError:
    default_index = 0

selected_model = st.selectbox(
    "Feature importance model",
    model_names,
    index=default_index,
)
selected = (
    importance.loc[importance["model"] == selected_model]
    .nlargest(15, "importance")
    .sort_values("importance")
)
importance_figure = style_plotly_figure(
    px.bar(
        selected,
        x="importance",
        y="feature",
        orientation="h",
        title=f"Top source-feature importance — {selected_model}",
        color_discrete_sequence=["#2563EB"],
    ),
    height=420,
    title=f"Top source-feature importance — {selected_model}",
)
with st.card("Aggregate importance", icon=":material/leaderboard:", caption="Source-feature ranking for the selected model"):
    st.plotly_chart(
        importance_figure,
        width="stretch",
        alt=f"Top aggregate source-feature importance for {selected_model}",
    )

with st.card("Interpretation guidance", icon=":material/menu_book:", caption="How to read model explanations"):
    left, right = st.columns(2)
    with left:
        st.markdown(
            "- Logistic Regression uses aggregated absolute coefficients.\n"
            "- Random Forest uses impurity-based importance.\n"
            "- Decision trees rank features used in splits."
        )
    with right:
        st.markdown(
            "- Importance is association, not causation.\n"
            "- Personal status/sex and foreign-worker fields are excluded from model inputs.\n"
            "- Correlated features can split importance."
        )

st.info(
    "Feature importance does not provide individual prediction explanations or "
    "calibrated lending decisions.",
)

st.subheader("Individual prediction explanation")
recent = st.session_state.get("recent_predictions", [])
if not recent:
    st.info("Generate a prediction in Credit Risk Assessment to see local contributions.")
else:
    latest = recent[0]
    profile = latest.get("profile")
    model_path = MODELS_DIR / "best_model.pkl"
    if profile is not None and model_path.exists():
        contributions, method = calculate_prediction_contributions(
            joblib.load(model_path), profile
        )
        if contributions is None:
            st.info(method)
        else:
            local = contributions.head(12).sort_values("contribution")
            local_figure = style_plotly_figure(
                px.bar(
                    local,
                    x="contribution",
                    y="feature",
                    orientation="h",
                    title=f"{method} — latest profile",
                    color="contribution",
                    color_continuous_scale=["#3B82F6", "#F5F7FB", "#DC2626"],
                    color_continuous_midpoint=0,
                ),
                height=420,
                title=f"{method} — latest profile",
            )
            with st.card("Latest local explanation", icon=":material/psychology:", caption="Contributions for the most recent assessment"):
                st.plotly_chart(
                    local_figure,
                    width="stretch",
                    alt="Local SHAP or supported feature-contribution estimates for the latest prediction",
                )
                st.caption(
                    "Positive values move toward bad-risk output (red); negative "
                    "values move toward good-risk output (blue). These are not "
                    "causal findings or an approval rationale."
                )
