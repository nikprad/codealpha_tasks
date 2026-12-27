import plotly.graph_objects as go
import joblib
import json
import streamlit as st

from src.data_loader import (
    CATEGORY_DESCRIPTIONS,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    DatasetDownloadError,
    load_dataset,
)
from src.prediction import NUMERIC_RULES, predict_credit_risk, validate_prediction_input
from src.explainability import calculate_prediction_contributions
from src.reporting import prediction_report
from src.utils import MODELS_DIR, best_model_name
from src.ui import inject_global_css, style_plotly_figure


@st.cache_data
def get_data():
    return load_dataset()


def format_category(feature: str, value: str) -> str:
    description = CATEGORY_DESCRIPTIONS.get(feature, {}).get(value)
    return f"{value} — {description}" if description else value


inject_global_css()
st.info(
    "The result is an educational model output. Displayed probabilities are "
    "uncalibrated and must not be interpreted as individual lending confidence.",
    icon=":material/info:",
)

try:
    data = get_data()
except (DatasetDownloadError, FileNotFoundError, ValueError) as exc:
    st.error(f"Dataset could not be loaded: {exc}")
    st.stop()

model_path = MODELS_DIR / "best_model.pkl"
if not model_path.exists():
    st.warning("Run `python train.py` to generate the trained model first.")
    st.stop()
metadata_path = MODELS_DIR / "model_metadata.json"
if not metadata_path.exists():
    st.error("Model threshold metadata is missing. Run `python train.py`.")
    st.stop()
metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
thresholds = metadata.get("thresholds", {})
selected_threshold = thresholds.get(best_model_name())
if selected_threshold is None:
    st.error("The selected model's decision threshold is missing. Run `python train.py`.")
    st.stop()

with st.form("credit-profile-form", border=True):
    st.subheader("Financial profile", icon=":material/payments:")
    st.caption("Credit amount, duration and account characteristics")
    numeric_values = {}
    numeric_grid = st.columns(2)
    for index, feature in enumerate(NUMERIC_FEATURES):
        minimum, maximum = NUMERIC_RULES[feature]
        default = int(round(float(data[feature].median())))
        numeric_values[feature] = numeric_grid[index % 2].number_input(
            feature.replace("_", " ").title(),
            min_value=minimum,
            max_value=maximum,
            value=min(max(default, minimum), maximum),
            step=1,
        )

    categorical_values = {}
    st.subheader("Account and household", icon=":material/account_balance:")
    st.caption("Employment, property, housing and applicant profile")
    categorical_grid = st.columns(2)
    for index, feature in enumerate(CATEGORICAL_FEATURES):
        choices = sorted(data[feature].astype(str).unique().tolist())
        categorical_values[feature] = categorical_grid[index % 2].selectbox(
            feature.replace("_", " ").title(),
            choices,
            format_func=lambda value, current_feature=feature: format_category(
                current_feature, value
            ),
        )

    submitted = st.form_submit_button(
        "Predict credit risk",
        type="primary",
        icon=":material/analytics:",
        width="stretch",
    )

if submitted:
    try:
        profile = validate_prediction_input(
            {**numeric_values, **categorical_values}, data
        )
        prediction, probabilities = predict_credit_risk(
            model_path, profile, threshold=float(selected_threshold)
        )
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
    else:
        model = joblib.load(model_path)
        contributions, explanation_method = calculate_prediction_contributions(
            model, profile
        )
        good_prediction = prediction == "Good Credit Risk"
        with st.card(
            "Assessment result",
            icon=":material/check_circle:" if good_prediction else ":material/error:",
            caption=f"Trained-model output; bad-risk cutoff {float(selected_threshold):.3f}",
        ):
            if good_prediction:
                st.success("Good Credit Risk", icon=":material/check_circle:")
            else:
                st.error("Bad Credit Risk", icon=":material/error:")

            left, right = st.columns([1, 1])
            with left:
                st.metric("Predicted class", prediction, border=True)
                st.caption(f"Model used: {best_model_name()}")
            with right:
                if probabilities:
                    figure = style_plotly_figure(
                        go.Figure(
                            go.Bar(
                                x=list(probabilities.values()),
                                y=list(probabilities.keys()),
                                orientation="h",
                                marker_color=[
                                    "#2563EB"
                                    if class_name == "Good Credit Risk"
                                    else "#DC2626"
                                    for class_name in probabilities
                                ],
                                text=[f"{value:.1%}" for value in probabilities.values()],
                                textposition="auto",
                            )
                        ),
                        height=260,
                        title="Uncalibrated model output",
                    )
                    figure.update_layout(xaxis_range=[0, 1], xaxis_title="Model score")
                    st.plotly_chart(
                        figure,
                        width="stretch",
                        alt="Uncalibrated probability estimates for good and bad credit risk",
                    )
                else:
                    st.info("This model does not expose class probabilities.")

        st.caption(
            "Uncalibrated probability values do not constitute approval, denial, "
            "or an expected monetary outcome."
        )
        if contributions is not None:
            st.subheader("Local feature contributions")
            contribution_chart = contributions.head(10).sort_values("contribution")
            import plotly.express as px
            figure = px.bar(
                contribution_chart,
                x="contribution",
                y="feature",
                orientation="h",
                title=explanation_method,
                color="contribution",
                color_continuous_scale=["#3B82F6", "#F5F7FB", "#DC2626"],
                color_continuous_midpoint=0,
            )
            st.plotly_chart(
                figure,
                width="stretch",
                alt="Local source-feature contribution estimates for this prediction",
            )
            st.caption(
                "SHAP values estimate how features move this one profile relative "
                "to a model baseline. They are not causal findings or lending advice."
            )
        else:
            st.info(
                f"{explanation_method} Use the model-importance page for "
                "aggregate, non-individual context."
            )

        report_bytes, report_name = prediction_report(
            profile,
            prediction,
            probabilities,
            best_model_name(),
            contributions,
        )
        st.download_button(
            "Download prediction report",
            data=report_bytes,
            file_name=report_name,
            mime="text/plain",
            icon=":material/download:",
        )

        st.session_state.setdefault("recent_predictions", [])
        st.session_state.recent_predictions.insert(
            0,
            {
                "result": prediction,
                "model": best_model_name(),
                "profile": profile,
                "probabilities": probabilities,
                "contributions": contributions,
            },
        )
        st.session_state.recent_predictions = st.session_state.recent_predictions[:5]
