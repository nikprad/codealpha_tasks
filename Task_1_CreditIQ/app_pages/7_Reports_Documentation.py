import streamlit as st
from pathlib import Path
from src.ui import inject_global_css

from src.data_loader import DATASET_URL, DEFAULT_DATA_PATH
from src.utils import PROJECT_ROOT

inject_global_css()

with st.card("Project overview", icon=":material/description:", caption="System purpose and scope"):
    st.write(
        "CreditIQ is an educational machine-learning application that compares "
        "three classifiers for predicting good and bad credit risk on the UCI "
        "Statlog German Credit dataset."
    )

tab_workflow, tab_models, tab_disclaimer = st.tabs(
    ["Workflow", "Algorithms", "Dataset and limitations"]
)
with tab_workflow:
    st.markdown(
        """
1. Download and validate 1,000 authentic UCI records.
2. Retain all 20 raw predictors for dataset validation and exclude
   `personal_status_sex` and `foreign_worker` from the 18 model inputs.
3. Create a reproducible stratified 80/20 holdout.
4. Engineer monthly amount and amount per age inside each model pipeline.
5. Build leakage-safe preprocessing pipelines and compare 5-fold training CV.
6. Select each model's threshold from training-only out-of-fold scores by the
   UCI cost (5 for bad predicted good; 1 for good predicted bad).
7. Evaluate the final holdout at both 0.50 and the selected threshold.
"""
    )
with tab_models:
    st.markdown(
        """
- **Logistic Regression:** scaled numeric inputs and one-hot categories; no class weighting.
- **Decision Tree:** depth and leaf regularization with balanced class weighting.
- **Random Forest:** 300 trees, balanced subsampling, and reproducible random state.
"""
    )
with tab_disclaimer:
    st.markdown(
        """
- The data is historical, geographically limited, and may encode bias.
- Personal status/sex and foreign-worker attributes are retained in raw data but
  excluded from model inputs; other fields can still encode historical bias.
- Cost-selected thresholds are training-only educational estimates, not
  operational lending thresholds.
- Probabilities are not calibrated.
- This project must not be used for real credit approvals or denials.
"""
    )

st.subheader("Technology stack")
st.write(
    "Python 3.13-compatible environment · Pandas · NumPy · Scikit-learn · "
    "Joblib · Streamlit · Plotly"
)
st.subheader("Dataset source")
st.markdown(
    f"[UCI — Statlog German Credit Data]({DATASET_URL})"
)
st.caption(f"Local dataset: {DEFAULT_DATA_PATH.relative_to(PROJECT_ROOT)}")

st.subheader("Downloadable reports")
from src.config import MODELS_DIR, REPORTS_DIR
import json

download_paths = [
    (REPORTS_DIR / "model_comparison.csv", "Model comparison CSV", "text/csv"),
    (REPORTS_DIR / "evaluation_report.txt", "Evaluation report", "text/plain"),
    (REPORTS_DIR / "test_predictions.csv", "Holdout predictions", "text/csv"),
]
with st.card("Evaluation exports", icon=":material/download:", caption="Generated from actual training outputs"):
    for path, label, mime in download_paths:
        if path.exists():
            st.download_button(
                label,
                data=path.read_bytes(),
                file_name=path.name,
                mime=mime,
                width="stretch",
            )
        else:
            st.caption(f"{label}: run `python train.py` to generate.")

metadata_path = MODELS_DIR / "model_metadata.json"
if metadata_path.exists():
    with st.card("Model version metadata", icon=":material/fingerprint:", caption="Training provenance and selected-model metrics"):
        st.json(json.loads(metadata_path.read_text(encoding="utf-8")))
