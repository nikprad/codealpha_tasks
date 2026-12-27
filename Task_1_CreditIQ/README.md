# CreditIQ — Intelligent Credit Risk Analytics Platform

An educational supervised-classification project comparing Logistic Regression,
Decision Tree, and Random Forest models on the authentic UCI Statlog German
Credit dataset. The Streamlit dashboard explores the data, reports held-out
metrics, and demonstrates a sample prediction.

> **Educational use only:** this project is not a banking, lending, underwriting,
> or credit decision system. Do not use its predictions to make decisions about
> real people.

## Problem statement

Credit risk is a binary classification problem: use historical applicant
attributes to predict the dataset's good- or bad-risk label. This project
demonstrates a reproducible ML workflow and makes the limitations of a
historical dataset visible alongside model results.

## Objectives

- Load the authentic UCI dataset (1,000 records; 20 predictors).
- Explore its feature types, missing values, class distribution, and numeric
  correlations.
- Compare three supervised classifiers using stratified cross-validation and a
  stratified holdout set; choose each model's risk threshold from training-only
  out-of-fold predictions using the UCI error costs.
- Prevent preprocessing leakage with scikit-learn Pipelines and a
  ColumnTransformer.
- Exclude `personal_status_sex` and `foreign_worker` from model inputs while
  retaining both fields in the source dataset and its schema validation.
- Provide an interactive Streamlit dashboard for dataset exploration,
  evaluation, and educational predictions.

## Dataset source and description

- **Source:** [UCI Machine Learning Repository — Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
- **Official archive used:** [UCI dataset ZIP](https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip)
- **Local file:** `data/german_credit_data.csv`
- **Records and attributes:** 1,000 records; 20 raw predictors (7 numerical and
  13 categorical) plus the target. Two sensitive fields remain in the raw data
  but are excluded from the 18 model inputs.
- **Class labels:** source label 1 is Good Credit Risk; source label 2 is Bad
  Credit Risk. The source has 700 good and 300 bad records.
- **Missing values:** the downloaded source has no missing-value tokens.
  Median and most-frequent imputers are still included in the training pipelines
  so the workflow has explicit missing-value handling.
- **Dataset documentation:** the source archive includes the original German
  attribute descriptions and an asymmetric error-cost matrix. Predicting good
  for an actually bad applicant has cost 5; predicting bad for an actually good
  applicant has cost 1.

The dataset is historical and based on German credit applicants. It includes
personal status/sex and foreign-worker attributes, can reflect historical
biases, and is not representative of current applicants or lending practices.
The repository and project are for learning only.

### Dataset download instructions

`python train.py` downloads the official UCI archive and creates
`data/german_credit_data.csv` if it is missing. To download manually, fetch the
official ZIP above, extract `german.data`, and convert its 21 whitespace-delimited
fields using the column order in `src/data_loader.py`. No synthetic records or
evaluation scores are generated.

## Technology stack

Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Plotly, Streamlit, and
Joblib. Dataset acquisition uses Python's standard-library HTTPS and ZIP support
to retrieve the official UCI archive.

## Project architecture

```text
data/german_credit_data.csv     Validated, local source dataset
models/                         Fitted scikit-learn pipelines
reports/                        Holdout metrics, predictions, figures, reports
app_pages/                      Seven Streamlit product pages
src/data_loader.py              UCI download, schema, and dataset validation
src/preprocessing.py            Feature engineering, ColumnTransformer, holdout
src/model_training.py           Estimators, CV, thresholding, importances
src/evaluation.py               Metrics and bad-risk-positive scoring
src/prediction.py               Input validation and trained-model inference
src/explainability.py           SHAP local contribution explanations
src/reporting.py                Timestamped prediction and model exports
src/config.py                   Centralized application paths and colors
src/logging_config.py           Application file and console logging
src/visualization.py            EDA and evaluation figures
train.py                        End-to-end training/report generation
app.py                          Streamlit dashboard
```

## FinTech-grade navigation

- **Executive Overview:** operational dataset and model KPIs.
- **Credit Risk Assessment:** validated non-sensitive model inputs, cost-threshold inference, probabilities, and downloadable reports.
- **Dataset Intelligence:** schema, missing values, statistics, distributions, and correlations.
- **Model Laboratory:** actual model comparison, confusion matrices, and ROC curves.
- **Explainable AI:** aggregate importance and SHAP local contributions for recent predictions.
- **Risk Analytics:** holdout error patterns and source-documented asymmetric cost units.
- **Reports & Documentation:** downloadable exports and model-version metadata.

SHAP is attempted for compatible Random Forest and Logistic Regression pipelines.
When SHAP is unavailable or unsupported, the interface displays an explicit
limitation instead of fabricating an explanation.

## Data preprocessing

- A reproducible stratified 80/20 train/test split is created before fitting
  preprocessing.
- Numerical columns use median imputation. Logistic Regression uses
  `StandardScaler`; tree models do not require scaling. Two named, picklable
  pipeline features are derived: `monthly_amount = credit_amount /
  duration_months` and `amount_per_age = credit_amount / age_years`.
- Categorical columns use most-frequent imputation and
  `OneHotEncoder(handle_unknown="ignore")`.
- Each preprocessing transformer is part of its model Pipeline, so it is fit
  only on each training fold during cross-validation or on the training split
  before final holdout evaluation.

## Algorithms and evaluation

The project compares Logistic Regression, Decision Tree, and Random Forest.
All models share the same stratified holdout. Five-fold stratified
cross-validation on training data selects the model with the best mean ROC-AUC;
the holdout is reserved for final metrics. Precision, recall, F1, and ROC-AUC
treat **Bad Credit Risk** as the positive class.

For each model, an out-of-fold threshold is selected using training data only
to minimize the UCI cost: 5 for bad risk predicted as good and 1 for good risk
predicted as bad. Reports include holdout metrics at both this selected
threshold and 0.50. Model performance is an estimate from a small historical
dataset, not a guarantee of future performance. Displayed scores are not
calibrated probabilities.

## Actual results

The following table is populated from the actual reproducible training run.
Standard metrics use the model's selected threshold; columns ending in
`_at_0_50` show metrics at 0.50. Run `python train.py` to regenerate the scores
and detailed `reports/evaluation_report.txt`.

<!-- ACTUAL_RESULTS_START -->
| Model | Threshold | Accuracy | Precision (bad risk) | Recall (bad risk) | F1 (bad risk) | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.2576 | 0.5250 | 0.3793 | 0.9167 | 0.5366 | 0.7882 |
| Logistic Regression | 0.1723 | 0.6150 | 0.4320 | 0.9000 | 0.5838 | 0.7483 |
| Decision Tree | 0.2258 | 0.6200 | 0.4298 | 0.8167 | 0.5632 | 0.6911 |
<!-- ACTUAL_RESULTS_END -->

These metrics are from the 200-record stratified holdout at each model's
training-only cost-selected threshold. Random Forest is selected using
five-fold training cross-validation (mean ROC-AUC 0.8011); the holdout is not
used to select the model or threshold. The generated report and comparison CSV
also include metrics at the 0.50 threshold.

## Installation

Use Python 3.13 (or Python 3.10+):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the project

From the project root in PowerShell:

```powershell
python train.py
streamlit run app.py
```

Training creates the dataset if necessary, saves the three pipelines plus
`models/best_model.pkl`, and writes CSV, JSON, text, and PNG evaluation outputs
to `reports/`. The dashboard shows a clear instruction to train when models are
missing.

Run the focused tests with:

```powershell
python -m pytest tests -v
```

## Dashboard screenshots

Add screenshots of the Home, Dataset Explorer, Model Performance, and Credit
Prediction pages here after launching the app.

## Limitations

- Small, historical, geographically limited dataset; estimates have substantial
  sampling uncertainty.
- Personal status/sex and foreign-worker fields are sensitive or proxy features.
  They are excluded from model inputs, but other fields can still encode bias.
  No fairness assessment or legal suitability claim is made.
- The cost-minimizing threshold is an educational method and does not establish
  an operational lending threshold or optimize real-world lending outcomes.
- Probabilities are not calibrated and are not presented as confidence.
- This project is not for actual consumer credit decisions.

## Future scope

Use repeated or nested validation, assess subgroup error rates with appropriate
governance, perform threshold/cost sensitivity analysis, evaluate calibration
using a separate validation strategy, and validate only on modern, consented,
representative data.

## Repository submission checklist

- Keep the source CSV and project code; do not commit virtual environments,
  secrets, or cache files.
- Run training and tests before submission.
- Include screenshots captured from the actual dashboard.
- Describe results and limitations accurately; do not present this project as
  suitable for real financial decisions.
