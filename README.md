# Student Performance Prediction and Academic Risk Analysis

A Streamlit dashboard based on the Section C project brief. It analyzes attendance, study hours, previous marks, assignments, internal assessments, and participation to support early identification of academic risk.

## Features

- Explore marks distributions and relationships between academic indicators.
- Predict final examination marks with linear regression.
- Estimate pass probability with logistic regression and compare similar profiles with KNN.
- Group students into High Performing, Average, and Academically At-Risk segments using K-means.
- Review risk flags, model validation metrics, and download prediction results as CSV.
- Get a short, rule-based support suggestion for each flagged student.
- Tune Ridge regularization, logistic regression, and KNN settings using cross-validation and compare classifier results on held-out data.
- Start immediately with reproducible synthetic sample data or upload a CSV.

## Run locally

On Windows, double-click `run_app.bat`. It creates the virtual environment and installs dependencies the first time, then opens the app. Keep the terminal window open while using the dashboard; close it to stop the app.

You can also start it from PowerShell in this folder:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## CSV format

Required columns (case and spaces are normalized): `attendance`, `study_hours`, `previous_marks`, `assignment_marks`, `internal_marks`, `participation`, `final_marks`.

Optional columns: `student_id`, `learning_mode`. Values are marks/attendance on a 0–100 scale, weekly study hours, and participation on a 1–5 scale. At least 20 valid rows are required, with at least three passing and three failing final marks so both classes can be evaluated and tuned.

## Dataset source and limitations

The built-in 800-row sample is synthetic. The app generates it in `app.py` using a fixed random seed and a made-up formula; it was not taken from a school, Kaggle, UCI, or another real dataset. It is only there to demonstrate the dashboard and does not prove that the model predicts real students accurately.

For a public reference dataset, see the [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student). Its fields and grading scales differ from this app's CSV format, so it needs cleaning and mapping before upload; do not assume the measures are interchangeable. For a meaningful project evaluation, use an appropriately permissioned dataset from your own course or institution, document its source, and test with a held-out group of students.

## Interpretation

Risk labels use predicted marks: High below 40, Medium from 40 to below 60, and Low at 60 or above. Pass/fail uses 40 marks. Logistic regression and KNN settings are chosen using stratified cross-validation on the training portion; the dashboard compares both on a held-out 20% test split and selects the classifier with the stronger cross-validation accuracy. For marks prediction, ordinary linear regression is compared with Ridge linear regression; Ridge's regularization strength is selected by cross-validation when it improves validation MAE. Regression is scored with MAE and R². K-means has no accuracy score; silhouette is shown as a clustering quality measure. K-means segment names are assigned by each cluster's average final marks. Suggested support actions are simple threshold-based prompts, not individualized professional advice. Correlations and model outputs describe associations in the supplied data; they do not establish causes or replace educator judgment.
