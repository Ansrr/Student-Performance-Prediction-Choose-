"""Student Performance Prediction and Academic Risk Analysis dashboard."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, precision_score, recall_score, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin

st.set_page_config(page_title="Student Academic Risk Analysis", page_icon="🎓", layout="wide")

st.markdown("""
<style>
.stApp { background: radial-gradient(ellipse at 4% 7%, rgba(255,128,88,.34), transparent 33%), radial-gradient(ellipse at 97% 15%, rgba(62,190,168,.30), transparent 32%), radial-gradient(ellipse at 85% 78%, rgba(157,117,219,.28), transparent 34%), linear-gradient(125deg, #fff0db 0%, #fff8f2 38%, #f4efff 72%, #e9faf4 100%); background-attachment: fixed; color: #292b45; }
.block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1440px; }
h1, h2, h3, [data-testid="stMetricValue"] { font-family: 'Segoe UI', Arial, sans-serif; letter-spacing: -.025em; }
h2 { color: #302d4f; margin-top: .25rem; }
.stMarkdown, label, [data-testid="stCaptionContainer"] { color: #4f5366; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #fff0dc 0%, #fff7ec 55%, #edf9f3 100%); border-right: 1px solid #f0dccc; }
.stSidebar [data-testid="stVerticalBlock"] { gap: .85rem; }
.hero { position: relative; overflow: hidden; padding: 1.9rem 2rem; border-radius: 24px; color: white; background: linear-gradient(112deg, #332d59 0%, #3e4f88 58%, #287f83 100%); box-shadow: 0 16px 36px rgba(53,48,89,.18); margin-bottom: .8rem; }
.hero:before { content: ''; position: absolute; width: 150px; height: 150px; border-radius: 44% 56% 63% 37% / 42% 44% 56% 58%; background: #f78968; opacity: .9; right: 12%; top: -82px; transform: rotate(22deg); }
.hero:after { content: ''; position: absolute; width: 170px; height: 170px; border: 2px solid rgba(255,226,132,.8); border-radius: 50%; right: 4%; top: 18px; box-shadow: 0 0 0 17px rgba(255,226,132,.13), 0 0 0 37px rgba(255,255,255,.08); }
.hero-kicker { position: relative; z-index: 1; color: #ffe28d; font-size: .76rem; font-weight: 700; letter-spacing: .15em; text-transform: uppercase; }
.hero h1 { position: relative; z-index: 1; margin: .38rem 0 .45rem; color: white; font-size: clamp(1.7rem, 3vw, 2.5rem); }
.hero p { position: relative; z-index: 1; margin: 0; color: #f0eff8; max-width: 850px; font-size: 1.02rem; }
.source-pill { display: inline-block; margin: .15rem 0 1rem; padding: .4rem .8rem; border: 1px solid #f4d7a1; border-radius: 99px; background: #fff0c5; color: #694b1d; font-size: .8rem; font-weight: 700; }
[data-testid="stMetric"] { min-height: 112px; background: #ffe0cf; border: 1px solid #f1b69b; border-top: 5px solid #ed684e; border-radius: 17px; padding: 14px 16px; box-shadow: 0 9px 22px rgba(100,57,54,.10); }
[data-testid="stHorizontalBlock"] > div:nth-child(2) [data-testid="stMetric"] { background: #e9dcff; border-color: #c7b0ef; border-top-color: #8860c7; }
[data-testid="stHorizontalBlock"] > div:nth-child(3) [data-testid="stMetric"] { background: #d2f2df; border-color: #a9dfc0; border-top-color: #279675; }
[data-testid="stHorizontalBlock"] > div:nth-child(4) [data-testid="stMetric"] { background: #d9ecff; border-color: #b5d2f1; border-top-color: #4c7ec5; }
[data-testid="stHorizontalBlock"] > div:nth-child(5) [data-testid="stMetric"] { background: #ffd9dd; border-color: #efb2bc; border-top-color: #d55169; }
[data-testid="stMetricLabel"] { color: #666276; font-weight: 650; }
[data-testid="stMetricValue"] { color: #302d4f; font-size: 1.65rem; }
[data-testid="stVerticalBlockBorderWrapper"] { background: rgba(255,255,255,.92); border-color: #edcbbc !important; border-radius: 17px; box-shadow: 0 7px 20px rgba(54,45,64,.065); }
[data-baseweb="tab-list"] { gap: 8px; padding: 6px; border-radius: 14px; background: linear-gradient(90deg,#ffe2cf,#eadfff,#d8f2e4); }
[data-baseweb="tab"] { border-radius: 10px; padding: .65rem .9rem; }
[data-baseweb="tab"][aria-selected="true"] { background: #fff; color: #b64035; box-shadow: 0 3px 10px rgba(91,54,75,.18); }
[data-testid="stDataFrame"] { border: 1px solid #eadfd9; border-radius: 14px; overflow: hidden; }
[data-testid="stAlert"] { border-radius: 13px; }
div.stButton > button[kind="primary"], div[data-testid="stDownloadButton"] button { border-radius: 11px; font-weight: 700; min-height: 2.8rem; }
div.stButton > button[kind="primary"] { background: #e65f49; border-color: #e65f49; box-shadow: 0 5px 14px rgba(230,95,73,.22); }
div.stButton > button[kind="primary"]:hover { background: #c84c3a; border-color: #c84c3a; }
</style>
<div class="hero">
  <div class="hero-kicker">A little insight. A better next step.</div>
  <h1>Student Progress, Made Clear</h1>
  <p>See how the class is doing, explore what may be shaping the scores, and spot who could use a check-in.</p>
</div>
""", unsafe_allow_html=True)

FEATURES = ["attendance", "study_hours", "previous_marks", "assignment_marks", "internal_marks", "participation"]
CATEGORICAL = ["learning_mode"]
NUMERIC = FEATURES
PASS_MARK = 40


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Winsorize numeric predictors using cutoffs learned from the training fold."""
    def fit(self, x, y=None):
        values = np.asarray(x, dtype=float)
        self.lower_ = np.quantile(values, .01, axis=0)
        self.upper_ = np.quantile(values, .99, axis=0)
        return self

    def transform(self, x):
        return np.clip(np.asarray(x, dtype=float), self.lower_, self.upper_)


@st.cache_data
def sample_data(n: int = 800, seed: int = 42) -> pd.DataFrame:
    """Create reproducible example data for trying the dashboard."""
    rng = np.random.default_rng(seed)
    attendance = rng.uniform(45, 100, n)
    study = np.clip(rng.gamma(2.2, 2.0, n), 0, 16)
    previous = rng.uniform(25, 98, n)
    assignment = rng.uniform(20, 100, n)
    internal = rng.uniform(20, 100, n)
    participation = rng.integers(1, 6, n)
    noise = rng.normal(0, 7, n)
    final = np.clip(.20 * attendance + 1.1 * study + .24 * previous + .18 * assignment + .22 * internal + 1.5 * participation - 20 + noise, 0, 100)
    return pd.DataFrame({
        "student_id": [f"S{i:04d}" for i in range(1, n + 1)], "attendance": attendance.round(1),
        "study_hours": study.round(1), "previous_marks": previous.round(1),
        "assignment_marks": assignment.round(1), "internal_marks": internal.round(1),
        "participation": participation, "learning_mode": rng.choice(["Classroom", "Online", "Hybrid"], n),
        "final_marks": final.round(1),
    })


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    required = FEATURES + ["final_marks"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    if "learning_mode" not in df:
        df["learning_mode"] = "Unknown"
    for col in FEATURES + ["final_marks"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.drop_duplicates().dropna(subset=["final_marks"])
    if df.empty:
        raise ValueError("No rows with a valid final_marks value were found.")
    return df


def pipeline(model):
    prep = ColumnTransformer([
        ("numeric", Pipeline([("fill", SimpleImputer(strategy="median")), ("clip", QuantileClipper()), ("scale", StandardScaler())]), NUMERIC),
        ("category", Pipeline([("fill", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])
    return Pipeline([("prepare", prep), ("model", model)])


def risk_level(mark: float) -> str:
    if mark < 40:
        return "High"
    if mark < 60:
        return "Medium"
    return "Low"


def support_actions(row: pd.Series) -> str:
    actions = []
    if row["attendance"] < 75:
        actions.append("Agree an attendance check-in plan")
    if row["study_hours"] < 5:
        actions.append("Build a weekly study routine")
    if row["assignment_marks"] < 60:
        actions.append("Review assignment feedback together")
    if row["internal_marks"] < 50:
        actions.append("Arrange a subject support session")
    if row["previous_marks"] < 50:
        actions.append("Check progress with an academic mentor")
    return "; ".join(actions) if actions else "Maintain current habits and monitor progress"


def fit_models(df: pd.DataFrame):
    x = df[FEATURES + CATEGORICAL]
    y = df["final_marks"]
    if len(df) < 20:
        raise ValueError("Please provide at least 20 rows with valid final marks.")
    strat = (y >= PASS_MARK).astype(int)
    class_counts = strat.value_counts()
    if len(class_counts) < 2 or class_counts.min() < 3:
        raise ValueError("Model comparison needs at least three students below 40 marks and three at or above 40 marks. Check final_marks and the pass threshold.")
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=.2, random_state=42, stratify=strat)
    regression_cv = KFold(n_splits=5, shuffle=True, random_state=42)
    ols_cv_scores = cross_val_score(pipeline(LinearRegression()), x_train, y_train, cv=regression_cv, scoring="neg_mean_absolute_error")
    ridge_search = GridSearchCV(
        pipeline(Ridge()), {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
        scoring="neg_mean_absolute_error", cv=regression_cv, n_jobs=1,
    ).fit(x_train, y_train)
    if ridge_search.best_score_ > ols_cv_scores.mean():
        reg = ridge_search.best_estimator_
        regression_name = "Ridge linear regression"
        regression_cv_mae = -ridge_search.best_score_
        regression_settings = str(ridge_search.best_params_)
    else:
        reg = pipeline(LinearRegression()).fit(x_train, y_train)
        regression_name = "Linear Regression (OLS)"
        regression_cv_mae = -ols_cv_scores.mean()
        regression_settings = "No hyperparameters (ordinary least squares)"
    y_pred = reg.predict(x_test)
    y_train_pass = (y_train >= PASS_MARK).astype(int)
    y_test_pass = (y_test >= PASS_MARK).astype(int)
    fold_count = min(5, int(y_train_pass.value_counts().min()))
    cv_splitter = StratifiedKFold(n_splits=fold_count, shuffle=True, random_state=42)
    logistic_search = GridSearchCV(
        pipeline(LogisticRegression(max_iter=2000, class_weight="balanced")),
        {"model__C": [0.01, 0.1, 1.0, 10.0]}, scoring="accuracy", cv=cv_splitter, n_jobs=1,
    ).fit(x_train, y_train_pass)
    neighbor_options = [k for k in [3, 5, 7, 9] if k <= len(x_train)]
    knn_search = GridSearchCV(
        pipeline(KNeighborsClassifier()),
        {"model__n_neighbors": neighbor_options, "model__weights": ["uniform", "distance"]},
        scoring="accuracy", cv=cv_splitter, n_jobs=1,
    ).fit(x_train, y_train_pass)
    clf, knn = logistic_search.best_estimator_, knn_search.best_estimator_
    classifiers = {"Logistic Regression": (clf, logistic_search), "KNN": (knn, knn_search)}
    selected_name = max(classifiers, key=lambda name: classifiers[name][1].best_score_)
    selected_clf = classifiers[selected_name][0]
    logistic_pred = clf.predict(x_test)
    knn_pred = knn.predict(x_test)
    selected_pred = selected_clf.predict(x_test)
    # K-means on the academic signals; labels are mapped to descriptive segment names by cluster mean.
    cluster_input = df[FEATURES].copy()
    cluster_input = SimpleImputer(strategy="median").fit_transform(cluster_input)
    cluster_scaled = StandardScaler().fit_transform(cluster_input)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10).fit(cluster_scaled)
    means = df.assign(cluster=kmeans.labels_).groupby("cluster")["final_marks"].mean().sort_values()
    names = {int(means.index[0]): "Academically At-Risk", int(means.index[1]): "Average", int(means.index[2]): "High Performing"}
    segments = pd.Series(kmeans.labels_, index=df.index).map(names)
    cluster_count = len(np.unique(kmeans.labels_))
    silhouette = silhouette_score(cluster_scaled, kmeans.labels_) if 1 < cluster_count < len(df) else float("nan")
    classification = {}
    for name, pred in [("Logistic Regression", logistic_pred), ("KNN", knn_pred)]:
        search = classifiers[name][1]
        classification[name] = {
            "CV accuracy": search.best_score_, "Test accuracy": accuracy_score(y_test_pass, pred),
            "Precision": precision_score(y_test_pass, pred, zero_division=0),
            "Recall": recall_score(y_test_pass, pred, zero_division=0),
            "F1": f1_score(y_test_pass, pred, zero_division=0),
            "Tuned settings": str(search.best_params_),
        }
    metrics = {"mae": mean_absolute_error(y_test, y_pred), "r2": r2_score(y_test, y_pred),
               "cv_mae": regression_cv_mae, "regression_name": regression_name,
               "regression_settings": regression_settings, "selected_name": selected_name,
               "selected_accuracy": accuracy_score(y_test_pass, selected_pred),
               "classification": classification, "silhouette": silhouette}
    return reg, clf, knn, kmeans, names, segments, metrics, selected_clf


with st.sidebar:
    st.header("Start here")
    st.caption("1. Use the demo data or upload a CSV.  2. Choose a page from the tabs above.")
    uploaded = st.file_uploader("Upload your student CSV", type="csv", help="Required columns: attendance, study_hours, previous_marks, assignment_marks, internal_marks, participation, final_marks. Optional: student_id, learning_mode.")
    st.download_button("Download sample CSV", sample_data().to_csv(index=False), "student_performance_sample.csv", "text/csv", use_container_width=True)
    st.caption("No file uploaded? The dashboard uses made-up demo data. Use permissioned student data for a real analysis.")

try:
    raw = pd.read_csv(uploaded) if uploaded else sample_data()
    data = prepare(raw)
except Exception as exc:
    st.error(f"Could not read the dataset: {exc}")
    st.stop()

try:
    reg, clf, knn, kmeans, segment_names, segments, metrics, selected_clf = fit_models(data)
except Exception as exc:
    st.error(f"Could not train the models: {exc}")
    st.stop()

data_status = "Uploaded student dataset" if uploaded else "Synthetic demo data"
st.markdown(f'<div class="source-pill">● &nbsp; {data_status} &nbsp;·&nbsp; {len(data):,} student records</div>', unsafe_allow_html=True)

top = st.columns(4)
top[0].metric("Students", f"{len(data):,}", help="Number of student records in the current dataset.")
top[1].metric("Average final mark", f"{data.final_marks.mean():.1f} / 100", help="Average observed final mark in this dataset.")
top[2].metric("Pass rate", f"{(data.final_marks.ge(PASS_MARK).mean() * 100):.1f}%", help="Share of students with observed final marks of 40 or above.")
top[3].metric("Below pass mark", f"{(data.final_marks.lt(PASS_MARK).mean() * 100):.1f}%", help="Share of observed final marks below 40. Based on recorded marks, not model predictions.")

tabs = st.tabs(["Overview", "Predict a student", "Student risk list", "Model quality", "Dataset"])
with tabs[0]:
    st.subheader("Class overview")
    st.caption("Start with the score distribution, then explore which recorded factors move with final marks.")
    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            st.subheader("Final marks distribution")
            st.caption("Bars group final marks into 10-point bands.")
            st.bar_chart(data["final_marks"].round(-1).value_counts().sort_index())
    with b:
        with st.container(border=True):
            st.subheader("Academic factors and final marks")
            st.caption("Higher bars show a stronger positive relationship in this dataset; lower bars show a negative one. This does not prove cause.")
            corr = data[FEATURES + ["final_marks"]].corr(numeric_only=True)["final_marks"].drop("final_marks").sort_values()
            st.bar_chart(corr)
    st.subheader("Attendance and final marks")
    st.caption("Each dot represents one student record.")
    chart = data[["attendance", "final_marks"]].rename(columns={"attendance": "Attendance (%)", "final_marks": "Final marks"})
    with st.container(border=True):
        st.scatter_chart(chart, x="Attendance (%)", y="Final marks")

with tabs[1]:
    st.subheader("Try a student profile")
    st.caption("Enter current indicators. The model estimates final marks and the likelihood of passing.")
    with st.form("prediction"):
        c1, c2, c3 = st.columns(3)
        attendance = c1.slider("Attendance", 0, 100, 75, help="Percentage of classes attended.")
        study = c2.slider("Study hours each week", 0, 40, 10)
        previous = c3.slider("Previous marks", 0, 100, 65)
        assignment = c1.slider("Assignment marks", 0, 100, 70)
        internal = c2.slider("Internal assessment marks", 0, 100, 65)
        participation = c3.slider("Class participation (1-5)", 1, 5, 3)
        mode = st.selectbox("Learning mode", sorted(data.learning_mode.dropna().astype(str).unique()) or ["Unknown"])
        submitted = st.form_submit_button("Show prediction", type="primary", use_container_width=True)
    if submitted:
        row = pd.DataFrame([{"attendance": attendance, "study_hours": study, "previous_marks": previous,
                             "assignment_marks": assignment, "internal_marks": internal,
                             "participation": participation, "learning_mode": mode}])
        mark = float(reg.predict(row)[0])
        probability = float(selected_clf.predict_proba(row)[0, 1])
        neighbor = "Pass" if int(knn.predict(row)[0]) else "Fail"
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Estimated final mark", f"{mark:.1f} / 100")
        c2.metric("Likely result", "Pass" if probability >= .5 else "Fail")
        c3.metric("Chance of passing", f"{probability:.0%}", help="Estimated by the model selected on the Model quality page.")
        c4.metric("Risk level", risk_level(mark))
        st.progress(probability, text=f"Estimated chance of passing: {probability:.0%}")
        with st.container(border=True):
            st.markdown("**Suggested next step**")
            st.write(support_actions(row.iloc[0]))
            st.caption(f"KNN comparison: similar profiles lean toward **{neighbor}**. Use this estimate as a prompt for discussion, not a final decision.")

with tabs[2]:
    st.subheader("Who may need a check-in?")
    st.caption("This list includes students whose predicted mark is below 40 or whose estimated pass chance is below 50%.")
    results = data.copy()
    results["predicted_marks"] = reg.predict(data[FEATURES + CATEGORICAL]).round(1)
    results["pass_probability"] = selected_clf.predict_proba(data[FEATURES + CATEGORICAL])[:, 1].round(3)
    results["risk_level"] = results.predicted_marks.map(risk_level)
    results["performance_segment"] = segments
    results["suggested_support"] = results.apply(support_actions, axis=1)
    counts = results.performance_segment.value_counts()
    cols = st.columns(3)
    for col, label in zip(cols, ["High Performing", "Average", "Academically At-Risk"]):
        col.metric(label, int(counts.get(label, 0)), help="Students assigned to this group by K-means clustering.")
    st.subheader("Students to review")
    risk = results[(results.risk_level == "High") | (results.pass_probability < .5)].sort_values("pass_probability")
    shown = [c for c in ["student_id"] + FEATURES + ["predicted_marks", "pass_probability", "risk_level", "performance_segment", "suggested_support"] if c in risk]
    if risk.empty:
        st.success("No students met the current review flags in this dataset.")
    else:
        friendly_names = {
            "student_id": "Student ID", "attendance": "Attendance (%)", "study_hours": "Study hours/week",
            "previous_marks": "Previous marks", "assignment_marks": "Assignment marks",
            "internal_marks": "Internal marks", "participation": "Participation",
            "predicted_marks": "Predicted final mark", "pass_probability": "Chance of passing",
            "risk_level": "Risk level", "performance_segment": "Student group",
            "suggested_support": "Suggested next step",
        }
        display = risk[shown].rename(columns=friendly_names)
        display["Chance of passing"] = display["Chance of passing"].map(lambda value: f"{value:.0%}")
        st.dataframe(display, use_container_width=True, hide_index=True)
    st.download_button("Download predictions CSV", results.to_csv(index=False), "student_risk_predictions.csv", "text/csv")

with tabs[3]:
    st.subheader("How reliable are these estimates?")
    st.caption("Scores below compare models on data they did not train on. The built-in demo scores are only a software demonstration.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best pass/fail model", metrics["selected_name"])
    c2.metric("Test accuracy", f"{metrics['selected_accuracy']:.1%}", help="Share of pass/fail predictions correct on the held-out test records.")
    c3.metric("Marks error (MAE)", f"{metrics['mae']:.2f}", help="Average difference between predicted and actual marks. Lower is better.")
    c4.metric("Marks fit (R2)", f"{metrics['r2']:.3f}", help="How much of the variation in marks the regression explains. Closer to 1 is better.")
    comparison = pd.DataFrame(metrics["classification"]).T
    for col in ["CV accuracy", "Test accuracy", "Precision", "Recall", "F1"]:
        comparison[col] = comparison[col].map(lambda value: f"{value:.1%}")
    st.markdown("**Pass/fail models** — settings are tuned on training data; test scores use a separate 20% holdout.")
    st.dataframe(comparison, use_container_width=True)
    st.info(f"Selected model: **{metrics['selected_name']}**, chosen because it scored highest in cross-validation. Its test accuracy is checked separately above.")
    v1, v2 = st.columns(2)
    v1.metric("Cross-validation marks error", f"{metrics['cv_mae']:.2f} marks", help="Average validation error across five training folds.")
    v2.metric("K-means group separation", f"{metrics['silhouette']:.3f}" if np.isfinite(metrics["silhouette"]) else "N/A", help="Silhouette score for the three student groups; higher usually means clearer separation.")
    with st.expander("What do these scores mean?", expanded=False):
        st.markdown("- **Accuracy:** share of pass/fail predictions that were correct.\n- **Precision and recall:** how well the model identifies likely passes.\n- **MAE:** average prediction error in marks; lower is better.\n- **R2:** how well regression explains variation in marks; closer to 1 is better.\n- **Silhouette:** how distinct the K-means groups are; higher is generally better. K-means has no accuracy percentage.")
    with st.expander("Which settings were chosen?", expanded=False):
        tuning = pd.DataFrame({**{name: info["Tuned settings"] for name, info in metrics["classification"].items()}, "Marks model": metrics["regression_settings"]}, index=["Best settings"])
        st.dataframe(tuning, use_container_width=True)
    st.subheader("Factors linked with marks")
    st.caption("These are correlations in this dataset. They can help guide questions, but they do not show that a factor caused a mark to change.")
    st.bar_chart(data[FEATURES + ["final_marks"]].corr(numeric_only=True)["final_marks"].drop("final_marks").sort_values())

with tabs[4]:
    st.subheader("The data behind this dashboard")
    st.caption("Review the records used for the current predictions. Download them if you want to check or reuse the cleaned dataset.")
    st.caption(f"{len(data):,} rows after duplicate removal and missing-target cleanup. Missing predictors are imputed and outliers clipped inside each training fold to avoid leaking test data into preprocessing.")
    st.dataframe(data, use_container_width=True, hide_index=True)
    st.download_button("Download prepared data", data.to_csv(index=False), "prepared_student_data.csv", "text/csv")
