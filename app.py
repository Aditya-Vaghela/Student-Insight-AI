"""Student Insight AI — student performance prediction and early-risk analysis.

Educational prototype. The bundled dataset is simulated and must not be used for
real academic decisions.
"""
from pathlib import Path
import io
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="Student Insight AI", page_icon="🎓", layout="wide")
ROOT = Path(__file__).parent
DATA_PATH = ROOT / "student_performance_dataset.csv"
TARGET = "G3"
FEATURES = ["age", "studytime", "failures", "absences", "schoolsup", "activities", "internet", "health", "G1", "G2"]
CATEGORICAL = ["schoolsup", "activities", "internet"]
NUMERIC_RANGES = {"age": (15, 22), "studytime": (1, 4), "failures": (0, 3), "absences": (0, 30), "health": (1, 5), "G1": (0, 20), "G2": (0, 20)}
SCENARIOS = {
    "High performer": {"age": 17, "studytime": 4, "failures": 0, "absences": 1, "schoolsup": "yes", "activities": "yes", "internet": "yes", "health": 5, "G1": 19, "G2": 20},
    "Average profile": {"age": 18, "studytime": 2, "failures": 1, "absences": 8, "schoolsup": "yes", "activities": "yes", "internet": "yes", "health": 3, "G1": 11, "G2": 12},
    "At-risk profile": {"age": 18, "studytime": 1, "failures": 3, "absences": 25, "schoolsup": "no", "activities": "no", "internet": "no", "health": 2, "G1": 4, "G2": 5},
}

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {', '.join(sorted(missing))}")
    df = df[FEATURES + [TARGET]].copy()
    for col in CATEGORICAL:
        df[col] = df[col].astype(str).str.lower().str.strip()
    if df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("Training dataset contains missing values.")
    return df

@st.cache_resource
def train_models():
    df = load_data()
    X, y = df[FEATURES], df[TARGET].astype(float)
    if (y < 0).any() or (y > 20).any():
        raise ValueError("G3 must be between 0 and 20.")
    if not set(df["schoolsup"]).issubset({"yes", "no"}) or not set(df["activities"]).issubset({"yes", "no"}) or not set(df["internet"]).issubset({"yes", "no"}):
        raise ValueError("Categorical training fields must contain yes/no values.")
    def make_preprocessor():
        return ColumnTransformer([
            ("num", "passthrough", [c for c in FEATURES if c not in CATEGORICAL]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    reg = Pipeline([("prep", make_preprocessor()), ("model", RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1))])
    reg.fit(Xtr, ytr)
    reg_pred = np.clip(reg.predict(Xte), 0, 20)
    binary = (y >= 10).astype(int)
    Xctr, Xcte, yctr, ycte = train_test_split(X, binary, test_size=0.2, random_state=42, stratify=binary)
    clf = Pipeline([("prep", make_preprocessor()), ("model", RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1))])
    clf.fit(Xctr, yctr)
    clf_pred = clf.predict(Xcte)
    metrics = {"mae": mean_absolute_error(yte, reg_pred), "rmse": mean_squared_error(yte, reg_pred) ** 0.5,
               "r2": r2_score(yte, reg_pred), "accuracy": accuracy_score(ycte, clf_pred),
               "y_test": ycte, "pred": clf_pred, "X_test": Xte}
    return df, reg, clf, metrics

def support_recommendation(row):
    reasons = []
    if row["G1"] < 10 or row["G2"] < 10: reasons.append("review recent grades")
    if row["failures"] > 0: reasons.append("provide help with previously failed subjects")
    if row["absences"] >= 10: reasons.append("review attendance")
    if row["studytime"] <= 2: reasons.append("make a structured study plan")
    if row["schoolsup"] == "no": reasons.append("discuss available school support")
    return "; ".join(reasons) if reasons else "continue regular progress check-ins"

def predict_frame(frame, reg, clf):
    x = frame[FEATURES].copy()
    grade = np.clip(reg.predict(x), 0, 20)
    prob = clf.predict_proba(x)[:, 1]
    out = frame.copy()
    out["Predicted_G3"] = np.round(grade, 1)
    out["Pass_Probability_%"] = np.round(prob * 100, 1)
    out["Risk_Status"] = np.where((grade < 10) | (prob < 0.5), "At Risk", "Likely to Pass")
    out["Suggested_Follow_Up"] = out.apply(support_recommendation, axis=1)
    return out

def validate_batch(raw):
    missing = sorted(set(FEATURES) - set(raw.columns))
    if missing: return None, ["Missing required columns: " + ", ".join(missing)]
    if raw.empty: return None, ["The uploaded file has no student rows."]
    frame = raw.copy()
    errors = []
    for col, (low, high) in NUMERIC_RANGES.items():
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
        if frame[col].isna().any(): errors.append(f"{col}: contains blank or non-numeric values")
        elif ((frame[col] < low) | (frame[col] > high)).any(): errors.append(f"{col}: allowed range is {low}–{high}")
        elif not np.all(np.equal(frame[col], np.floor(frame[col]))): errors.append(f"{col}: values must be whole numbers")
    for col in CATEGORICAL:
        frame[col] = frame[col].astype("string").str.lower().str.strip()
        if frame[col].isna().any() or not frame[col].isin(["yes", "no"]).all(): errors.append(f"{col}: use yes or no only")
    if errors: return None, errors
    frame[list(NUMERIC_RANGES)] = frame[list(NUMERIC_RANGES)].astype(int)
    return frame, []

def show_result(result):
    row = result.iloc[0]
    a, b, c = st.columns(3)
    a.metric("Predicted final grade", f"{row.Predicted_G3:.1f} / 20")
    b.metric("Estimated pass probability", f"{row['Pass_Probability_%']:.1f}%")
    c.metric("Risk assessment", row.Risk_Status)
    st.progress(float(row["Pass_Probability_%"]) / 100)
    if row.Risk_Status == "At Risk": st.warning("Early-support flag: review the suggested follow-up. This is a model estimate, not a final judgement.")
    else: st.success("The model estimates a higher chance of passing. Continue monitoring progress.")
    st.caption("Suggested follow-up: " + row.Suggested_Follow_Up)

def to_excel_bytes(results, at_risk):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        results.to_excel(writer, index=False, sheet_name="All predictions")
        at_risk.to_excel(writer, index=False, sheet_name="At-risk students")
    return output.getvalue()

try:
    data, reg_model, clf_model, metrics = train_models()
except Exception as exc:
    st.error(f"Could not load/train the model: {exc}")
    st.stop()

st.title("🎓 Student Insight AI")
st.subheader("Performance prediction • Early-risk screening • Explainable analytics")
st.caption("Portfolio project | Random Forest Regression + Classification | Reproducible demo")
st.warning("Research/learning prototype only. The bundled 800-row dataset is simulated; do not use this model for real student decisions without validated real-world data, consent and fairness testing.")

with st.sidebar:
    st.header("Project snapshot")
    st.metric("Dataset records", f"{len(data):,}")
    st.metric("Input features", len(FEATURES))
    st.metric("Pass threshold", "G3 ≥ 10 / 20")
    st.divider()
    st.caption("Random Forest • 80/20 hold-out split • random_state=42")

single, compare, batch, analytics, evaluation = st.tabs(["🔮 Predict", "⚖️ Compare scenarios", "📥 Batch analysis", "📊 Analytics", "🧪 Model & explainability"])

with single:
    st.markdown("### Predict for one student")
    chosen = st.selectbox("Load a ready-made example (you can edit every value)", ["Custom student", *SCENARIOS.keys()])
    defaults = SCENARIOS.get(chosen, SCENARIOS["Average profile"])
    with st.form("single_prediction"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.slider("Age", 15, 22, int(defaults["age"]))
            studytime = st.select_slider("Weekly study time", [1, 2, 3, 4], value=int(defaults["studytime"]), format_func=lambda x: {1:"< 2 hours",2:"2–5 hours",3:"5–10 hours",4:"> 10 hours"}[x])
            failures = st.selectbox("Past class failures", [0, 1, 2, 3], index=int(defaults["failures"]))
            absences = st.slider("Absences", 0, 30, int(defaults["absences"]))
        with c2:
            G1 = st.slider("First period grade (G1)", 0, 20, int(defaults["G1"]))
            G2 = st.slider("Second period grade (G2)", 0, 20, int(defaults["G2"]))
            health = st.slider("Self-reported health (1–5)", 1, 5, int(defaults["health"]))
        with c3:
            schoolsup = st.selectbox("Extra school support", ["yes", "no"], index=["yes", "no"].index(defaults["schoolsup"]))
            activities = st.selectbox("Extracurricular activities", ["yes", "no"], index=["yes", "no"].index(defaults["activities"]))
            internet = st.selectbox("Internet access", ["yes", "no"], index=["yes", "no"].index(defaults["internet"]))
        submitted = st.form_submit_button("Run AI prediction", type="primary", use_container_width=True)
    if submitted:
        sample = pd.DataFrame([dict(age=age, studytime=studytime, failures=failures, absences=absences, schoolsup=schoolsup, activities=activities, internet=internet, health=health, G1=G1, G2=G2)])
        result = predict_frame(sample, reg_model, clf_model)
        show_result(result)
        with st.expander("See exact input and model output"):
            st.dataframe(result, use_container_width=True, hide_index=True)

with compare:
    st.markdown("### Compare three student profiles side by side")
    st.write("Example profiles are inputs, not hard-coded outputs. Predictions are generated by the trained models.")
    if st.button("Run all three scenarios", type="primary"):
        examples = pd.DataFrame([{"Scenario": name, **values} for name, values in SCENARIOS.items()])
        results = predict_frame(examples, reg_model, clf_model)
        st.dataframe(results[["Scenario", "Predicted_G3", "Pass_Probability_%", "Risk_Status", "Suggested_Follow_Up"]], hide_index=True, use_container_width=True)
        st.plotly_chart(px.bar(results, x="Scenario", y="Predicted_G3", color="Risk_Status", text="Predicted_G3", title="Predicted final grade by scenario", range_y=[0, 20]), use_container_width=True)
        st.plotly_chart(px.bar(results, x="Scenario", y="Pass_Probability_%", color="Risk_Status", text="Pass_Probability_%", title="Estimated pass probability", range_y=[0, 100]), use_container_width=True)
        st.download_button("Download scenario results (CSV)", results.to_csv(index=False).encode("utf-8"), "scenario_predictions.csv", "text/csv")

with batch:
    st.markdown("### Batch prediction for 50, 100 or more students")
    st.write("Upload a CSV containing the ten required input columns. The system validates the data, predicts every row and separates students flagged as At Risk.")
    template = pd.DataFrame([SCENARIOS["High performer"], SCENARIOS["Average profile"], SCENARIOS["At-risk profile"]])[FEATURES]
    st.download_button("⬇️ Download CSV input template", template.to_csv(index=False).encode("utf-8"), "student_input_template.csv", "text/csv")
    upload = st.file_uploader("Upload student data (.csv)", type=["csv"], key="batch_csv")
    if upload is not None:
        try:
            raw = pd.read_csv(upload)
            incoming, errors = validate_batch(raw)
            if errors:
                for error in errors: st.error(error)
            else:
                result = predict_frame(incoming, reg_model, clf_model)
                at_risk = result[result["Risk_Status"] == "At Risk"].copy()
                likely = len(result) - len(at_risk)
                m1, m2, m3 = st.columns(3)
                m1.metric("Students processed", f"{len(result):,}")
                m2.metric("Flagged At Risk", f"{len(at_risk):,}")
                m3.metric("Likely to Pass", f"{likely:,}")
                st.success(f"Completed predictions for {len(result):,} student rows.")
                st.markdown("#### All student predictions")
                st.dataframe(result, use_container_width=True, hide_index=True)
                st.markdown("#### At-risk students — review for supportive follow-up")
                if at_risk.empty: st.info("No rows were flagged At Risk by this model in the uploaded file.")
                else: st.dataframe(at_risk, use_container_width=True, hide_index=True)
                left, right = st.columns(2)
                with left:
                    st.download_button("⬇️ Download all results (CSV)", result.to_csv(index=False).encode("utf-8"), "student_predictions.csv", "text/csv")
                with right:
                    st.download_button("⬇️ Download Excel report (.xlsx)", to_excel_bytes(result, at_risk), "student_prediction_report.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
                st.plotly_chart(px.histogram(result, x="Predicted_G3", color="Risk_Status", nbins=20, title="Predicted grade distribution"), use_container_width=True)
        except Exception as exc:
            st.error(f"Could not process this CSV: {exc}")

with analytics:
    st.markdown("### Explore the training dataset")
    a, b, c, d = st.columns(4)
    a.metric("Student records", f"{len(data):,}")
    b.metric("Average final grade", f"{data.G3.mean():.1f}/20")
    c.metric("Pass rate", f"{(data.G3 >= 10).mean() * 100:.1f}%")
    d.metric("At-risk records", f"{(data.G3 < 10).sum():,}")
    left, right = st.columns(2)
    with left: st.plotly_chart(px.histogram(data, x="G3", nbins=21, title="Final grade distribution"), use_container_width=True)
    with right:
        study = data.groupby("studytime", as_index=False).G3.mean()
        study["Study time"] = study.studytime.map({1:"<2 hrs",2:"2–5 hrs",3:"5–10 hrs",4:">10 hrs"})
        st.plotly_chart(px.bar(study, x="Study time", y="G3", title="Average grade by study time"), use_container_width=True)
    st.plotly_chart(px.scatter(data, x="G2", y="G3", color="failures", title="Previous grade (G2) vs final grade (G3)"), use_container_width=True)
    with st.expander("Preview dataset"): st.dataframe(data.head(30), use_container_width=True)

with evaluation:
    st.markdown("### Held-out test-set performance")
    a, b, c, d = st.columns(4)
    a.metric("MAE", f"{metrics['mae']:.2f}")
    b.metric("RMSE", f"{metrics['rmse']:.2f}")
    c.metric("R²", f"{metrics['r2']:.3f}")
    d.metric("Pass/fail accuracy", f"{metrics['accuracy'] * 100:.1f}%")
    cm = confusion_matrix(metrics["y_test"], metrics["pred"], labels=[0, 1])
    st.plotly_chart(px.imshow(cm, text_auto=True, aspect="auto", x=["At risk (<10)", "Pass (≥10)"], y=["At risk (<10)", "Pass (≥10)"], labels=dict(x="Predicted", y="Actual", color="Students"), title="Confusion matrix"), use_container_width=True)
    st.markdown("**Regression:** MAE/RMSE show average prediction error; R² describes variance explained. **Classification:** accuracy and confusion matrix show pass-risk classification performance.")
    st.markdown("### Explainability — global feature importance")
    with st.spinner("Calculating permutation importance..."):
        importance = permutation_importance(reg_model, metrics["X_test"], data.loc[metrics["X_test"].index, TARGET], n_repeats=5, random_state=42, n_jobs=-1, scoring="neg_mean_absolute_error")
    imp = pd.DataFrame({"Feature": FEATURES, "Importance": importance.importances_mean}).sort_values("Importance", ascending=True)
    st.plotly_chart(px.bar(imp, x="Importance", y="Feature", orientation="h", title="Which inputs influence grade predictions most?"), use_container_width=True)
    st.caption("Permutation importance describes how much test-set model performance changes when one feature is shuffled. It is not proof of causation.")
    summary = pd.DataFrame([{"MAE": metrics["mae"], "RMSE": metrics["rmse"], "R2": metrics["r2"], "Accuracy": metrics["accuracy"]}])
    st.download_button("Download model evaluation summary", summary.to_csv(index=False).encode("utf-8"), "model_metrics.csv", "text/csv")

st.divider()
st.caption("Built with Python, Streamlit, Pandas, scikit-learn and Plotly. Demo data is simulated. Use validated, consented and representative data before any real deployment.")
