# Student Insight AI — Student Performance Prediction & Early-Risk Analysis

A portfolio-oriented educational machine-learning prototype built with Python, Streamlit, Pandas, scikit-learn and Plotly. It demonstrates individual predictions, side-by-side scenario comparison, batch CSV inference, analytics, model evaluation and global feature-importance analysis.

> **Responsible-use notice:** the bundled 800-row dataset is simulated for demonstration. Predictions and metrics are illustrative only. Do not use this prototype to make real academic decisions. Real use would require consented, representative data, privacy safeguards, external validation, fairness testing and educator oversight.

## Features

- **Single-student prediction:** Random Forest regression estimates final grade `G3` (0–20); a separate Random Forest classifier estimates probability of `G3 >= 10`.
- **Scenario comparison:** runs High Performer, Average and At-Risk input profiles and compares the model-generated results.
- **Batch analysis:** upload a CSV containing 50, 100 or more student rows; validates required columns, allowed ranges and yes/no fields; displays all predictions and a separate At-Risk table.
- **Exports:** download all batch predictions as CSV or an Excel workbook with separate `All predictions` and `At-risk students` sheets.
- **Follow-up suggestions:** generates non-binding support prompts based on the supplied input fields. These are not diagnoses or decisions.
- **Analytics:** grade distribution, study-time summaries and grade relationships.
- **Model evaluation and explainability:** MAE, RMSE, R², classification accuracy, confusion matrix and permutation-based global feature importance.

## Run locally (macOS / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the localhost URL printed in Terminal (normally `http://localhost:8501`). On Windows, activate with `.venv\\Scripts\\activate`.

## Batch CSV format

The upload must contain these ten input columns (column order does not matter):

`age, studytime, failures, absences, schoolsup, activities, internet, health, G1, G2`

| Column | Allowed values |
|---|---|
| `age` | whole number 15–22 |
| `studytime` | whole number 1–4 (1 = under 2 hours; 4 = over 10 hours) |
| `failures` | whole number 0–3 |
| `absences` | whole number 0–30 |
| `schoolsup`, `activities`, `internet` | `yes` or `no` |
| `health` | whole number 1–5 |
| `G1`, `G2` | whole number 0–20 |

Use **Batch analysis → Download CSV input template** for a starter file. The repository also includes `sample_batch_100_students.csv` for testing the batch workflow; its rows are synthetic examples, not real student records.

## Replace the training dataset

1. Back up `student_performance_dataset.csv`.
2. Replace it only with a properly licensed, consented dataset containing the ten input columns plus target `G3`.
3. Keep the documented ranges and categorical values consistent.
4. Stop Streamlit with `Ctrl+C` in Terminal, then restart `streamlit run app.py`. Restarting clears cached data and retrains the models.
5. Re-check evaluation metrics; synthetic-data metrics do not transfer to another dataset.

## Tests

```bash
pytest -q
```

## Project structure

```text
Student_Insight_AI/
├── app.py
├── student_performance_dataset.csv
├── sample_batch_100_students.csv
├── requirements.txt
├── test_project.py
├── README.md
├── DATASET_NOTE.txt
├── Project_Report.pdf
└── screenshots/
```

## Model approach

Two scikit-learn pipelines use an 80/20 hold-out split and fixed random seed (`42`): a Random Forest Regressor predicts `G3`, while a Random Forest Classifier predicts whether `G3` is at least 10. Permutation importance describes global model behaviour on the held-out data; it does not establish causation or explain an individual prediction.


---

## Project Screenshots

### 1. Student Performance Prediction
![Predict Page](screenshots/01_predict.png)

### 2. Compare Scenarios
![Compare Scenarios](screenshots/02_compare.png)

### 3. Batch Analysis
![Batch Analysis](screenshots/03_batch_analysis.png)

### 4. Analytics Dashboard
![Analytics Dashboard](screenshots/04_analytics.png)

### 5. Model Evaluation & Explainability
![Model Explainability](screenshots/05_model.png)

### 6. Dataset Preview
![Dataset](screenshots/06_dataset.png)

### 7. GitHub Repository
![GitHub Repository](screenshots/07_github.png)

