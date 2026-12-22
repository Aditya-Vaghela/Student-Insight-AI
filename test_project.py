from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent
FEATURES = ["age", "studytime", "failures", "absences", "schoolsup", "activities", "internet", "health", "G1", "G2"]

def test_dataset_has_required_columns():
    data = pd.read_csv(ROOT / "student_performance_dataset.csv")
    assert set(FEATURES + ["G3"]).issubset(data.columns)

def test_grade_targets_are_in_range():
    data = pd.read_csv(ROOT / "student_performance_dataset.csv")
    assert data["G3"].between(0, 20).all()

def test_categorical_values_are_yes_or_no():
    data = pd.read_csv(ROOT / "student_performance_dataset.csv")
    for column in ["schoolsup", "activities", "internet"]:
        assert set(data[column].str.lower().unique()).issubset({"yes", "no"})
