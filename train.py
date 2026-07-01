from pathlib import Path
from urllib.request import urlretrieve

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
DATA_URL = "https://archive.ics.uci.edu/static/public/2/data.csv"
NUMERIC = ["age", "hours_per_week", "capital_gain", "capital_loss"]
CATEGORICAL = ["workclass", "education", "marital_status", "occupation", "relationship"]
FEATURES = NUMERIC + CATEGORICAL


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    data_path = DATA_DIR / "adult.csv"
    if not data_path.exists():
        urlretrieve(DATA_URL, data_path)

    frame = pd.read_csv(data_path)
    frame.columns = [column.strip().lower().replace("-", "_") for column in frame.columns]
    frame = frame.replace(r"^\s*\?\s*$", np.nan, regex=True)
    for column in CATEGORICAL + ["income"]:
        frame[column] = frame[column].map(
            lambda value: value.strip().rstrip(".") if isinstance(value, str) else value
        )
    frame = frame.dropna(subset=["income"])

    X_train, X_test, y_train, y_test = train_test_split(
        frame[FEATURES], frame["income"], test_size=0.25, random_state=42,
        stratify=frame["income"],
    )
    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
    ])
    model = Pipeline([
        ("features", ColumnTransformer([
            ("numeric", numeric_pipeline, NUMERIC),
            ("categorical", categorical_pipeline, CATEGORICAL),
        ])),
        ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": round(accuracy_score(y_test, predictions), 4),
        "f1": round(f1_score(y_test, predictions, pos_label=">50K"), 4),
        "test_rows": len(y_test),
    }
    joblib.dump({"model": model, "metrics": metrics}, MODEL_DIR / "income_model.joblib")
    print(metrics)


if __name__ == "__main__":
    main()
