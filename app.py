from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent
bundle = joblib.load(BASE_DIR / "models" / "income_model.joblib")
model = bundle["model"]

app = FastAPI(
    title="Adult Income Classifier",
    description="Educational MIPT ML demo trained on the UCI Adult dataset.",
    version="1.0.0",
)


class PersonFeatures(BaseModel):
    age: int = Field(ge=17, le=90)
    workclass: str
    education: str
    marital_status: str
    occupation: str
    relationship: str
    hours_per_week: int = Field(ge=1, le=99)
    capital_gain: int = Field(ge=0, le=99999)
    capital_loss: int = Field(ge=0, le=99999)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(features: PersonFeatures) -> dict[str, object]:
    row = pd.DataFrame([features.model_dump()])
    prediction = str(model.predict(row)[0]).rstrip(".")
    probabilities = model.predict_proba(row)[0]
    classes = [str(value).rstrip(".") for value in model.classes_]
    return {
        "prediction": prediction,
        "probabilities": {
            label: round(float(probability), 4)
            for label, probability in zip(classes, probabilities, strict=True)
        },
    }


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return (BASE_DIR / "static" / "index.html").read_text(encoding="utf-8")

