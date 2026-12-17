from fastapi import FastAPI
from pydantic import BaseModel, Field
from pathlib import Path

import pandas as pd
import joblib
import json

BASE_DIR = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="DiaPredict AI",
    description="Educational Diabetes Classification Prototype",
    version="1.0.0"
)

model = joblib.load(
    BASE_DIR / "models" / "diabetes_model.joblib"
)

DISCLAIMER = (
    "Educational prototype only. "
    "Not for medical diagnosis or clinical decisions. "
    "Use demonstration data only."
)

class DiabetesInput(BaseModel):

    Pregnancies: int = Field(ge=0, le=17)

    Glucose: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    BloodPressure: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    SkinThickness: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    Insulin: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    BMI: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    DiabetesPedigreeFunction: float = Field(ge=0, allow_inf_nan=False)

    Age: int = Field(ge=21, le=81)


@app.get("/")
def home():

    return {
        "project": "DiaPredict AI",
        "status": "API Running",
        "model": "Logistic Regression",
        "disclaimer": DISCLAIMER
    }


@app.get("/metrics")
def metrics():

    with open(
        BASE_DIR / "reports" / "final_metrics.json"
    ) as file:

        return json.load(file)


@app.post("/predict")
def predict(data: DiabetesInput):

    features = list(model.feature_names_in_)

    df = pd.DataFrame(
        [data.model_dump()],
        columns=features
    ).astype(float)

    prediction = int(model.predict(df)[0])

    score = float(
        model.predict_proba(df)[0][1]
    )

    return {
        "prediction": prediction,
        "classification": (
            "Predicted Positive Class"
            if prediction == 1
            else "Predicted Negative Class"
        ),
        "positive_class_score": round(score, 4),
        "model": "Logistic Regression",
        "score_note": "Not a clinically validated risk estimate",
        "disclaimer": DISCLAIMER
    }

from fastapi.responses import FileResponse

@app.get("/dashboard")
def dashboard():
    return FileResponse(BASE_DIR / "frontend" / "index.html")

@app.get("/reports/eda")
def eda_report():
    return FileResponse(BASE_DIR / "reports" / "diabetes_eda.png")

@app.get("/reports/evaluation")
def evaluation_report():
    return FileResponse(BASE_DIR / "reports" / "final_evaluation.png")

