"""Minimal prediction API for the diabetes screening model.

Run locally:   uvicorn api.main:app --reload            (from the project root)
Docker:        see README.md
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = joblib.load(ROOT / "models" / "diabetes_pipeline.joblib")
META = json.loads((ROOT / "models" / "model_metadata.json").read_text())
THRESHOLD = META["threshold"]


class Respondent(BaseModel):
    """The 21 BRFSS questionnaire answers, with the CDC codes as valid ranges."""
    HighBP: int = Field(..., ge=0, le=1, description="High blood pressure (0/1)")
    HighChol: int = Field(..., ge=0, le=1, description="High cholesterol (0/1)")
    CholCheck: int = Field(..., ge=0, le=1, description="Cholesterol check in the last 5 years (0/1)")
    BMI: float = Field(..., ge=10, le=100, description="Body mass index")
    Smoker: int = Field(..., ge=0, le=1, description="Smoked at least 100 cigarettes in life (0/1)")
    Stroke: int = Field(..., ge=0, le=1)
    HeartDiseaseorAttack: int = Field(..., ge=0, le=1)
    PhysActivity: int = Field(..., ge=0, le=1, description="Physical activity in the past 30 days (0/1)")
    Fruits: int = Field(..., ge=0, le=1, description="Fruit at least once a day (0/1)")
    Veggies: int = Field(..., ge=0, le=1, description="Vegetables at least once a day (0/1)")
    HvyAlcoholConsump: int = Field(..., ge=0, le=1, description="Heavy drinker (0/1)")
    AnyHealthcare: int = Field(..., ge=0, le=1, description="Has any health-care coverage (0/1)")
    NoDocbcCost: int = Field(..., ge=0, le=1, description="Could not see a doctor because of cost (0/1)")
    GenHlth: int = Field(..., ge=1, le=5, description="General health 1=excellent ... 5=poor")
    MentHlth: int = Field(..., ge=0, le=30, description="Days of poor mental health (last 30)")
    PhysHlth: int = Field(..., ge=0, le=30, description="Days of poor physical health (last 30)")
    DiffWalk: int = Field(..., ge=0, le=1, description="Serious difficulty walking (0/1)")
    Sex: int = Field(..., ge=0, le=1, description="0=female, 1=male")
    Age: int = Field(..., ge=1, le=13, description="Age band 1=18-24 ... 13=80+")
    Education: int = Field(..., ge=1, le=6, description="Education level 1-6")
    Income: int = Field(..., ge=1, le=8, description="Income band 1=<$10k ... 8=>$75k")


app = FastAPI(title="Diabetes screening risk API",
              description="Ranks respondents for a diabetes screening invitation. Not a diagnostic tool.",
              version="1.0")


@app.get("/health")
def health():
    return {"status": "ok", "model": META["model"], "threshold": THRESHOLD, "trained": META["created"]}


@app.post("/predict")
def predict(r: Respondent):
    X = pd.DataFrame([r.model_dump()])[META["features"]]
    score = float(PIPELINE.predict_proba(X)[0, 1])
    band = "high" if score >= THRESHOLD * 1.5 else "elevated" if score >= THRESHOLD else "low"
    return {"risk_score": round(score, 4), "invite_for_screening": score >= THRESHOLD, "risk_band": band,
            "threshold": THRESHOLD,
            "note": "Risk score ranks respondents for screening; it is not a calibrated probability or a diagnosis."}
