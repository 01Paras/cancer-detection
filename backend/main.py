import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from fastapi.middleware.cors import CORSMiddleware


# Paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "model" / "model.joblib"

METADATA_PATH = BASE_DIR / "model" / "metadata.json"


# Load model and metadata
if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    raise RuntimeError(
        "Model not found. Run python -m backend.predictor first."
    )

model = joblib.load(MODEL_PATH)

metadata = json.loads(
    METADATA_PATH.read_text()
)

FEATURES = metadata["features"]


# FastAPI application
app = FastAPI(
    title="Breast Cancer Prediction API",
    version="1.0.0"
)


# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)


# Request schema
class PredictRequest(BaseModel):

    features: dict[str, float]


# Home endpoint
@app.get("/")
def home():

    return {
        "message": "Breast Cancer Prediction API is running"
    }


# Prediction endpoint
@app.post("/predict")
def predict(request: PredictRequest):

    features = request.features

    missing = [
        feature for feature in FEATURES
        if feature not in features
    ]

    extra = [
        feature for feature in features
        if feature not in FEATURES
    ]

    if missing or extra:

        raise HTTPException(
            status_code=400,
            detail={
                "missing_features": missing,
                "unexpected_features": extra
            }
        )

    if not all(
        np.isfinite(value)
        for value in features.values()
    ):

        raise HTTPException(
            status_code=400,
            detail="All feature values must be finite numbers."
        )

    row = pd.DataFrame(
        [[features[name] for name in FEATURES]],
        columns=FEATURES
    )

    prediction = int(model.predict(row)[0])

    probabilities = model.predict_proba(row)[0]

    return {

        "prediction": (
            "Malignant" if prediction == 0 else "Benign"
        ),

        "malignant_probability": float(probabilities[0]),

        "benign_probability": float(probabilities[1]),

        "model_version": metadata["model_version"],

        "disclaimer": "Educational demonstration only. Not a diagnosis."
    }


# Model information
@app.get("/model-info")
def model_info():

    return {

        "model_name": metadata["model_name"],

        "model_version": metadata["model_version"],

        "training_date": metadata["training_date"],

        "training_samples": metadata["training_samples"],

        "testing_samples": metadata["testing_samples"],

        "total_features": len(FEATURES),

        "metrics": metadata["metrics"]
    }


# Model evaluation
@app.get("/evaluation")
def evaluation():

    return {

        "metrics": metadata["metrics"],

        "confusion_matrix": metadata["confusion_matrix"],

        "roc_curve": metadata["roc_curve"]
    }

@app.get("/feature-importance")
def feature_importance():

    importance = model.feature_importances_

    result = []

    for feature, score in zip(FEATURES, importance):

        result.append({
            "feature": feature,
            "importance": float(score)
        })

    return sorted(
        result,
        key=lambda x: x["importance"],
        reverse=True
    )
