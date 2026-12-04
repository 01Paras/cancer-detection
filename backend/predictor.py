"""Loads the trained model and makes predictions.

This file has NO web code in it, only machine learning logic.
main.py (the web API) simply calls this file.
"""
import json
from pathlib import Path

import joblib
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"


class CancerPredictor:
    def __init__(self):
        model_file = MODEL_DIR / "model.joblib"
        info_file = MODEL_DIR / "features.json"
        if not model_file.exists() or not info_file.exists():
            raise FileNotFoundError(
                "Trained model not found. Please run this first:  python train_model.py"
            )
        self.model = joblib.load(model_file)
        self.info = json.loads(info_file.read_text())
        self.feature_names = [f["name"] for f in self.info["features"]]

    def predict(self, values: dict) -> dict:
        """values = {"mean_radius": 14.2, "mean_texture": 19.1, ...}"""
        # Put the values in a table with columns in the same order used during training
        row = pd.DataFrame([values])[self.feature_names]

        # predict_proba gives [chance of Benign (0), chance of Malignant (1)]
        benign_prob, malignant_prob = self.model.predict_proba(row)[0]

        return {
            "prediction": "Malignant" if malignant_prob >= 0.5 else "Benign",
            "malignant_probability": round(float(malignant_prob), 4),
            "benign_probability": round(float(benign_prob), 4),
        }
