"""Step 1: Train the cancer detection model.

Run once from the project folder:   python train_model.py

It will:
  1. Load the Breast Cancer Wisconsin dataset (comes built-in with scikit-learn, no download needed)
  2. Train two simple models and compare them
  3. Save the best model to  model/model.joblib
  4. Save feature info (names, min, max, examples) to  model/features.json  (the website uses this)
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_DIR = Path(__file__).resolve().parent / "model"

# ---------------------------------------------------------------- 1. Load data
data = load_breast_cancer(as_frame=True)

# The dataset has 30 columns. We use only the 10 "mean" columns to keep the website simple.
mean_columns = [c for c in data.data.columns if c.startswith("mean ")]
X = data.data[mean_columns].copy()
X.columns = [c.replace(" ", "_") for c in X.columns]  # "mean radius" -> "mean_radius"

# IMPORTANT: in scikit-learn's dataset, 0 = malignant and 1 = benign.
# We flip it so that 1 = Malignant (cancer) and 0 = Benign. This is easier to understand.
y = 1 - data.target

print(f"Dataset: {len(X)} patients, {X.shape[1]} features")
print(f"Benign: {(y == 0).sum()}   Malignant: {(y == 1).sum()}\n")

# ---------------------------------------------------------------- 2. Split data
# 80% for training, 20% for testing (the model never sees the test data while learning)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------------------------------------------- 3. Train models
models = {
    # Scaler puts all features on a similar scale, then Logistic Regression learns from them
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000)),
    ]),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    recall = recall_score(y_test, predictions)  # of all real cancer cases, how many did we catch?
    results.append({"name": name, "model": model, "accuracy": accuracy, "recall": recall})

    tn, fp, fn, tp = confusion_matrix(y_test, predictions).ravel()
    print(f"{name}")
    print(f"  Accuracy: {accuracy:.1%}   Recall (cancer cases caught): {recall:.1%}")
    print(f"  Correct benign: {tn}, Wrong (benign called cancer): {fp}, "
          f"Missed cancer: {fn}, Correct cancer: {tp}\n")

# For cancer detection, missing a real cancer case is the worst mistake.
# So we choose the model with the best recall first, and accuracy second.
best = max(results, key=lambda r: (r["recall"], r["accuracy"]))
print(f"Best model: {best['name']}")

# ---------------------------------------------------------------- 4. Save everything
MODEL_DIR.mkdir(exist_ok=True)
joblib.dump(best["model"], MODEL_DIR / "model.joblib")

# "Typical" example patients = the median value of each feature in each group
typical_benign = X[y == 0].median()
typical_malignant = X[y == 1].median()

feature_info = {
    "features": [
        {
            "name": col,
            "label": col.replace("_", " ").capitalize(),
            "min": round(float(X[col].min()), 5),
            "max": round(float(X[col].max()), 5),
            "mean": round(float(X[col].mean()), 5),
        }
        for col in X.columns
    ],
    "examples": {
        "benign": {c: round(float(v), 5) for c, v in typical_benign.items()},
        "malignant": {c: round(float(v), 5) for c, v in typical_malignant.items()},
    },
    "model_info": {
        "name": best["name"],
        "accuracy": round(float(best["accuracy"]), 4),
        "recall": round(float(best["recall"]), 4),
        "trained_on": int(len(X_train)),
    },
}
(MODEL_DIR / "features.json").write_text(json.dumps(feature_info, indent=2))

# Quick check: the saved model should recognise both typical examples correctly
check = best["model"].predict(pd.DataFrame([typical_benign, typical_malignant]))
print(f"Sanity check (benign example -> {check[0]}, malignant example -> {check[1]}; expected 0 and 1)")
print(f"\nSaved: {MODEL_DIR / 'model.joblib'}")
print(f"Saved: {MODEL_DIR / 'features.json'}")
